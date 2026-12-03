#include "neurominds/runtime.hpp"
#include "neurominds/kernels.hpp"
#include "nm_config.hpp"
#include <cmath>
#include <utility>

namespace nm {
namespace {

// Both new choices and repaired fallbacks use the same metadata construction rules.
Plan make_plan(const PlanKey& key, Variant variant) {
  Plan plan;
  plan.key = key;
  plan.variant = variant;
  plan.fallback = Variant::Bf16;
  plan.config_version = generated::config_version;
  plan.activation_policy = 1;  // The one supported fixed calibration-derived scale policy.
  plan.validity_key = validity_key(plan);  // Compute last, after all other fields are set.
  return plan;
}

void validate_tensors(const std::vector<float>& input, const PackedWeights& weights, const Shape& shape) {
  validate_shape(shape);
  if (input.size() != shape.inputs() || weights.input != shape.input ||
      weights.output != shape.output || weights.group != shape.group)
    throw std::invalid_argument("executor tensor/shape mismatch");
}

void dispatch(const std::vector<float>& input, const PackedWeights& weights, const Shape& shape,
              const Policy& policy, Backend backend, Variant variant, Invocation& result) {
  if (!generated::bf16_approved) {
    throw std::runtime_error("compiled conservative path is not approved");
  }
  result.variant = variant;
  // run_kernel validates the full activation buffer, packed weights and output.
  const auto start = Clock::now();
  run_kernel(input, weights, shape, variant, policy.scale, backend,
             result.output, result.preparation_us, result.kernel_us);
  result.dispatch_us = std::max(0.0, elapsed_us(start) - result.preparation_us - result.kernel_us);
}

}  // namespace

void evaluate_unified(const InspectionContext& context, InspectionResult& result) {
  auto& trace = result.trace;
  time_inspection_stage(context.profile, trace.eligibility_us, [&] {
    result.supported = generated::a8_approved && policy_matches(context, result.descriptor.sampled, generated::config_hash);
  });
  time_inspection_stage(context.profile, trace.risk_us, [&] {
    result.risk_ok = context.guard_disabled || risk_accepts(result.descriptor, context.policy);
  });
  time_inspection_stage(context.profile, trace.cost_us, [&] {
    result.faster = cost_accepts(result.descriptor, context.policy, result.inspector_us);
  });
}

// One Executor owns mutable cache/counters; use it from one thread at a time.
Executor::Executor(std::size_t capacity, std::shared_ptr<const RootInspector> inspector,
                   bool profile_inspector)
    : inspector_(std::move(inspector)), cache_(capacity), profile_inspector_(profile_inspector) {
  if (inspector_) {
    inspector_bytes_ = inspector_->metadata_bytes();
    if (inspector_->cached()) eligibility_cache_ = std::make_unique<EligibilityCache>();
  }
}

Executor::Executor(std::size_t capacity, const InspectorBinding& inspector, bool profile_inspector)
    : Executor(capacity, inspector.root, profile_inspector) {
  optimized_unified_ = inspector.mode == InspectorMode::UnifiedOptimized;
}

// Final dispatch layer. Direct callers must provide a fresh descriptor for this input.
// The plan is copied so fallback can repair it locally without changing the caller's copy.
Invocation Executor::execute(const std::vector<float>& input, const PackedWeights& weights,
                             const Shape& shape, const Policy& policy, Backend backend,
                             Plan plan, const Descriptor& current, bool guard_disabled) {
  const auto execution_start = Clock::now();

  // 1. Reject broken tensor contracts: changing precision cannot repair a shape mismatch.
  validate_tensors(input, weights, shape);

  Invocation result;
  result.descriptor = current;

  // 2. Check the current policy context and every plan validity field.
  const auto validity_start = Clock::now();
  const auto expected_key = plan_key(shape, current, policy, backend, guard_disabled);

  // Full policy structure/environment validation happens once at calibration/load.
  const InspectionContext context{input, shape, policy, backend};
  const bool compatible_policy = policy_matches(context, current.sampled, generated::config_hash) &&
                                 valid_activation_policy(policy) && policy.scale == policy.clip / 127;

  const bool legal_plan =
      compatible_policy &&
      plan.key == expected_key &&
      plan.config_version == generated::config_version &&
      plan.fallback == Variant::Bf16 &&
      plan.activation_policy == 1 &&
      plan.validity_key == validity_key(plan) &&
      (plan.variant == Variant::Bf16 || plan.variant == Variant::A8);

  // 3. Recheck A8 approval/current risk immediately before dispatch, even for cached plans.
  // Cost selection belongs to adaptive(); the explicit ablation bypasses only this risk rule.
  bool a8_requires_fallback = false;
  if (legal_plan && plan.variant == Variant::A8) {
    a8_requires_fallback = !generated::a8_approved ||
        (!guard_disabled && !risk_accepts(current, policy));
  }

  if (!legal_plan || a8_requires_fallback) {
    result.fallback = true;
    if (!legal_plan) {
      ++counters_.invalidations;
      result.reason = "invalid/stale/unsupported execution plan";
    } else {
      result.reason = "current input rejected by risk guard";
    }
    plan = make_plan(expected_key, Variant::Bf16);
  }

  result.validity_us = elapsed_us(validity_start);
  result.plan = plan;

  dispatch(input, weights, shape, policy, backend, plan.variant, result);

  if (result.fallback) {
    ++counters_.fallbacks;
  }
  result.total_us = elapsed_us(execution_start);
  return result;
}

// Main runtime flow: inspect -> lookup -> decide -> update plan -> validate/execute -> report.
// Selection sees input features and frozen policy values, never reference-output error.
Invocation Executor::adaptive(const std::vector<float>& input, const PackedWeights& weights,
                              const Shape& shape, const Policy& policy, Backend backend,
                              bool sampled, bool guard_disabled) {
  const auto invocation_start = Clock::now();

  const InspectionContext context{input, shape, policy, backend, sampled, guard_disabled, profile_inspector_};
  InspectionResult inspection;
  inspection.trace.profiled = profile_inspector_;
  inspection.trace.inspector_bytes = inspector_bytes_;
  if (eligibility_cache_) inspection.trace.child_cache_bytes = sizeof(EligibilityCache);
  double preflight_us = 0;
  if (optimized_unified_ || (inspector_ && inspector_->selective())) {
    const auto start = Clock::now();
    if (optimized_unified_) preflight_unified_optimized(context, inspection.trace);
    else inspector_->preflight(context, inspection.trace, eligibility_cache_.get());
    preflight_us = elapsed_us(start);
    if (inspection.trace.rejection != InspectionRejection::None) {
      const auto validity_start = Clock::now();
      validate_tensors(input, weights, shape);
      // Full inspection would reject an invalid clip even when A8 cannot be selected.
      if (!std::isfinite(policy.clip) || policy.clip <= 0)
        throw std::invalid_argument("invalid inspector input");
      const auto cache_start = Clock::now();
      cache_.invalidate(generated::config_hash, policy.id, counters_);

      Invocation result;
      result.plan_lookup_us = elapsed_us(cache_start);
      result.validity_us = elapsed_us(validity_start);
      result.decision_us = preflight_us;
      result.inspection = inspection.trace;
      result.reason = inspection.trace.rejection == InspectionRejection::GuardDisabled
          ? "calibrated risk guard disabled"
          : "policy incompatible with compiled A8 selection";
      dispatch(input, weights, shape, policy, backend, Variant::Bf16, result);
      result.fallback = true;
      ++counters_.fallbacks;
      result.total_us = elapsed_us(invocation_start);
      return result;
    }
  }

  // Skip inspection and cache lookup only when A8 cannot win even with zero inspection cost.
  // Inspector modes retain their full evaluation and trace for cost-rejected invocations.
  validate_shape(shape);
  const bool effective_sampled = effectively_sampled(context);
  const bool compatible = generated::a8_approved &&
      policy_matches(context, effective_sampled, generated::config_hash) &&
      valid_activation_policy(policy) && policy.scale == policy.clip / 127;
  if (!inspector_ && !optimized_unified_ && compatible &&
      (policy.guard_enabled || guard_disabled) && !cost_accepts(Descriptor{}, policy, 0)) {
    Descriptor skipped;
    skipped.sampled = effective_sampled;
    auto plan = make_plan(plan_key(shape, skipped, policy, backend, guard_disabled), Variant::Bf16);
    auto result = execute(input, weights, shape, policy, backend, plan, skipped, guard_disabled);
    if (result.reason.empty()) result.reason = "cost precheck rejected A8; risk not evaluated";
    result.total_us = elapsed_us(invocation_start);
    return result;
  }

  // Every candidate plan uses a fresh descriptor, even when its bucket matches.
  const auto inspection_start = Clock::now();
  if (inspector_) inspector_->extract(context, inspection);
  else time_inspection_stage(context.profile, inspection.trace.descriptor_us, [&] {
    inspection.descriptor = inspect(input, shape, policy.clip, sampled);
  });
  inspection.inspector_us = elapsed_us(inspection_start);
  const auto& descriptor = inspection.descriptor;

  // 2. Invalidate old config/policy entries and look up a candidate plan.
  const auto cache_start = Clock::now();
  cache_.invalidate(generated::config_hash, policy.id, counters_);
  const auto key = plan_key(shape, descriptor, policy, backend, guard_disabled);
  Plan plan;
  const bool cache_hit = cache_.find(key, plan, counters_);
  const double cache_us = elapsed_us(cache_start);

  // 3. Make a fresh decision even on a hit: A8 needs support, low predicted risk AND cost benefit.
  const auto decision_start = Clock::now();
  if (inspector_) inspector_->evaluate(context, inspection);
  else if (optimized_unified_) evaluate_unified_optimized(context, inspection);
  else evaluate_unified(context, inspection);
  const bool supported = inspection.supported;
  const bool risk_ok = inspection.risk_ok;
  const bool faster = inspection.faster;

  Variant selected_variant = Variant::Bf16;
  if (supported && risk_ok && faster) {
    selected_variant = Variant::A8;
  }

  // 4. Reuse the old plan only while its chosen variant still agrees with the current decision.
  const bool cached_choice_changed = cache_hit && plan.variant != selected_variant;
  if (cached_choice_changed) {
    ++counters_.invalidations;
  }
  if (!cache_hit || cached_choice_changed) {
    plan = make_plan(key, selected_variant);
    cache_.put(plan, counters_);
  }
  const double decision_us = preflight_us + elapsed_us(decision_start);

  // 5. Final execution performs its own validity/risk checks before numerical dispatch.
  auto result = execute(input, weights, shape, policy, backend, plan, descriptor, guard_disabled);
  result.cache_lookup = true;
  result.cache_hit = cache_hit;  // A candidate hit may still lead to a changed choice or fallback.
  result.inspector_us = inspection.inspector_us;
  result.plan_lookup_us = cache_us;
  result.validity_us += cache_us;
  result.decision_us = decision_us;
  result.inspection = inspection.trace;
  if (!supported) result.inspection.rejection = InspectionRejection::UnsupportedPolicy;
  else if (!risk_ok) result.inspection.rejection = InspectionRejection::RiskRejected;
  else if (!faster) result.inspection.rejection = InspectionRejection::CostRejected;

  // 6. Preserve a final-dispatch error reason; otherwise explain the adaptive decision.
  if (result.reason.empty()) {
    if (!supported) {
      result.reason = "policy shape/configuration/backend/inspection mode mismatch";
    } else if (!risk_ok) {
      result.reason = "calibrated risk guard rejected A8";
    } else if (!faster) {
      result.reason = "no measured total-cost advantage for A8";
    } else if (guard_disabled) {
      result.reason = "GUARD-DISABLED ABLATION: measured A8 cost advantage";
    } else {
      result.reason = "risk guard accepted; measured A8 total-cost advantage";
    }
  }

  // Risk/support rejection counts as fallback; choosing BF16 only for cost normally does not.
  // execute() may already have counted a fallback, so never count that invocation twice.
  const bool selection_requires_fallback = !supported || !risk_ok;
  if (selection_requires_fallback && !result.fallback) {
    result.fallback = true;
    ++counters_.fallbacks;
  }

  // Replace execute()'s inner duration with the whole adaptive invocation, including inspection.
  result.total_us = elapsed_us(invocation_start);
  return result;
}

}  // namespace nm

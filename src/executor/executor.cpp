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

}  // namespace

void evaluate_unified(const InspectionContext& context, InspectionResult& result) {
  result.supported = supports_a8(context, result.descriptor, generated::config_hash, generated::a8_approved);
  result.risk_ok = context.guard_disabled || risk_accepts(result.descriptor, context.policy);
  result.faster = cost_accepts(result.descriptor, context.policy, result.inspector_us);
}

// One Executor owns mutable cache/counters; use it from one thread at a time.
Executor::Executor(std::size_t capacity, std::shared_ptr<const RootInspector> inspector)
    : inspector_(std::move(inspector)), cache_(capacity) {}

// Final dispatch layer. Direct callers must provide a fresh descriptor for this input.
// The plan is copied so fallback can repair it locally without changing the caller's copy.
Invocation Executor::execute(const std::vector<float>& input, const PackedWeights& weights,
                             const Shape& shape, const Policy& policy, Backend backend,
                             Plan plan, const Descriptor& current, bool guard_disabled) {
  const auto execution_start = Clock::now();

  // 1. Reject broken tensor contracts: changing precision cannot repair a shape mismatch.
  validate_shape(shape);
  if (input.size() != shape.inputs() || weights.input != shape.input ||
      weights.output != shape.output || weights.group != shape.group) {
    throw std::invalid_argument("executor tensor/shape mismatch");
  }

  Invocation result;
  result.descriptor = current;

  // 2. Check the current policy context and every plan validity field.
  const auto validity_start = Clock::now();
  const auto expected_key = plan_key(shape, current, policy, backend, guard_disabled);

  // Full policy structure/environment validation happens once at calibration/load.
  const bool compatible_policy =
      policy.config_hash == generated::config_hash &&
      policy.shape == shape &&
      policy.backend == backend &&
      policy.sampled == current.sampled &&
      policy.id != 0 &&
      std::isfinite(policy.scale) && policy.scale > 0 &&
      std::isfinite(policy.clip) && policy.clip > 0;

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

  if (!generated::bf16_approved) {
    throw std::runtime_error("compiled conservative path is not approved");
  }
  result.validity_us = elapsed_us(validity_start);
  result.plan = plan;

  // 4. Validate all activations/weights, convert storage, run the kernel and check finite output.
  // BF16 remains a W4-weight path. Neither variant compares output error to a reference here.
  const auto dispatch_start = Clock::now();
  run_kernel(input, weights, shape, plan.variant, policy.scale, backend,
             result.output, result.preparation_us, result.kernel_us);

  const double dispatch_total_us = elapsed_us(dispatch_start);
  result.dispatch_us = std::max(
      0.0, dispatch_total_us - result.preparation_us - result.kernel_us);
  // The residual includes output checks/cleanup outside the preparation and kernel timers.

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

  // 1. Inspect every invocation. A coarse cache bucket cannot certify the current input's risk.
  const auto inspection_start = Clock::now();
  const InspectionContext context{input, shape, policy, backend, sampled, guard_disabled};
  InspectionResult inspection;
  inspection.descriptor = inspector_ ? inspector_->describe(context) : inspect(input, shape, policy.clip, sampled);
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
  const double decision_us = elapsed_us(decision_start);

  // 5. Final execution performs its own validity/risk checks before numerical dispatch.
  auto result = execute(input, weights, shape, policy, backend, plan, descriptor, guard_disabled);
  result.cache_hit = cache_hit;  // A candidate hit may still lead to a changed choice or fallback.
  result.inspector_us = inspection.inspector_us;
  result.validity_us += cache_us;
  result.decision_us = decision_us;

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

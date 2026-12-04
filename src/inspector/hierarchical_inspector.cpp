#include "neurominds/hierarchical_inspector.hpp"
#include "neurominds/kernels.hpp"
#include "nm_config.hpp"
#include <utility>

namespace nm {

namespace {
constexpr unsigned child_stages = 4;  // Eligibility, descriptor extraction, risk, cost.

class CoordinationTimer {
 public:
  CoordinationTimer(bool profile, InspectionTrace& trace)
      : trace_(trace), profile_(profile) {
    if (profile_) {
      start_ = Clock::now();
      before_us_ = stage_time();
    }
  }

  ~CoordinationTimer() {
    if (profile_) {
      const double elapsed = elapsed_us(start_);
      trace_.root_us += std::max(0.0, elapsed - (stage_time() - before_us_));
    }
  }

 private:
  double stage_time() const {
    return trace_.eligibility_us + trace_.descriptor_us + trace_.risk_us + trace_.cost_us + trace_.child_cache_lookup_us;
  }

  InspectionTrace& trace_;
  bool profile_;
  Clock::time_point start_{};
  double before_us_ = 0;
};
}  // namespace

const char* name(InspectorMode mode) {
  switch (mode) {
    case InspectorMode::Unified: return "unified";
    case InspectorMode::HierarchicalEager: return "hierarchical_eager";
    case InspectorMode::HierarchicalSelective: return "hierarchical_selective";
    case InspectorMode::UnifiedOptimized: return "unified_optimized";
    case InspectorMode::HierarchicalCached: return "hierarchical_cached";
  }
  return "invalid";
}

const char* name(InspectionRejection rejection) {
  switch (rejection) {
    case InspectionRejection::None: return "none";
    case InspectionRejection::UnsupportedPolicy: return "unsupported_policy";
    case InspectionRejection::GuardDisabled: return "guard_disabled";
    case InspectionRejection::RiskRejected: return "risk_rejected";
    case InspectionRejection::CostRejected: return "cost_rejected";
  }
  return "invalid";
}

ExecutorCapabilities HardwareInspector::capabilities() const {
  return {generated::config_hash, generated::a8_approved};
}

bool HardwareInspector::backend_available(Backend backend) const {
  return backend == Backend::Scalar || (backend == Backend::Mlir && mlir_available());
}

EligibilityInspector::EligibilityInspector(ExecutorCapabilities capabilities)
    : capabilities_(capabilities) {}

bool EligibilityInspector::supports(const InspectionContext& context, bool sampled) const {
  return capabilities_.a8_approved && policy_matches(context, sampled, capabilities_.config_hash);
}

bool EligibilityInspector::preflight(const InspectionContext& context) const {
  return preflight_eligible(context, capabilities_.config_hash, capabilities_.a8_approved);
}

void EligibilityInspector::evaluate(const InspectionContext& context, InspectionResult& result) const {
  result.supported = supports(context, result.descriptor.sampled);
}

bool EligibilityCache::Key::operator==(const Key& other) const {
  return shape == other.shape && policy_shape == other.policy_shape && policy_id == other.policy_id &&
         config_hash == other.config_hash && compiled_config_hash == other.compiled_config_hash &&
         backend == other.backend && policy_backend == other.policy_backend && clip == other.clip && scale == other.scale &&
         sampled == other.sampled && policy_sampled == other.policy_sampled && a8_approved == other.a8_approved;
}

bool EligibilityCache::resolve(const EligibilityInspector& inspector, const InspectionContext& context,
                               InspectionTrace& trace) {
  const auto& policy = context.policy;
  Key key{};
  time_inspection_stage(context.profile, trace.child_cache_lookup_us, [&] {
    key = {context.shape, policy.shape, policy.id, policy.config_hash, inspector.capabilities_.config_hash,
           context.backend, policy.backend, policy.clip, policy.scale, effectively_sampled(context),
           policy.sampled, inspector.capabilities_.a8_approved};
    trace.child_cache_hit = entry_ && entry_->key == key;
  });
  if (trace.child_cache_hit) return entry_->eligible;

  trace.child_cache_miss = true;
  trace.child_cache_invalidated = entry_.has_value();
  ++trace.child_invocations;
  bool eligible = false;
  time_inspection_stage(context.profile, trace.eligibility_us, [&] { eligible = inspector.preflight(context); });
  entry_ = Entry{key, eligible};
  return eligible;
}

Descriptor LinearInspector::describe(const InspectionContext& context) const {
  return inspect(context.input, context.shape, context.policy.clip, context.sampled);
}

void LinearInspector::evaluate(const InspectionContext& context, InspectionResult& result) const {
  result.risk_ok = context.guard_disabled || risk_accepts(result.descriptor, context.policy);
}

void CostInspector::evaluate(const InspectionContext& context, InspectionResult& result) const {
  result.faster = cost_accepts(result.descriptor, context.policy, result.inspector_us);
}

RootInspector::RootInspector(std::unique_ptr<const OperatorInspector> operation,
                             ExecutorCapabilities capabilities, InspectorMode mode)
    : operation_(std::move(operation)), eligibility_(capabilities), mode_(mode) {
  if (!operation_) throw std::invalid_argument("root inspector requires an operator inspector");
}

Descriptor RootInspector::describe(const InspectionContext& context) const {
  return operation_->describe(context);
}

void RootInspector::preflight(const InspectionContext& context, InspectionTrace& trace, EligibilityCache* cache) const {
  const CoordinationTimer timer(context.profile, trace);
  bool eligible;
  if (cache) {
    eligible = cache->resolve(eligibility_, context, trace);
  } else {
    ++trace.child_invocations;
    time_inspection_stage(context.profile, trace.eligibility_us, [&] { eligible = eligibility_.preflight(context); });
  }
  trace.rejection = preflight_rejection(context, eligible);
  if (trace.rejection != InspectionRejection::None)
    trace.skipped_child_invocations = child_stages - trace.child_invocations;
}

void RootInspector::extract(const InspectionContext& context, InspectionResult& result) const {
  auto& trace = result.trace;
  const CoordinationTimer timer(context.profile, trace);
  ++trace.child_invocations;
  time_inspection_stage(context.profile, trace.descriptor_us, [&] { result.descriptor = describe(context); });
}

void RootInspector::evaluate(const InspectionContext& context, InspectionResult& result) const {
  auto& trace = result.trace;
  const CoordinationTimer timer(context.profile, trace);
  const auto visit = [&](const Inspector& child, double& duration) {
    ++trace.child_invocations;
    time_inspection_stage(context.profile, duration, [&] { child.evaluate(context, result); });
  };
  if (!selective()) {
    visit(eligibility_, trace.eligibility_us);
    visit(*operation_, trace.risk_us);
    visit(cost_, trace.cost_us);
    return;
  }

  result.supported = true;  // Preflight already established eligibility.
  result.risk_ok = context.guard_disabled;
  if (!context.guard_disabled) visit(*operation_, trace.risk_us);
  if (result.risk_ok) visit(cost_, trace.cost_us);
  trace.skipped_child_invocations = child_stages - trace.child_invocations;
}

std::shared_ptr<const RootInspector> InspectorFactory::create(InspectorMode mode, OperatorKind operation,
                                                             Backend backend) {
  if (mode == InspectorMode::Unified || mode == InspectorMode::UnifiedOptimized) return {};
  if (mode != InspectorMode::HierarchicalEager && mode != InspectorMode::HierarchicalSelective &&
      mode != InspectorMode::HierarchicalCached)
    throw std::invalid_argument("unknown inspector mode");

  const HardwareInspector hardware;
  if (!hardware.backend_available(backend))
    throw std::invalid_argument("requested inspector backend is unavailable");

  switch (operation) {
    case OperatorKind::Linear:
      return std::make_shared<const RootInspector>(std::make_unique<LinearInspector>(), hardware.capabilities(), mode);
  }
  throw std::invalid_argument("unsupported inspector operator");
}

InspectorBinding InspectorFactory::bind(InspectorMode mode, OperatorKind operation, Backend backend) {
  return {mode, create(mode, operation, backend)};
}

}  // namespace nm

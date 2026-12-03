#include "neurominds/hierarchical_inspector.hpp"
#include "neurominds/kernels.hpp"
#include "nm_config.hpp"
#include <utility>

namespace nm {

const char* name(InspectorMode mode) {
  switch (mode) {
    case InspectorMode::Unified: return "unified";
    case InspectorMode::HierarchicalEager: return "hierarchical_eager";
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

void EligibilityInspector::evaluate(const InspectionContext& context, InspectionResult& result) const {
  result.supported = supports_a8(context, result.descriptor,
                                 capabilities_.config_hash, capabilities_.a8_approved);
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
                             ExecutorCapabilities capabilities)
    : operation_(std::move(operation)), eligibility_(capabilities) {
  if (!operation_) throw std::invalid_argument("root inspector requires an operator inspector");
}

Descriptor RootInspector::describe(const InspectionContext& context) const {
  return operation_->describe(context);
}

void RootInspector::evaluate(const InspectionContext& context, InspectionResult& result) const {
  const Inspector* stages[] = {&eligibility_, operation_.get(), &cost_};
  for (const auto* stage : stages) stage->evaluate(context, result);
}

std::shared_ptr<const RootInspector> InspectorFactory::create(InspectorMode mode, OperatorKind operation,
                                                             Backend backend) {
  if (mode == InspectorMode::Unified) return {};
  if (mode != InspectorMode::HierarchicalEager) throw std::invalid_argument("unknown inspector mode");

  const HardwareInspector hardware;
  if (!hardware.backend_available(backend))
    throw std::invalid_argument("requested inspector backend is unavailable");

  switch (operation) {
    case OperatorKind::Linear:
      return std::make_shared<const RootInspector>(std::make_unique<LinearInspector>(), hardware.capabilities());
  }
  throw std::invalid_argument("unsupported inspector operator");
}

}  // namespace nm

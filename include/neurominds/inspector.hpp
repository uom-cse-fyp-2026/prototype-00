#pragma once
#include "types.hpp"

namespace nm {

struct InspectionContext {
  const std::vector<float>& input;
  const Shape& shape;
  const Policy& policy;
  Backend backend;
  bool sampled = false;
  bool guard_disabled = false;
};

struct InspectionResult {
  Descriptor descriptor;
  double inspector_us = 0;
  bool supported = false;
  bool risk_ok = false;
  bool faster = false;
};

// Compute current features using a full scan or deterministic bounded sampling.
// Kernel preparation later validates every activation even if inspection sampled only a subset.
Descriptor inspect(const std::vector<float>& input, const Shape& shape, float clip,
                   bool sampled = false);

// Calibrated maximum/clipping predicate; empirical risk prediction, not quality certification.
bool risk_accepts(const Descriptor& descriptor, const Policy& policy);

// Require mean/p95 cost benefit including overhead. Descriptor is presently unused by the model.
bool cost_accepts(const Descriptor& descriptor, const Policy& policy, double measured_inspector_us);

// Selection support check shared by both inspectors. Final validation is in Executor::execute().
inline bool supports_a8(const InspectionContext& context, const Descriptor& descriptor,
                        std::uint64_t config_hash, bool a8_approved) {
  const auto& policy = context.policy;
  return policy.shape == context.shape && policy.backend == context.backend &&
         policy.config_hash == config_hash && policy.sampled == descriptor.sampled &&
         policy.id != 0 && a8_approved;
}

// Evaluate the original flat checks on a freshly measured descriptor and inspection duration.
void evaluate_unified(const InspectionContext& context, InspectionResult& result);

// Build the shape/features/config/policy/backend/mode identity used for plan reuse.
PlanKey plan_key(const Shape& shape, const Descriptor& descriptor, const Policy& policy,
                 Backend backend, bool guard_disabled = false);

// Checksum plan metadata, excluding the checksum itself. Tensor contents are not hashed.
std::uint64_t validity_key(const Plan& plan);

}  // namespace nm

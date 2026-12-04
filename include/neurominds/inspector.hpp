#pragma once
#include "types.hpp"
#include <cmath>

namespace nm {

struct InspectionContext {
  const std::vector<float>& input;
  const Shape& shape;
  const Policy& policy;
  Backend backend;
  bool sampled = false;
  bool guard_disabled = false;
  bool profile = false;
};

struct InspectionResult {
  Descriptor descriptor;
  double inspector_us = 0;
  bool supported = false;
  bool risk_ok = false;
  bool faster = false;
  InspectionTrace trace;
};

// Compute current features using a full scan or deterministic bounded sampling.
// Kernel preparation later validates every activation even if inspection sampled only a subset.
Descriptor inspect(const std::vector<float>& input, const Shape& shape, float clip,
                   bool sampled = false);

// Calibrated maximum/clipping/reconstruction predicate; empirical prediction, not quality certification.
bool risk_accepts(const Descriptor& descriptor, const Policy& policy);

// Require mean/p95 cost benefit including overhead. Descriptor is presently unused by the model.
bool cost_accepts(const Descriptor& descriptor, const Policy& policy, double measured_inspector_us);

// Selection support check shared by both inspectors. Final validation is in Executor::execute().
inline bool policy_matches(const InspectionContext& context, bool sampled, std::uint64_t config_hash) {
  const auto& policy = context.policy;
  return policy.shape == context.shape && policy.backend == context.backend &&
         policy.config_hash == config_hash && policy.sampled == sampled && policy.id != 0;
}

inline bool valid_activation_policy(const Policy& policy) {
  return std::isfinite(policy.scale) && policy.scale > 0 &&
         std::isfinite(policy.clip) && policy.clip > 0;
}

bool effectively_sampled(const InspectionContext&);
bool preflight_eligible(const InspectionContext&, std::uint64_t config_hash, bool a8_approved);
InspectionRejection preflight_rejection(const InspectionContext&, bool eligible);

// The flat control applies the selective checks without constructing inspector children.
void preflight_unified_optimized(const InspectionContext&, InspectionTrace&);
void evaluate_unified_optimized(const InspectionContext&, InspectionResult&);

template <typename Operation>
void time_inspection_stage(bool profile, double& duration, Operation operation) {
  if (!profile) {
    operation();
    return;
  }
  const auto start = Clock::now();
  operation();
  duration = elapsed_us(start);
}

// Evaluate the original flat checks on a freshly measured descriptor and inspection duration.
void evaluate_unified(const InspectionContext& context, InspectionResult& result);

// Build the shape/features/config/policy/backend/mode identity used for plan reuse.
PlanKey plan_key(const Shape& shape, const Descriptor& descriptor, const Policy& policy,
                 Backend backend, bool guard_disabled = false);

// Checksum plan metadata, excluding the checksum itself. Tensor contents are not hashed.
std::uint64_t validity_key(const Plan& plan);

}  // namespace nm

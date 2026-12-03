#pragma once
#include "inspector.hpp"
#include <memory>

namespace nm {

enum class InspectorMode { Unified, HierarchicalEager };
enum class OperatorKind { Linear };

const char* name(InspectorMode mode);

class Inspector {
 public:
  virtual ~Inspector() = default;
  virtual void evaluate(const InspectionContext& context, InspectionResult& result) const = 0;
};

// Only compiled capabilities are needed for the current generic CPU executors.
struct ExecutorCapabilities {
  std::uint64_t config_hash;
  bool a8_approved;
};

class HardwareInspector final {
 public:
  ExecutorCapabilities capabilities() const;
  bool backend_available(Backend backend) const;
};

class EligibilityInspector final : public Inspector {
 public:
  explicit EligibilityInspector(ExecutorCapabilities capabilities);
  void evaluate(const InspectionContext& context, InspectionResult& result) const override;

 private:
  ExecutorCapabilities capabilities_;
};

class OperatorInspector : public Inspector {
 public:
  virtual Descriptor describe(const InspectionContext& context) const = 0;
};

class LinearInspector final : public OperatorInspector {
 public:
  Descriptor describe(const InspectionContext& context) const override;
  void evaluate(const InspectionContext& context, InspectionResult& result) const override;
};

class CostInspector final : public Inspector {
 public:
  void evaluate(const InspectionContext& context, InspectionResult& result) const override;
};

// Immutable after construction. Per-invocation facts are supplied by the caller.
class RootInspector final : public Inspector {
 public:
  RootInspector(std::unique_ptr<const OperatorInspector> operation, ExecutorCapabilities capabilities);
  const OperatorInspector& operator_inspector() const { return *operation_; }

  Descriptor describe(const InspectionContext& context) const;
  void evaluate(const InspectionContext& context, InspectionResult& result) const override;

 private:
  std::unique_ptr<const OperatorInspector> operation_;
  EligibilityInspector eligibility_;
  CostInspector cost_;
};

class InspectorFactory {
 public:
  // The unified baseline has no inspector objects. Operator and backend come from the workload;
  // policy and activation data are evaluated per call so layers can share an immutable root.
  static std::shared_ptr<const RootInspector> create(InspectorMode mode, OperatorKind operation,
                                                     Backend backend);
};

}  // namespace nm

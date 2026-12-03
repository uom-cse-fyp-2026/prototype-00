#pragma once
#include "inspector.hpp"
#include <memory>

namespace nm {

enum class InspectorMode { Unified, HierarchicalEager, HierarchicalSelective, UnifiedOptimized, HierarchicalCached };
enum class OperatorKind { Linear };

const char* name(InspectorMode mode);
const char* name(InspectionRejection rejection);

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
  bool supports(const InspectionContext& context, bool sampled) const;
  bool preflight(const InspectionContext& context) const;
  void evaluate(const InspectionContext& context, InspectionResult& result) const override;

 private:
  friend class EligibilityCache;
  ExecutorCapabilities capabilities_;
};

// One eligibility slot per executor. The bound root supplies immutable compiled capabilities.
class EligibilityCache {
 public:
  bool resolve(const EligibilityInspector&, const InspectionContext&, InspectionTrace&);

 private:
  struct Key {
    Shape shape, policy_shape;
    std::uint64_t policy_id, config_hash, compiled_config_hash;
    Backend backend, policy_backend;
    float clip, scale;
    bool sampled, policy_sampled, a8_approved;
    bool operator==(const Key&) const;
  };
  struct Entry { Key key; bool eligible; };
  std::optional<Entry> entry_;
};

class OperatorInspector : public Inspector {
 public:
  virtual Descriptor describe(const InspectionContext& context) const = 0;
  virtual std::size_t metadata_bytes() const { return sizeof(*this); }
};

class LinearInspector final : public OperatorInspector {
 public:
  std::size_t metadata_bytes() const override { return sizeof(*this); }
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
  RootInspector(std::unique_ptr<const OperatorInspector> operation, ExecutorCapabilities capabilities,
                InspectorMode mode = InspectorMode::HierarchicalEager);
  const OperatorInspector& operator_inspector() const { return *operation_; }

  Descriptor describe(const InspectionContext& context) const;
  bool selective() const { return mode_ == InspectorMode::HierarchicalSelective || cached(); }
  bool cached() const { return mode_ == InspectorMode::HierarchicalCached; }
  std::size_t metadata_bytes() const { return sizeof(*this) + operation_->metadata_bytes(); }
  // Call preflight before extraction in selective mode. A rejection needs no descriptor.
  void preflight(const InspectionContext& context, InspectionTrace& trace, EligibilityCache* cache = nullptr) const;
  void extract(const InspectionContext& context, InspectionResult& result) const;
  void evaluate(const InspectionContext& context, InspectionResult& result) const override;

 private:
  std::unique_ptr<const OperatorInspector> operation_;
  EligibilityInspector eligibility_;
  CostInspector cost_;
  InspectorMode mode_;
};

struct InspectorBinding {
  InspectorMode mode;
  std::shared_ptr<const RootInspector> root;
};

class InspectorFactory {
 public:
  // The unified baseline has no inspector objects. Operator and backend come from the workload;
  // policy and activation data are evaluated per call so layers can share an immutable root.
  static std::shared_ptr<const RootInspector> create(InspectorMode mode, OperatorKind operation,
                                                     Backend backend);
  static InspectorBinding bind(InspectorMode mode, OperatorKind operation, Backend backend);
};

}  // namespace nm

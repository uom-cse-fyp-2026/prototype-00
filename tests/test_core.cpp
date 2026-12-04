#include "neurominds/experiments.hpp"
#include "neurominds/kernels.hpp"
#include "nm_config.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <utility>

namespace {
void check(bool condition, const char* expression, int line) {
  if (!condition) throw std::runtime_error(std::string("line ") + std::to_string(line) + ": " + expression);
}
#define CHECK(expression) check((expression), #expression, __LINE__)
template<typename F> void rejects(F f) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  CHECK(rejected);
}
float bits(std::uint32_t value) { float f; std::memcpy(&f, &value, sizeof(f)); return f; }
void close(float a, float b, float tolerance = 1e-5f) { CHECK(std::abs(a - b) <= tolerance); }
nm::Policy fixture(nm::Shape s, nm::Backend backend) {
  nm::Policy p;
  p.id = 123; p.config_hash = nm::generated::config_hash; p.shape = s; p.backend = backend;
  p.clip = 4; p.scale = 4.0f / 127; p.max_abs_limit = 4; p.clipping_limit = 0;
  p.bf16_us = 100000; p.bf16_p95_us = 100001; p.a8_us = .001; p.a8_p95_us = .002;
  p.inspection_us = 1; p.decision_us = 1; p.guard_enabled = true;
  p.calibration_seed = 42; p.calibration_count = 64; p.environment_key = nm::environment_key();
  return p;
}
void packing() {
  for (int low = -8; low <= 7; ++low) for (int high = -8; high <= 7; ++high) {
    auto packed = nm::pack_nibbles(low, high);
    CHECK(nm::unpack_nibble(packed, false) == low);
    CHECK(nm::unpack_nibble(packed, true) == high);
  }
  CHECK(nm::pack_nibbles(-8, 7) == 0x78);
  rejects([] { nm::pack_nibbles(-9, 0); });
  rejects([] { nm::pack_nibbles(0, 8); });
}
void weight_scales_and_tails() {
  nm::Shape s{1, 5, 2, 3};
  std::vector<float> original{7, -7, 0, 14, -14, 0, 0, 0, 0, 0};
  auto w = nm::quantize_weights(original, s);
  CHECK(w.data.size() == 6 && w.scales.size() == 4);
  CHECK(w.bytes() == 22);
  close(w.scales[0], 1); close(w.scales[1], 2); close(w.scales[2], 1); close(w.scales[3], 1);
  CHECK(nm::weight_value(w, 0, 0) == 7 && nm::weight_value(w, 0, 1) == -7);
  CHECK(nm::unpack_nibble(w.data[2], true) == 0); // odd-row padding cannot spill into the next row
  const auto dequantized = nm::dequantize_weights(w);
  CHECK(dequantized == original);
  w.data.pop_back(); rejects([&] { w.validate(); });
  rejects([&] { nm::quantize_weights({1}, s); });
}
void bf16_conversion() {
  CHECK(nm::to_bf16(1.0f) == 0x3f80);
  CHECK(nm::to_bf16(-1.0f) == 0xbf80);
  CHECK(nm::to_bf16(bits(0x3f808000)) == 0x3f80); // tie, even retained LSB
  CHECK(nm::to_bf16(bits(0x3f818000)) == 0x3f82); // tie, odd retained LSB
  CHECK(nm::to_bf16(bits(0xbf808000)) == 0xbf80);
  CHECK(nm::to_bf16(bits(0x80000000)) == 0x8000); // negative zero
  CHECK(std::isinf(nm::from_bf16(nm::to_bf16(std::numeric_limits<float>::infinity()))));
  CHECK(std::isnan(nm::from_bf16(nm::to_bf16(bits(0x7f800001)))));
  CHECK(nm::from_bf16(nm::to_bf16(1e-40f)) >= 0);
}
void a8_conversion() {
  CHECK(nm::to_a8(.5f, 1) == 1 && nm::to_a8(-.5f, 1) == -1);
  CHECK(nm::to_a8(10000, 1) == 127 && nm::to_a8(-10000, 1) == -127);
  CHECK(nm::to_a8(0, 1) == 0);
  rejects([] { nm::to_a8(1, 0); });
  rejects([] { nm::to_a8(std::numeric_limits<float>::quiet_NaN(), 1); });
}
void integer_accumulation() {
  nm::Shape s{1, 3, 1, 2};
  nm::PackedWeights w{3, 1, 2, {nm::pack_nibbles(-8, 7), nm::pack_nibbles(-1, 0)}, {.5f, 2.0f}};
  w.validate();
  std::vector<float> y(1);
  nm::a8_scalar({-127, 127, -1}, w, s, .25f, y);
  close(y[0], 238.625f);
}
void dimensions_and_extremes() {
  rejects([] { nm::validate_shape({0, 4, 3, 2}); });
  rejects([] { nm::validate_shape({1, 0, 3, 2}); });
  rejects([] { nm::validate_shape({1, 4, 3, 0}); });
  rejects([] { nm::validate_shape({1, nm::generated::max_input + 1, 3, 2}); });
  rejects([] { nm::product(std::numeric_limits<std::size_t>::max(), 2); });
  nm::Shape s{1, 3, 1, 2};
  auto w = nm::quantize_weights({1, -1, .5f}, s);
  std::vector<float> y; double prep = 0, kernel = 0;
  nm::run_kernel({0, 0, 0}, w, s, nm::Variant::A8, 1, nm::Backend::Scalar, y, prep, kernel);
  CHECK(y.size() == 1 && y[0] == 0);
  close(static_cast<float>(nm::relative_l2({0}, {0})), 0);
  nm::run_kernel({1e-30f, -1e-30f, 1e-30f}, w, s, nm::Variant::Bf16, 1, nm::Backend::Scalar, y, prep, kernel);
  CHECK(std::isfinite(y[0]));
  rejects([&] { nm::run_kernel({1, 2}, w, s, nm::Variant::A8, 1, nm::Backend::Scalar, y, prep, kernel); });
  rejects([&] { nm::run_kernel({1, 2, 3}, w, s, nm::Variant::A8, 1, static_cast<nm::Backend>(99), y, prep, kernel); });
  rejects([&] { nm::run_kernel({std::numeric_limits<float>::max(), 0, 0}, w, s, nm::Variant::Bf16, 1, nm::Backend::Scalar, y, prep, kernel); });
  w.scales[0] = 0; rejects([&] { w.validate(); });
}
void kernels(nm::Backend backend) {
  const nm::Shape shapes[] = {{1, 5, 3, 3}, {4, 33, 7, 16}, {8, 65, 9, 128}, {1, 128, 17, 32}};
  for (auto shape : shapes) {
    auto x = nm::synthetic_input(shape, "mixed", 1234);
    auto w = nm::quantize_weights(nm::synthetic_weights(shape, 987), shape);
    for (auto variant : {nm::Variant::Bf16, nm::Variant::A8}) {
      std::vector<float> y, scalar; double prep = 0, kernel = 0;
      nm::run_kernel(x, w, shape, variant, .04f, backend, y, prep, kernel);
      CHECK(y.size() == shape.outputs());
      const auto reference = nm::variant_reference(x, w, shape, variant, .04f);
      CHECK(nm::relative_l2(y, reference) < 2e-5);
      nm::run_kernel(x, w, shape, variant, .04f, nm::Backend::Scalar, scalar, prep, kernel);
      CHECK(nm::relative_l2(y, scalar) < 2e-5);
    }
  }
}
void inspector() {
  nm::Shape s{1, 4, 1, 2};
  auto d = nm::inspect({0, -1, 2, -5}, s, 2);
  close(d.max_abs, 5); close(d.mean_abs, 2); close(d.percentile99, 5);
  close(d.clipping_fraction, .25f); close(d.outlier_fraction, .5f);
  CHECK(d.observed == 4 && d.bytes_read == 16 && !d.sampled);
  auto sampled = nm::inspect({0, -1, 2, -5}, s, 2, true);
  CHECK(!sampled.sampled && sampled.bucket == d.bucket);
  s.input = nm::generated::sample_size * 2;
  auto large = nm::inspect(std::vector<float>(s.input, 1), s, 2, true);
  CHECK(large.sampled && large.observed == nm::generated::sample_size);
  rejects([&] { nm::inspect({1}, s, 2); });
}
void guard_calibration() {
  nm::Policy p;
  std::vector<nm::CalibrationRow> rows;
  for (unsigned i = 0; i < 12; ++i) { nm::Descriptor d; d.max_abs = 1 + i * .01; d.observed = 100; rows.push_back({d, .001, .001}); }
  nm::Descriptor unsafe; unsafe.max_abs = 50; unsafe.clipping_fraction = .1; unsafe.observed = 100;
  rows.push_back({unsafe, .8, .001});
  nm::fit_guard(p, rows);
  CHECK(p.guard_enabled && nm::risk_accepts(rows[0].descriptor, p) && !nm::risk_accepts(unsafe, p));
  rows.push_back({rows[0].descriptor, .8, .001});
  nm::fit_guard(p, rows); // indistinguishable unsafe input prevents any zero-false-safe acceptance
  CHECK(!p.guard_enabled);
}
void deterministic_splits() {
  std::set<std::uint64_t> calibration, heldout;
  for (unsigned i = 0; i < 1000; ++i) {
    auto a = nm::split_seed(42, false, i), b = nm::split_seed(42, true, i);
    CHECK(a == nm::split_seed(42, false, i));
    calibration.insert(a); heldout.insert(b);
  }
  CHECK(calibration.size() == 1000 && heldout.size() == 1000);
  for (auto value : calibration) CHECK(heldout.count(value) == 0);
  nm::Shape shape{1, 16, 3, 4};
  CHECK(nm::synthetic_input(shape, "normal", 42) == nm::synthetic_input(shape, "normal", 42));
}
void quality_is_separate() {
  nm::Shape shape{1, 4, 1, 4};
  auto w = nm::quantize_weights({1, 1, 1, 1}, shape);
  std::vector<float> x{40, 0, 0, 0}, y; double prep, kernel;
  const auto reference = nm::w4_reference(x, w, shape);
  nm::run_kernel(x, w, shape, nm::Variant::A8, 1.0f / 127, nm::Backend::Scalar, y, prep, kernel);
  CHECK(nm::relative_l2(y, reference) > .9);
  CHECK(nm::relative_l2(y, nm::variant_reference(x, w, shape, nm::Variant::A8, 1.0f / 127)) < 1e-6);
}
void cache_and_executor(nm::Backend backend, nm::InspectorMode mode = nm::InspectorMode::Unified) {
  nm::Shape s{1, 64, 8, 32};
  auto p = fixture(s, backend);
  auto w = nm::quantize_weights(nm::synthetic_weights(s, 42), s);
  std::vector<float> x(s.inputs(), .1f);
  nm::Executor executor(2, nm::InspectorFactory::create(mode, nm::OperatorKind::Linear, backend));
  auto first = executor.adaptive(x, w, s, p, backend);
  CHECK(!first.cache_hit && first.variant == nm::Variant::A8);
  auto second = executor.adaptive(x, w, s, p, backend);
  CHECK(second.cache_hit && second.variant == nm::Variant::A8);
  auto outliers = x; outliers[4] = 50;
  auto rejected = executor.adaptive(outliers, w, s, p, backend);
  CHECK(rejected.fallback && rejected.variant == nm::Variant::Bf16);
  auto returned = executor.adaptive(x, w, s, p, backend);
  CHECK(returned.cache_hit);
  CHECK(first.plan && first.descriptor);
  auto bad = *first.plan; ++bad.config_version;
  auto fallback = executor.execute(x, w, s, p, backend, bad, *first.descriptor);
  CHECK(fallback.fallback && fallback.variant == nm::Variant::Bf16);
  bad = *first.plan; bad.variant = static_cast<nm::Variant>(99); bad.validity_key = nm::validity_key(bad);
  CHECK(executor.execute(x, w, s, p, backend, bad, *first.descriptor).fallback);
  const auto old_invalidations = executor.counters().invalidations;
  ++p.id;
  executor.adaptive(x, w, s, p, backend);
  CHECK(executor.counters().invalidations > old_invalidations);
  p.bf16_us = p.bf16_p95_us = .000001;
  CHECK(executor.adaptive(x, w, s, p, backend).variant == nm::Variant::Bf16);
}
void same_bucket_rechecks_guard(nm::InspectorMode mode = nm::InspectorMode::Unified) {
  nm::Shape s{1, 64, 2, 32};
  auto p = fixture(s, nm::Backend::Scalar); p.max_abs_limit = 1.03;
  auto w = nm::quantize_weights(nm::synthetic_weights(s, 42), s);
  nm::Executor e(2, nm::InspectorFactory::create(mode, nm::OperatorKind::Linear, p.backend));
  std::vector<float> low(s.inputs(), 1.02f), high(s.inputs(), 1.04f);
  auto a = e.adaptive(low, w, s, p, p.backend), b = e.adaptive(high, w, s, p, p.backend);
  CHECK(a.descriptor && b.descriptor && a.descriptor->bucket == b.descriptor->bucket);
  CHECK(a.variant == nm::Variant::A8);
  CHECK(b.cache_hit && b.fallback && b.variant == nm::Variant::Bf16);
  auto ablation = e.adaptive(high, w, s, p, p.backend, false, true);
  CHECK(!ablation.cache_hit && !ablation.fallback && ablation.variant == nm::Variant::A8);
  CHECK(ablation.plan && ablation.plan->key.guard_disabled);
}

class RecordingOperator final : public nm::OperatorInspector {
 public:
  nm::Descriptor describe(const nm::InspectionContext& context) const override {
    ++scans;
    return linear_.describe(context);
  }

  void evaluate(const nm::InspectionContext& context, nm::InspectionResult& result) const override {
    CHECK(scans > evaluations);
    CHECK(result.supported && !result.faster);
    ++evaluations;
    linear_.evaluate(context, result);
  }

  mutable unsigned scans = 0;
  mutable unsigned evaluations = 0;

 private:
  nm::LinearInspector linear_;
};

void inspector_factory_and_coordination() {
  using nm::Backend;
  using nm::InspectorMode;
  using nm::OperatorKind;
  constexpr auto eager = InspectorMode::HierarchicalEager;
  CHECK(!nm::InspectorFactory::create(InspectorMode::Unified, OperatorKind::Linear, Backend::Scalar));
  auto root = nm::InspectorFactory::create(eager, OperatorKind::Linear, Backend::Scalar);
  CHECK(root != nullptr);
  CHECK(dynamic_cast<const nm::LinearInspector*>(&root->operator_inspector()));
  rejects([] { nm::InspectorFactory::create(eager, static_cast<OperatorKind>(99), Backend::Scalar); });
  rejects([] { nm::InspectorFactory::create(eager, OperatorKind::Linear, static_cast<Backend>(99)); });
  if (!nm::mlir_available()) {
    rejects([] { nm::InspectorFactory::create(eager, OperatorKind::Linear, Backend::Mlir); });
  }

  const nm::Shape shape{1, 4, 2, 2};
  const auto policy = fixture(shape, Backend::Scalar);
  const std::vector<float> input(shape.inputs(), .5f);
  const nm::InspectionContext context{input, shape, policy, policy.backend};
  auto recording = std::make_unique<RecordingOperator>();
  const auto* operator_observer = recording.get();
  const nm::RootInspector composite(std::move(recording), nm::HardwareInspector{}.capabilities());
  for (unsigned invocation = 1; invocation <= 2; ++invocation) {
    nm::InspectionResult result;
    result.inspector_us = 1;
    composite.extract(context, result);
    const nm::Inspector& inspector = composite;
    inspector.evaluate(context, result);
    CHECK(result.descriptor.observed == input.size());
    CHECK(result.supported && result.risk_ok && result.faster);
    CHECK(result.trace.child_invocations == 4 && result.trace.skipped_child_invocations == 0);
    CHECK(operator_observer->scans == invocation && operator_observer->evaluations == invocation);
  }
}

void hierarchical_decision_parity(nm::Backend backend) {
  const nm::Shape shape{2, nm::generated::sample_size, 2, 32};
  auto policy = fixture(shape, backend);
  policy.max_abs_limit = 1;
  policy.bf16_us = 100;
  policy.a8_us = 85;
  policy.bf16_p95_us = 120;
  policy.a8_p95_us = 110;
  policy.decision_us = 2;
  auto root = nm::InspectorFactory::create(nm::InspectorMode::HierarchicalEager, nm::OperatorKind::Linear, backend);
  auto selective = nm::InspectorFactory::create(nm::InspectorMode::HierarchicalSelective, nm::OperatorKind::Linear, backend);
  auto cached = nm::InspectorFactory::create(nm::InspectorMode::HierarchicalCached, nm::OperatorKind::Linear, backend);
  nm::EligibilityCache child_cache;
  auto compare = [&](const nm::InspectionContext& context, double inspection_us, bool supported, bool risk_ok) {
    nm::InspectionResult flat{nm::inspect(context.input, context.shape, context.policy.clip, context.sampled), inspection_us, false, false, false, {}};
    nm::InspectionResult tree{root->describe(context), inspection_us, false, false, false, {}};
    nm::evaluate_unified(context, flat);
    root->evaluate(context, tree);
    const auto& a = flat.descriptor;
    const auto& b = tree.descriptor;
    CHECK(a.max_abs == b.max_abs && a.mean_abs == b.mean_abs && a.percentile99 == b.percentile99);
    CHECK(a.outlier_fraction == b.outlier_fraction && a.clipping_fraction == b.clipping_fraction);
    CHECK(a.observed == b.observed && a.bytes_read == b.bytes_read && a.sampled == b.sampled && a.bucket == b.bucket);
    CHECK(flat.supported == tree.supported && tree.supported == supported);
    CHECK(flat.risk_ok == tree.risk_ok && tree.risk_ok == risk_ok);
    CHECK(flat.faster == tree.faster && tree.faster == (inspection_us < 8));
    nm::InspectionResult choice;
    choice.inspector_us = inspection_us;
    selective->preflight(context, choice.trace);
    if (choice.trace.rejection == nm::InspectionRejection::None) {
      selective->extract(context, choice);
      selective->evaluate(context, choice);
      CHECK(choice.descriptor.bucket == b.bucket);
    }
    nm::InspectionResult optimized;
    optimized.inspector_us = inspection_us;
    nm::preflight_unified_optimized(context, optimized.trace);
    if (optimized.trace.rejection == nm::InspectionRejection::None) {
      optimized.descriptor = b;
      nm::evaluate_unified_optimized(context, optimized);
    }
    const bool expected_a8 = tree.supported && tree.risk_ok && tree.faster;
    CHECK((choice.supported && choice.risk_ok && choice.faster) == expected_a8);
    CHECK((optimized.supported && optimized.risk_ok && optimized.faster) == expected_a8);
    nm::InspectionResult reused;
    reused.inspector_us = inspection_us;
    cached->preflight(context, reused.trace, &child_cache);
    if (reused.trace.rejection == nm::InspectionRejection::None) {
      cached->extract(context, reused);
      cached->evaluate(context, reused);
    }
    CHECK((reused.supported && reused.risk_ok && reused.faster) == expected_a8);
  };
  for (bool sampled : {false, true}) {
    policy.sampled = sampled;
    const std::vector<float> safe(shape.inputs(), 1.0f), unsafe(shape.inputs(), 1.05f);
    for (double us : {7.5, 8.0, 8.5}) {
      compare({safe, shape, policy, backend, sampled}, us, true, true);
      compare({unsafe, shape, policy, backend, sampled}, us, true, false);
      compare({unsafe, shape, policy, backend, sampled, true}, us, true, true);
    }
    compare({safe, shape, policy, backend, !sampled}, 7.5, false, true);
    auto mismatch = policy;
    mismatch.backend = backend == nm::Backend::Scalar ? nm::Backend::Mlir : nm::Backend::Scalar;
    compare({safe, shape, mismatch, backend, sampled}, 7.5, false, true);
    mismatch = policy;
    mismatch.config_hash ^= 1;
    compare({safe, shape, mismatch, backend, sampled}, 7.5, false, true);
    mismatch = policy;
    mismatch.id = 0;
    compare({safe, shape, mismatch, backend, sampled}, 7.5, false, true);
  }
}

void hierarchical_isolation_and_invalid_input(nm::InspectorMode mode = nm::InspectorMode::HierarchicalEager) {
  const nm::Shape shape{2, nm::generated::sample_size, 2, 32};
  const auto backend = nm::Backend::Scalar;
  auto policy = fixture(shape, backend);
  const auto weights = nm::quantize_weights(nm::synthetic_weights(shape, 42), shape);
  const auto other_weights = nm::quantize_weights(nm::synthetic_weights(shape, 43), shape);
  auto root = nm::InspectorFactory::create(mode, nm::OperatorKind::Linear, backend);
  nm::Executor first(2, root), second(2, root), warmup(2, root);
  std::vector<float> input(shape.inputs(), .5f);
  warmup.adaptive(input, weights, shape, policy, backend);
  CHECK(!first.adaptive(input, weights, shape, policy, backend).cache_hit);
  CHECK(!second.adaptive(input, other_weights, shape, policy, backend).cache_hit);

  auto other_policy = policy;
  ++other_policy.id;
  other_policy.max_abs_limit = .4;
  const auto rejected = second.adaptive(input, other_weights, shape, other_policy, backend);
  CHECK(rejected.fallback && rejected.variant == nm::Variant::Bf16);
  CHECK(second.counters().invalidations > 0);
  const auto retained = first.adaptive(input, weights, shape, policy, backend);
  CHECK(retained.cache_hit && retained.variant == nm::Variant::A8);
  CHECK(first.counters().invalidations == 0);

  auto wrong_backend = policy;
  wrong_backend.backend = nm::Backend::Mlir;
  auto fallback = first.adaptive(input, weights, shape, wrong_backend, backend, false, true);
  CHECK(fallback.fallback && fallback.variant == nm::Variant::Bf16);
  auto bad_weights = weights;
  bad_weights.scales[0] = 0;
  rejects([&] { first.adaptive(input, bad_weights, shape, policy, backend); });
  rejects([&] { first.adaptive({.5f}, weights, shape, policy, backend); });

  policy.sampled = true;
  input[1] = std::numeric_limits<float>::quiet_NaN();  // The first two sample indices are 0 and at least 2.
  CHECK(root->describe({input, shape, policy, backend, true}).sampled);
  rejects([&] { first.adaptive(input, weights, shape, policy, backend, true, true); });
  rejects([&] { first.adaptive(input, weights, shape, policy, backend, false, false); });
}

void selective_dispatch(nm::Backend backend) {
  using nm::InspectionRejection;
  using nm::Variant;
  const nm::Shape shape{2, nm::generated::sample_size, 2, 32};
  const auto weights = nm::quantize_weights(nm::synthetic_weights(shape, 42), shape);
  const std::vector<float> safe(shape.inputs(), .5f), unsafe(shape.inputs(), 10.f);
  auto guarded = fixture(shape, backend);
  auto disabled = guarded;
  disabled.id = 124;
  disabled.guard_enabled = false;
  auto unsupported = guarded;
  unsupported.id = 125;
  unsupported.config_hash ^= 1;
  auto expensive = guarded;
  expensive.id = 126;
  expensive.bf16_us = expensive.bf16_p95_us = .000001;

  auto operation = std::make_unique<RecordingOperator>();
  const auto* observed = operation.get();
  auto root = std::make_shared<const nm::RootInspector>(std::move(operation), nm::HardwareInspector{}.capabilities(),
                                                        nm::InspectorMode::HierarchicalSelective);
  nm::Executor selective(4, root, true);
  auto flat = nm::InspectorFactory::bind(nm::InspectorMode::UnifiedOptimized, nm::OperatorKind::Linear, backend);
  CHECK(!flat.root);
  nm::Executor optimized(4, flat, true);
  const auto cached_binding = nm::InspectorFactory::bind(nm::InspectorMode::HierarchicalCached, nm::OperatorKind::Linear, backend);
  nm::Executor cached(4, cached_binding, true);
  nm::Executor eager(4, nm::InspectorFactory::create(nm::InspectorMode::HierarchicalEager, nm::OperatorKind::Linear, backend));
  const auto compare = [&](const nm::Policy& policy, const std::vector<float>& input,
                           bool ablation, Variant variant, InspectionRejection rejection,
                           unsigned children, bool lookup) {
    const auto flat_output = eager.adaptive(input, weights, shape, policy, backend, false, ablation);
    const auto result = selective.adaptive(input, weights, shape, policy, backend, false, ablation);
    const auto flat_selective = optimized.adaptive(input, weights, shape, policy, backend, false, ablation);
    CHECK(flat_selective.output == result.output && flat_selective.variant == result.variant);
    CHECK(flat_selective.fallback == result.fallback && flat_selective.cache_hit == result.cache_hit);
    CHECK(flat_selective.cache_lookup == lookup && flat_selective.inspection.rejection == rejection);
    CHECK(flat_selective.inspection.child_invocations == 0 && flat_selective.inspection.root_us == 0);
    const auto child_cached = cached.adaptive(input, weights, shape, policy, backend, false, ablation);
    CHECK(child_cached.output == result.output && child_cached.variant == result.variant);
    CHECK(child_cached.fallback == result.fallback && child_cached.cache_lookup == lookup);
    CHECK(child_cached.inspection.rejection == rejection && child_cached.cache_hit == result.cache_hit);
    CHECK(result.output == flat_output.output);
    CHECK(result.variant == flat_output.variant && result.variant == variant);
    CHECK(result.fallback == flat_output.fallback);
    CHECK(result.cache_lookup == lookup && result.descriptor.has_value() == lookup && result.plan.has_value() == lookup);
    CHECK(result.inspection.rejection == rejection && result.inspection.profiled);
    CHECK(result.inspection.child_invocations == children && result.inspection.skipped_child_invocations == 4 - children);
    if (lookup) {
      CHECK(result.plan->validity_key == nm::validity_key(*result.plan));
    } else {
      CHECK(!result.cache_hit && result.inspector_us == 0 && result.inspection.descriptor_us == 0);
      CHECK(result.inspection.risk_us == 0 && result.inspection.cost_us == 0);
    }
    if (rejection == InspectionRejection::RiskRejected) CHECK(result.inspection.cost_us == 0);
    return result.cache_hit;
  };

  compare(disabled, safe, false, Variant::Bf16, InspectionRejection::GuardDisabled, 1, false);
  compare(unsupported, safe, false, Variant::Bf16, InspectionRejection::UnsupportedPolicy, 1, false);
  compare(unsupported, safe, true, Variant::Bf16, InspectionRejection::UnsupportedPolicy, 1, false);
  CHECK(observed->scans == 0 && observed->evaluations == 0);
  CHECK(selective.counters().hits == 0 && selective.counters().misses == 0);
  compare(guarded, unsafe, false, Variant::Bf16, InspectionRejection::RiskRejected, 3, true);
  CHECK(observed->scans == 1 && observed->evaluations == 1);
  compare(expensive, safe, false, Variant::Bf16, InspectionRejection::CostRejected, 4, true);
  compare(expensive, safe, true, Variant::Bf16, InspectionRejection::CostRejected, 3, true);
  CHECK(!compare(disabled, safe, true, Variant::A8, InspectionRejection::None, 3, true));
  compare(disabled, safe, false, Variant::Bf16, InspectionRejection::GuardDisabled, 1, false);
  CHECK(compare(disabled, safe, true, Variant::A8, InspectionRejection::None, 3, true));
  CHECK(observed->scans == 5 && observed->evaluations == 2);
  compare(guarded, safe, false, Variant::A8, InspectionRejection::None, 4, true);
  const auto misses = selective.counters().misses;
  const auto invalidations = selective.counters().invalidations;
  compare(disabled, safe, false, Variant::Bf16, InspectionRejection::GuardDisabled, 1, false);
  CHECK(selective.counters().misses == misses && selective.counters().invalidations > invalidations);
  CHECK(!compare(guarded, safe, false, Variant::A8, InspectionRejection::None, 4, true));
}

void cached_eligibility(nm::Backend backend) {
  const nm::Shape shape{1, 64, 2, 32};
  auto policy = fixture(shape, backend);
  policy.max_abs_limit = 1.03;
  const auto weights = nm::quantize_weights(nm::synthetic_weights(shape, 42), shape);
  const std::vector<float> low(shape.inputs(), 1.02f), high(shape.inputs(), 1.04f);
  auto bound = nm::InspectorFactory::bind(nm::InspectorMode::HierarchicalCached, nm::OperatorKind::Linear, backend);
  nm::Executor executor(4, bound, true), other(4, bound);
  const auto first = executor.adaptive(low, weights, shape, policy, backend);
  CHECK(first.variant == nm::Variant::A8 && first.inspection.child_cache_miss);
  CHECK(first.inspection.child_cache_bytes == sizeof(nm::EligibilityCache));
  CHECK(first.inspection.child_invocations == 4);
  const auto changed = executor.adaptive(high, weights, shape, policy, backend);
  CHECK(changed.descriptor && changed.descriptor->bucket == first.descriptor->bucket);
  CHECK(changed.cache_hit && changed.inspection.child_cache_hit && !changed.inspection.child_cache_miss);
  CHECK(changed.inspection.child_invocations == 2 && changed.inspection.skipped_child_invocations == 2);
  CHECK(changed.variant == nm::Variant::Bf16 && changed.fallback);
  CHECK(other.adaptive(low, weights, shape, policy, backend).inspection.child_cache_miss);

  policy.guard_enabled = false;
  const auto disabled = executor.adaptive(low, weights, shape, policy, backend);
  CHECK(disabled.inspection.child_cache_hit && !disabled.cache_lookup && !disabled.descriptor);
  CHECK(disabled.inspection.child_invocations == 0 && disabled.inspection.skipped_child_invocations == 4);
  const auto ablation = executor.adaptive(high, weights, shape, policy, backend, false, true);
  CHECK(ablation.inspection.child_cache_hit && ablation.variant == nm::Variant::A8 && ablation.descriptor);

  // Explicitly change policy facts with the same ID to exercise the full cache key.
  policy.scale = 0;
  const auto incompatible = executor.adaptive(low, weights, shape, policy, backend, false, true);
  CHECK(incompatible.inspection.child_cache_miss && incompatible.inspection.child_cache_invalidated);
  CHECK(incompatible.inspection.rejection == nm::InspectionRejection::UnsupportedPolicy);
  CHECK(incompatible.variant == nm::Variant::Bf16 && !incompatible.plan);
  auto bad_input = low;
  bad_input[0] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { executor.adaptive(bad_input, weights, shape, policy, backend); });
  auto bad_weights = weights;
  bad_weights.scales[0] = 0;
  rejects([&] { executor.adaptive(low, bad_weights, shape, policy, backend); });

  policy = fixture(shape, backend);
  ++policy.id;
  const auto next_policy = executor.adaptive(low, weights, shape, policy, backend);
  CHECK(next_policy.inspection.child_cache_miss && next_policy.inspection.child_cache_invalidated);
  CHECK(!next_policy.cache_hit && next_policy.variant == nm::Variant::A8);

  nm::EligibilityCache slot;
  nm::EligibilityInspector approved({nm::generated::config_hash, true});
  nm::EligibilityInspector blocked({nm::generated::config_hash, false});
  const nm::InspectionContext context{low, shape, policy, backend};
  nm::InspectionTrace trace;
  CHECK(slot.resolve(approved, context, trace) && trace.child_cache_miss);
  trace = {};
  CHECK(!slot.resolve(blocked, context, trace) && trace.child_cache_invalidated && !trace.child_cache_hit);
}

void selective_validates_rejected_inputs(nm::InspectorMode mode) {
  const auto backend = nm::Backend::Scalar;
  const nm::Shape shape{2, nm::generated::sample_size, 2, 32};
  const auto weights = nm::quantize_weights(nm::synthetic_weights(shape, 42), shape);
  std::vector<float> input(shape.inputs(), 10.f);
  auto guarded = fixture(shape, backend);
  guarded.sampled = true;
  auto disabled = guarded;
  disabled.id = 124;
  disabled.guard_enabled = false;
  auto unsupported = guarded;
  unsupported.id = 125;
  unsupported.config_hash ^= 1;
  auto bad_weights = weights;
  bad_weights.scales[0] = std::numeric_limits<float>::infinity();
  auto binding = nm::InspectorFactory::bind(mode, nm::OperatorKind::Linear, backend);
  nm::Executor executor(2, binding);
  for (auto policy : {disabled, unsupported, guarded}) {
    rejects([&] { executor.adaptive({1.f}, weights, shape, policy, backend, true); });
    rejects([&] { executor.adaptive(input, weights, {0, shape.input, shape.output, shape.group}, policy, backend, true); });
    rejects([&] { executor.adaptive(input, bad_weights, shape, policy, backend, true); });
    auto nonfinite = input;
    nonfinite[1] = std::numeric_limits<float>::quiet_NaN();  // Not sampled.
    rejects([&] { executor.adaptive(nonfinite, weights, shape, policy, backend, true); });
    nonfinite[1] = std::numeric_limits<float>::max();  // Finite FP32 outside the BF16 domain.
    rejects([&] { executor.adaptive(nonfinite, weights, shape, policy, backend, true); });
    policy.clip = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { executor.adaptive(input, weights, shape, policy, backend, true); });
  }
}

void generated_guard_equivalence() {
  nm::Shape shape{1, 64, 2, 32};
  auto scalar = fixture(shape, nm::Backend::Scalar), compiled = fixture(shape, nm::Backend::Mlir);
  scalar.max_abs_limit = compiled.max_abs_limit = 3;
  scalar.clipping_limit = compiled.clipping_limit = .02;
  for (bool enabled : {false, true}) for (double maximum : {0., 2.999, 3., 3.001, 50.})
    for (double clipping : {0., .019, .02, .021, 1.}) {
      scalar.guard_enabled = compiled.guard_enabled = enabled;
      nm::Descriptor d; d.observed = 100; d.max_abs = maximum; d.clipping_fraction = clipping;
      CHECK(nm::risk_accepts(d, scalar) == nm::risk_accepts(d, compiled));
    }
}
void bounded_cache() {
  nm::PlanCache c(1); nm::Counters counters;
  nm::Plan a; a.key.policy_id = 1; a.validity_key = nm::validity_key(a);
  c.put(a, counters);
  auto b = a; b.key.feature_bucket = 1; b.validity_key = nm::validity_key(b);
  c.put(b, counters);
  CHECK(c.size() == 1 && counters.invalidations == 1);
  nm::Plan found;
  CHECK(!c.find(a.key, found, counters) && c.find(b.key, found, counters));
  c.invalidate(99, 2, counters);
  CHECK(c.size() == 0);
  rejects([] { nm::PlanCache invalid(0); });
}
void cost_guard_boundaries() {
  auto policy = fixture({1, 64, 8, 32}, nm::Backend::Scalar);
  policy.bf16_us = 100;
  policy.a8_us = 70;
  policy.bf16_p95_us = 120;
  policy.a8_p95_us = 85;
  policy.decision_us = 2;
  nm::Descriptor descriptor;

  CHECK(nm::cost_accepts(descriptor, policy, 8));

  // Equal to the 5% mean-improvement boundary is insufficient: the rule is strict.
  policy.a8_us = 85;
  CHECK(!nm::cost_accepts(descriptor, policy, 8));

  // A mean improvement alone must not override a failed tail-latency condition.
  policy.a8_us = 70;
  policy.a8_p95_us = 110;
  CHECK(!nm::cost_accepts(descriptor, policy, 8));
  CHECK(!nm::cost_accepts(descriptor, policy, -1));
  CHECK(!nm::cost_accepts(descriptor, policy, std::numeric_limits<double>::quiet_NaN()));
}
void fifo_hit_preserves_eviction_order() {
  nm::PlanCache cache(2);
  nm::Counters counters;
  nm::Plan first;
  first.key.feature_bucket = 1;
  first.validity_key = nm::validity_key(first);

  auto second = first;
  second.key.feature_bucket = 2;
  second.validity_key = nm::validity_key(second);
  auto third = first;
  third.key.feature_bucket = 3;
  third.validity_key = nm::validity_key(third);

  cache.put(first, counters);
  cache.put(second, counters);
  nm::Plan found;
  CHECK(cache.find(first.key, found, counters));
  cache.put(third, counters);

  // Unlike LRU, hitting the first insertion does not protect it from FIFO eviction.
  CHECK(!cache.find(first.key, found, counters));
  CHECK(cache.find(second.key, found, counters));
  CHECK(cache.find(third.key, found, counters));
  CHECK(cache.size() == 2 && counters.invalidations == 1);
}
void guard_candidate_grid() {
  std::vector<nm::CalibrationRow> rows;
  for (unsigned i = 0; i < 130; ++i) {
    nm::Descriptor descriptor;
    descriptor.observed = 100;
    descriptor.max_abs = 1 + i * .01;
    descriptor.clipping_fraction = i * .001;
    rows.push_back({descriptor, .001, .001});
  }

  // More than 64 distinct candidates exercises bounded-grid fitting, including both endpoints.
  nm::Policy policy;
  nm::fit_guard(policy, rows);
  CHECK(policy.guard_enabled);
  CHECK(policy.max_abs_limit == rows.back().descriptor.max_abs);
  CHECK(policy.clipping_limit == rows.back().descriptor.clipping_fraction);
  for (const auto& row : rows) {
    CHECK(nm::risk_accepts(row.descriptor, policy));
  }

  // Every useful threshold pair also accepts this indistinguishable unsafe example.
  rows.push_back({rows.front().descriptor, .8, .001});
  nm::fit_guard(policy, rows);
  CHECK(!policy.guard_enabled && policy.max_abs_limit == 0 && policy.clipping_limit == 0);
}
void policy_roundtrip() {
  auto p = fixture({1, 64, 8, 32}, nm::Backend::Scalar);
  auto path = std::filesystem::temp_directory_path() / ("nm-policy-" + std::to_string(nm::Clock::now().time_since_epoch().count()) + ".nm");
  nm::save_policy(p, path.string());
  auto loaded = nm::load_policy(path.string());
  CHECK(loaded.shape == p.shape && loaded.scale == p.scale && loaded.id != 0);
  { std::ofstream out(path, std::ios::app); out << "trailing garbage"; }
  rejects([&] { nm::load_policy(path.string()); });
  std::filesystem::remove(path);
  p.config_hash ^= 1; rejects([&] { nm::validate_policy(p, false); });
  p = fixture({1, 64, 8, 32}, nm::Backend::Scalar); p.scale = 0;
  rejects([&] { nm::validate_policy(p, false); });
}
}
int main() {
  std::vector<std::pair<const char*, std::function<void()>>> tests = {
    {"all signed W4 packing pairs", packing}, {"group scales, odd rows and tails", weight_scales_and_tails},
    {"BF16 ties, NaN, infinity and signed zero", bf16_conversion}, {"A8 rounding and saturation", a8_conversion},
    {"INT32 group accumulation and scale placement", integer_accumulation}, {"invalid dimensions and extreme inputs", dimensions_and_extremes},
    {"scalar kernels vs independent numerical references", [] { kernels(nm::Backend::Scalar); }},
    {"full and sampled inspector descriptors", inspector}, {"calibration-only guard fit and unreliable discrimination", guard_calibration},
    {"deterministic disjoint splits", deterministic_splits}, {"implementation correctness differs from quantization quality", quality_is_separate},
    {"scalar dispatch, reuse, invalidation and safe fallback", [] { cache_and_executor(nm::Backend::Scalar); }},
    {"cache hit still rechecks current guard", [] { same_bucket_rechecks_guard(); }}, {"bounded cache eviction", bounded_cache},
    {"versioned policy roundtrip and rejection", policy_roundtrip},
    {"strict mean and p95 cost boundaries", cost_guard_boundaries},
    {"FIFO hits preserve eviction order", fifo_hit_preserves_eviction_order},
    {"bounded calibration grid and indistinguishable unsafe input", guard_candidate_grid},
    {"inspector factory and polymorphic child coordination", inspector_factory_and_coordination},
    {"hierarchical scalar decision parity at fixed timings", [] { hierarchical_decision_parity(nm::Backend::Scalar); }},
    {"hierarchical scalar plan validation and fallback", [] { cache_and_executor(nm::Backend::Scalar, nm::InspectorMode::HierarchicalEager); }},
    {"hierarchical same-bucket guard and ablation isolation", [] { same_bucket_rechecks_guard(nm::InspectorMode::HierarchicalEager); }},
    {"hierarchical per-layer and warmup isolation and invalid inputs", [] { hierarchical_isolation_and_invalid_input(); }},
    {"selective stage counts, decisions, output parity, and cache bypass", [] { selective_dispatch(nm::Backend::Scalar); }},
    {"cached eligibility isolation, invalidation, and fresh risk", [] { cached_eligibility(nm::Backend::Scalar); }},
    {"selective rejections still validate all tensors", [] {
       for (auto mode : {nm::InspectorMode::HierarchicalSelective, nm::InspectorMode::UnifiedOptimized,
                         nm::InspectorMode::HierarchicalCached})
         selective_validates_rejected_inputs(mode);
     }},
    {"selective same-bucket plans still recheck risk", [] { same_bucket_rechecks_guard(nm::InspectorMode::HierarchicalSelective); }},
    {"selective per-layer and warmup isolation", [] { hierarchical_isolation_and_invalid_input(nm::InspectorMode::HierarchicalSelective); }}
  };
  if (nm::mlir_available()) {
    tests.push_back({"MLIR/LLVM kernels vs scalar and independent references", [] { kernels(nm::Backend::Mlir); }});
    tests.push_back({"compiler-generated guard and MLIR executor dispatch", [] { cache_and_executor(nm::Backend::Mlir); }});
    tests.push_back({"generated guard boundary/disabled equivalence", generated_guard_equivalence});
    tests.push_back({"hierarchical generated guard parity at fixed timings", [] { hierarchical_decision_parity(nm::Backend::Mlir); }});
    tests.push_back({"hierarchical MLIR plan validation and dispatch", [] { cache_and_executor(nm::Backend::Mlir, nm::InspectorMode::HierarchicalEager); }});
    tests.push_back({"selective MLIR stage counts and dispatch parity", [] { selective_dispatch(nm::Backend::Mlir); }});
    tests.push_back({"cached MLIR refreshes current risk", [] { cached_eligibility(nm::Backend::Mlir); }});
  }
  std::size_t failed = 0;
  for (const auto& test : tests) {
    try { test.second(); std::cout << "PASS " << test.first << '\n'; }
    catch (const std::exception& e) { ++failed; std::cerr << "FAIL " << test.first << ": " << e.what() << '\n'; }
  }
  std::cout << tests.size() - failed << '/' << tests.size() << " tests passed; MLIR compiled=" << nm::mlir_available() << '\n';
  return failed ? 1 : 0;
}

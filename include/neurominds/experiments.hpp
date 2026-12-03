#pragma once
#include "runtime.hpp"
#include <functional>
#include <iosfwd>
namespace nm {
inline constexpr std::size_t projection_scale_probes = 32;
struct Options {
  Shape shape;
  std::uint64_t seed = 4533;
  std::size_t samples = 64, warmup = 3, repeats = 30;
  Backend backend = Backend::Mlir;
  bool sampled = false;
  std::string output = "results", policy = "results/policy.nm", regime = "normal", variant = "adaptive";
  std::string external_weights, calibration_inputs, evaluation_inputs;
  InspectorMode inspector_mode = InspectorMode::Unified;
  bool profile_inspector = false;
  bool compare_inspectors = false;
};
std::vector<InspectorMode> experiment_inspectors(const Options&);
struct CalibrationRow {
  Descriptor descriptor;
  double a8_error = 0, bf16_error = 0;
};
std::vector<float> synthetic_input(const Shape&, const std::string& regime, std::uint64_t seed);
std::vector<float> synthetic_weights(const Shape&, std::uint64_t seed);
std::uint64_t split_seed(std::uint64_t base, bool held_out, std::size_t index);
void fit_guard(Policy&, const std::vector<CalibrationRow>&);
Policy calibrate(const Options&);
// External inputs use the sample index. Synthetic inputs use the regime and seed.
using ExperimentInput = std::function<std::vector<float>(std::size_t, const std::string&, std::uint64_t)>;
Policy calibrate_layer(const Options&, const PackedWeights&, const ExperimentInput&);
void demonstrate(const Options&);
void benchmark(const Options&);
void run_projection_experiment(Options, std::size_t evaluation_samples);
void projection(const Options&);
void print_environment();
void print_metadata();
std::string environment_json();
std::string json_quote(const std::string&);
std::size_t resident_bytes();
std::size_t peak_resident_bytes();
void write_manifest(const Options&, const Policy*, const std::string& kind, const std::string& path);
void write_inspector_modes(std::ostream&, const Options&);
void write_inspection_csv_header(std::ostream&);
void write_inspection_csv(std::ostream&, const InspectionTrace&, bool descriptor_available, bool cache_lookup);
}

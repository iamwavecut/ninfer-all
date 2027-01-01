#pragma once

#include "core/device_snapshot.h"
#include "core/device_probe.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/frontend/steering.h"
#include "models/qwen3_5/program/runtime_types.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/kv_capacity.h"

#include <memory>

namespace ninfer::artifact { struct Directory; }

namespace ninfer::runtime {

[[nodiscard]] EngineOptions normalize_engine_options(EngineOptions options);

enum class CacheProbe { None, Images, Causal };

// Install routes before resource planning. Return the primary device's measured transfer rates.
DeviceRates install_device_route_profile_for(const EngineOptions& options, const DeviceContext& device,
                                              const artifact::Directory& directory,
                                              CacheProbe probe = CacheProbe::None,
                                              std::span<const models::qwen3_5::BoundWeight> bound = {},
                                              std::span<const models::qwen3_5::TensorShare> shares = {});

// Refuses a route bias (HybridExpertOptions::route_bias) out of 0..1, with device experts or with
// tensor parallelism, whose devices would each route by their own cache.
void check_expert_route_bias(const EngineOptions& options);

// Whether a prompt step of `model` pauses between its layers for the other requests
// (EngineOptions::interleave_prompts): on one device, beside an expert cache that lends the step its
// memory, and with a request to let in, unless the caller said no. Where it cannot, or beside what
// the family cannot pause (`unsupported`, a drafter or a KV format; empty: none), a caller who asked
// for it is refused.
[[nodiscard]] bool interleaves_prompts(const EngineOptions& options, const DeviceContext& device,
                                       std::string_view model, std::string_view unsupported = {});

// Builds an executor whose prompt steps pause where the options let them, and without the pauses
// where nobody asked for them and their memory does not fit: they never narrow a prompt step
// (ExecutorOptions::pauses_may_narrow) or refuse a start.
template <class Exhausted, class ExecutorOptions, class Build>
void build_interleaving(const EngineOptions& options, ExecutorOptions& executor, bool interleaves,
                        Build&& build) {
    executor.interleave_prompts = interleaves;
    if constexpr (requires { executor.pauses_may_narrow; }) {
        executor.pauses_may_narrow = options.interleave_prompts.has_value();
    }
    if (interleaves && !options.interleave_prompts) {
        try {
            build();
            return;
        } catch (const Exhausted&) { executor.interleave_prompts = false; }
        build();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "prompts run without pauses for other requests: no device memory for them");
        return;
    }
    build();
}

struct ModelInstance {
    using ModelContract = models::qwen3_5::RuntimeTypes;

    std::unique_ptr<models::qwen3_5::Model> model;
    const models::qwen3_5::execution::Parameters parameters;
    // EngineOptions::lora_adapters and ::control_vectors, read against the model; null without
    // either.
    const std::shared_ptr<const models::qwen3_5::Steering> steering;
    models::qwen3_5::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::qwen3_5::Program> program;

    ModelInstance(std::unique_ptr<models::qwen3_5::Model> model, const EngineOptions& options);
    ~ModelInstance();

    // Writes every startup-pinned graft (all but PrefillKV) into the Program's shared prefixes. At
    // startup, and again after a worker recovery has released them with the rest of the cache.
    void inject_pinned_grafts();

    // Model suspend (EngineOptions::suspend). The caller holds the instance idle and owns the
    // snapshots: `state` receives the Program's live device state, `weights` (when given) a host
    // copy of the weights, which a resume then uploads instead of reading the artifact again. A
    // failure part-way through a suspend restores what was released before it throws, so the
    // instance stays resident; a failed resume leaves everything released and the snapshots
    // intact, so it may be retried.
    [[nodiscard]] bool suspendable() const noexcept;
    [[nodiscard]] std::uint64_t releasable_device_bytes() const noexcept;
    [[nodiscard]] std::uint64_t weight_host_copy_bytes() const noexcept;
    ResidencyTransition suspend(DeviceContext& device, DeviceSnapshot& state,
                                DeviceSnapshot* weights);
    ResidencyTransition resume(DeviceContext& device, DeviceSnapshot& state,
                               DeviceSnapshot* weights);
    ModelInstance(const ModelInstance&)            = delete;
    ModelInstance& operator=(const ModelInstance&) = delete;
};

struct ConstructedModel {
    std::unique_ptr<ModelInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    ContextMachineCostModel context_cost;
    // The options this instance was built from, with any value the model had to resolve (today the
    // single host RAM budget's Host split and long-anchor count) replaced by what the plan actually
    // uses. Carrying it keeps the Engine's copy, its ResourceManager and the frontend grid on one
    // resolved value instead of a plan that silently differs from the reported options.
    EngineOptions options;
};

[[nodiscard]] ConstructedModel construct_model(const EngineOptions& options, DeviceContext& device);

} // namespace ninfer::runtime

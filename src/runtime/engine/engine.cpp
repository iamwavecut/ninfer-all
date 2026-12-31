#include "ops/common/device_route_scope.h"
#include "ninfer/engine.h"

#include "ninfer/action.h"
#include "text/bad_words.h"
#include "text/banned_scripts.h"
#include "text/structured_output.h"

#include "artifact/reader.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/load.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/gpu_clock_floor.h"
#include "core/gpu_telemetry.h"
#include "core/host_memory.h"
#include "core/io_priority.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/idle_profile.h"
#include "runtime/engine/causal_score_core.h"
#include "core/decode_graph.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/deepseek_v41_core.h"
#include "runtime/engine/flint_core.h"
#include "runtime/engine/mistral5_core.h"
#include "runtime/engine/muse_glimmer_core.h"
#include "runtime/engine/hy4_flash_core.h"
#include "runtime/engine/inkling2_core.h"
#include "runtime/engine/gemma4_core.h"
#include "runtime/engine/qwen4_exp_core.h"
#include "runtime/engine/slot_spill_guard.h"
#include "core/snapshot_file.h"
#include "core/sealed_kv.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <thread>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer {
namespace {

// Gemma 4, Flint, Mistral 5, Muse Glimmer, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and Flash-Next:
// families with a core of their own, not the Qwen3.5 load and Program.
bool own_family_artifact(const std::filesystem::path& path) {
    return runtime::is_gemma4_artifact(path) || runtime::is_flint_artifact(path) ||
           runtime::is_mistral5_artifact(path) || runtime::is_muse_glimmer_artifact(path) ||
           runtime::is_deepseek_v41_artifact(path) || runtime::is_hy4_flash_artifact(path) ||
           runtime::is_inkling2_artifact(path) || runtime::is_qwen4_exp_artifact(path);
}

// Those families keep context caches of their own (context_image_store.h), which the checkpoint
// catalog's options configure, with a disk tier (--disk-kv-path) and a prefix cache file
// (--prefix-cache-file) of their own; the hybrid prefix cache, the server's default, belongs to the
// Qwen3.5 Program, and so do prompt grafts, saves of evicted sessions and model suspend.
EngineOptions with_family_context_cache(EngineOptions options) {
    if (options.context_cache.stable_prefill &&
        !runtime::is_qwen4_exp_artifact(options.artifact_path)) {
        throw std::invalid_argument("--stable-prefill applies to Qwen3.8-Flash-Next's family");
    }
    if (!own_family_artifact(options.artifact_path)) {
        if (options.context_cache.host_cache_sharing.value_or(false)) {
            throw std::invalid_argument(
                "--host-cache-sharing applies to the families that keep whole state images; "
                "Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM share their KV blocks already");
        }
        options.context_cache.host_cache_sharing = false;
        auto& cache = options.context_cache;
        if (cache.enabled && cache.mode == ContextCacheMode::Legacy) {
            cache.long_anchor_min_spacing_tokens = cache.long_anchor_min_spacing_tokens.value_or(1024U);
        }
        return options;
    }
    const char* option = nullptr;
    if (!options.grafts.empty()) {
        option = "--graft";
    } else if (options.slot_auto_save.enabled) {
        option = "--auto-save-evicted";
    } else if (options.suspend.enabled && !options.suspend.where_supported) {
        option = "--model-suspend";
    }
    if (option != nullptr) {
        throw std::invalid_argument(std::string(option) +
                                    " applies to Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM "
                                    "artifacts");
    }
    options.suspend.enabled    = false;
    options.context_cache.mode = ContextCacheMode::Legacy;
    options.context_cache.progress_anchor_tokens =
        options.context_cache.progress_anchor_tokens.value_or(0U);
    // Image stores budget their actual pages. They have no catalog inventory
    // to resolve once the layout is known.
    if (options.context_cache.enabled && !options.context_cache.max_long_anchors_per_continuation) {
        options.context_cache.max_long_anchors_per_continuation =
            ContextCacheOptions::kDefaultLongAnchors;
    }
    if (!options.context_cache.host_cache_sharing) {
        options.context_cache.host_cache_sharing = true;
    }
    return options;
}

// The host token embedding is a load placement of Qwen3.5, of Flash-Next's family, of Mistral 5
// Nano, of Muse Glimmer and of Hy4-Flash; the other families bind their own tables on the device,
// which `auto` selects for them and for Flash-Next. Nano's 1.5 GiB table goes beside its host or
// disk experts, whose device cache takes the memory, and Muse Glimmer's BF16 table of 2.5 GiB to
// the host. Hy4-Flash's goes there beside such experts and where devices divide the experts: the
// first of them also holds every other matrix, the caches and the workspace.
EngineOptions with_family_embedding(EngineOptions options) {
    if (options.embedding_residency == EmbeddingResidency::Device ||
        !own_family_artifact(options.artifact_path)) {
        return options;
    }
    const bool flash_next = runtime::is_qwen4_exp_artifact(options.artifact_path);
    const bool mistral5   = runtime::is_mistral5_artifact(options.artifact_path);
    const bool muse       = runtime::is_muse_glimmer_artifact(options.artifact_path);
    const bool hy4        = runtime::is_hy4_flash_artifact(options.artifact_path);
    if (options.embedding_residency == EmbeddingResidency::Host) {
        if (flash_next || mistral5 || muse || hy4) { return options; }
        throw std::invalid_argument(
            "--embedding-residency host applies to Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM, "
            "Qwen3.8-Flash-Next's family, Mistral 5 Nano, Muse Glimmer and Hy4-Flash");
    }
    const bool host = ((mistral5 || hy4) && options.expert_residency != ExpertResidency::Device) ||
                      (hy4 && options.tensor_parallel) ||
                      (muse && runtime::muse_glimmer_host_embedding(options.artifact_path));
    options.embedding_residency = host ? EmbeddingResidency::Host : EmbeddingResidency::Device;
    return options;
}

// With the routed experts off the device, the tower's memory holds more of them in the device
// cache, and an item's blocks reach the GPU while the one before computes. The Qwen3.5 Program's
// overlay instead borrows its window from the weights that stay on the device: an MoE's are smaller
// than the window of the default --vision-max-merged. Flash-Next's family with every expert on one
// device chooses at load, by what the weights leave for the context (construct_qwen4_exp).
EngineOptions with_family_vision(EngineOptions options) {
    if (options.vision_residency != VisionResidency::Auto) { return options; }
    if (options.enable_vision && options.expert_residency == ExpertResidency::Device &&
        options.devices.size() <= 1 && runtime::is_qwen4_exp_artifact(options.artifact_path)) {
        return options;
    }
    const bool streams = options.enable_vision &&
                         options.expert_residency != ExpertResidency::Device &&
                         own_family_artifact(options.artifact_path);
    options.vision_residency = streams ? VisionResidency::Overlay : VisionResidency::Resident;
    return options;
}

// The KV host tier extends the Qwen3.5 Program's paged pool.
EngineOptions with_family_kv_host_tier(EngineOptions options) {
    if (options.kv_host_tier.enabled() && own_family_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--kv-host-mib applies to Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM artifacts");
    }
    if (options.kv_recall.enabled() && own_family_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--kv-recall applies to Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM artifacts");
    }
    return options;
}

// Family loaders validate adapter geometry. Only Qwen3.5 accepts control vectors.
EngineOptions with_family_steering(EngineOptions options) {
    if (!options.control_vectors.empty() && own_family_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--control-vector applies to Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM artifacts");
    }
    if (!options.lora_adapters.empty() && own_family_artifact(options.artifact_path) &&
        !runtime::is_mistral5_artifact(options.artifact_path) &&
        !runtime::is_qwen4_exp_artifact(options.artifact_path) &&
        !runtime::is_deepseek_v41_artifact(options.artifact_path) &&
        !runtime::is_inkling2_artifact(options.artifact_path) &&
        !runtime::is_muse_glimmer_artifact(options.artifact_path)) {
        throw std::invalid_argument("--lora applies to Qwen3_5ForCausalLM, "
                                    "Qwen3_5MoeForCausalLM, Qwen4-35B-A3B, Inkling 2 Mini, "
                                    "DeepSeek-V4.1-Flash, Mistral 5 and Muse Glimmer artifacts");
    }
    return options;
}

// Check cross-option constraints before the model plans its expert buffers.
EngineOptions with_expert_options(EngineOptions options) {
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.tail_skip_rank && hybrid.experts_per_token &&
        hybrid.tail_skip_rank >= *hybrid.experts_per_token) {
        throw std::invalid_argument("--expert-tail-skip must be less than --experts-per-token");
    }
    if (hybrid.token_alpha &&
        (!hybrid.experts_per_token || hybrid.route_bias != 0 ||
         (own_family_artifact(options.artifact_path) &&
          !runtime::is_qwen4_exp_artifact(options.artifact_path)))) {
        throw std::invalid_argument("--expert-token-alpha requires --experts-per-token on Qwen "
                                    "MoE without --expert-route-bias");
    }
    if ((!hybrid.mirror.empty() || hybrid.direct == ExpertDirect::On) &&
        options.expert_residency != ExpertResidency::Disk) {
        throw std::invalid_argument(
            "--expert-mirror and --expert-direct on require --expert-residency disk");
    }
    if (hybrid.host_bytes && options.expert_residency != ExpertResidency::Host) {
        throw std::invalid_argument("--expert-host-mib requires --expert-residency host");
    }
    if (hybrid.locked_bytes && options.expert_residency != ExpertResidency::Host) {
        throw std::invalid_argument("--expert-locked-mib requires --expert-residency host");
    }
    return options;
}

// Position-split and invariant attention are Qwen3.5 Program schedules over its paged cache. The
// partial-sum exchange is the Qwen3.5 Program's and Flash-Next's; the other families divide only
// their routed experts and sum them their own way.
EngineOptions with_family_attention(EngineOptions options) {
    // --ada-fp8 admits the stored FP8 A8 permissions on sm_89/Blackwell. Qwen3.5 has them for its
    // projections; Qwen4Exp (Flash-Next, dense Qwen4 and Qwen4-35B-A3B) has them for its FP8 MoE
    // experts and dense projections. The other own-family artifacts keep no FP8 A8 route.
    if (options.ada_fp8 && own_family_artifact(options.artifact_path) &&
        !runtime::is_qwen4_exp_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--ada-fp8 requires a Qwen3.5-family or Qwen4Exp artifact");
    }
    // Flash-Next and dense Qwen4 store FP32 keys and values once in F16; Gemma 4, Flint and
    // Inkling 2 keep F16 caches under either name; DeepSeek-V4.1 refuses it in its core. The
    // Qwen3.5 Program's attention reads BF16.
    if (options.kv_cache == KvCacheStorage::Float16 && !own_family_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--kv-dtype fp16 applies to Qwen4ExpForCausalLM, Qwen4ForCausalLM, Gemma 4, Flint, "
            "Inkling 2, Mistral 5 Nano and Muse Glimmer artifacts");
    }
    // Inkling 2's release trained with an MXFP8 KV cache, so without --kv-dtype the family stores
    // MXFP8; Mistral 5 Nano's E4M3 rows hold the same values. Flint and DeepSeek-V4.1 keep one
    // cache of their own, which a caller's quantized default (ninfer-perplexity's int8) must not
    // refuse.
    const bool inkling2 = runtime::is_inkling2_artifact(options.artifact_path);
    const auto transforms = options.kv_transforms;
    if (transforms.hadamard || transforms.center != KvCenter::Off) {
        if (!inkling2 && !runtime::is_flint_artifact(options.artifact_path) &&
            !runtime::is_muse_glimmer_artifact(options.artifact_path)) {
            throw std::invalid_argument("KV transforms require unrotated 128-wide KV planes "
                                        "(Flint, Inkling 2 or Muse Glimmer)");
        }
        if (transforms.hadamard && (options.kv_cache_automatic ||
            options.kv_cache != KvCacheStorage::Int8Group64 ||
            (transforms.hadamard != 64 && transforms.hadamard != 128))) {
            throw std::invalid_argument("--kv-hadamard 64 or 128 requires --kv-dtype int8");
        }
        if (transforms.center != KvCenter::Off && (options.kv_cache_automatic ||
            (options.kv_cache != KvCacheStorage::Fp8E4M3Row256 &&
             options.kv_cache != KvCacheStorage::Int8Group64) ||
            (!transforms.keys() && !transforms.values()))) {
            throw std::invalid_argument("--kv-center k, v or kv requires --kv-dtype fp8 or int8");
        }
    }
    if (inkling2 && options.kv_cache_automatic) {
        options.kv_cache = KvCacheStorage::Mxfp8;
    }
    // Mistral 5 Nano rounds its keys, values and index keys to E4M3 over a power of two a 128, so its
    // fp8 rows hold them without loss in about half of BF16's bytes: int8, mxfp8 and bf16p, which
    // would hold them in more bytes or with a loss, store those rows, and f16 the BF16 rows, which
    // the report then names. Its other formats are its own (mistral5_core.cpp).
    const bool mistral5 = runtime::is_mistral5_artifact(options.artifact_path);
    if (mistral5) {
        switch (options.kv_cache_automatic ? KvCacheStorage::Fp8E4M3Row256 : options.kv_cache) {
        case KvCacheStorage::Fp8E4M3Row256:
        case KvCacheStorage::Int8Group64:
        case KvCacheStorage::Mxfp8:
        case KvCacheStorage::Bf16Packed: options.kv_cache = KvCacheStorage::Fp8E4M3Row256; break;
        case KvCacheStorage::Float16: options.kv_cache = KvCacheStorage::BFloat16; break;
        default: break;
        }
    }
    if (options.kv_cache_automatic && (runtime::is_flint_artifact(options.artifact_path) ||
                                       runtime::is_muse_glimmer_artifact(options.artifact_path) ||
                                       runtime::is_deepseek_v41_artifact(options.artifact_path) ||
                                       runtime::is_hy4_flash_artifact(options.artifact_path))) {
        options.kv_cache = KvCacheStorage::BFloat16;
    }
    if (options.kv_cache == KvCacheStorage::Mxfp8 && !inkling2 && !mistral5 &&
        !runtime::is_flint_artifact(options.artifact_path) &&
        !runtime::is_muse_glimmer_artifact(options.artifact_path)) {
        throw std::invalid_argument("--kv-dtype mxfp8 applies to Inkling 2, Mistral 5 Nano, Flint "
                                    "and Muse Glimmer artifacts");
    }
    // Only Inkling 2 runs layers more than once a token.
    if (options.loop_kv != LoopKvCache::PerPass && !inkling2) {
        throw std::invalid_argument("--loop-kv applies to Inkling2ForCausalLM artifacts, the one "
                                    "family with a looped core");
    }
    // Inkling 2 runs its release's passes; LoopCD-Hidden may guide its last.
    if (inkling2 && (options.loop_depth.passes != 0 || !options.loop_depth.adapter.empty())) {
        throw std::invalid_argument("--loop-adapter and --loop-passes apply to Qwen3_5ForCausalLM, "
                                    "Qwen4ExpForCausalLM and DeepseekV41ForCausalLM artifacts; "
                                    "Inkling 2 runs its core three times");
    }
    if (!options.loop_depth.defaulted() && !inkling2 &&
        own_family_artifact(options.artifact_path) &&
        !runtime::is_qwen4_exp_artifact(options.artifact_path) &&
        !runtime::is_deepseek_v41_artifact(options.artifact_path)) {
        throw std::invalid_argument("--loop-adapter, --loop-passes, --loop-cd-mode, "
                                    "--loop-cd-omega and --loop-cd-ref apply to "
                                    "Qwen3_5ForCausalLM, Qwen4ExpForCausalLM and "
                                    "DeepseekV41ForCausalLM artifacts with a loop adapter, the "
                                    "LoopCD flags also to Inkling2ForCausalLM");
    }
    if (options.first_token_expert_guard &&
        !runtime::is_deepseek_v41_artifact(options.artifact_path)) {
        throw std::invalid_argument("--bos-expert-guard is for DeepSeek-V4.1-Flash-1214");
    }
    // Only DeepSeek-V4.1's adapters have a halting head.
    if (options.loop_depth.halt_threshold &&
        !runtime::is_deepseek_v41_artifact(options.artifact_path)) {
        throw std::invalid_argument("--loop-halt-threshold applies to DeepseekV41ForCausalLM "
                                    "artifacts with a loop adapter that has a halting head");
    }
    if (options.loop_depth.early_exit &&
        !runtime::is_deepseek_v41_artifact(options.artifact_path)) {
        throw std::invalid_argument("--loop-early-exit applies to DeepseekV41ForCausalLM "
                                    "artifacts with a loop adapter that has a halting head");
    }
    if (options.loop_depth.scope != LoopScope::All &&
        !runtime::is_deepseek_v41_artifact(options.artifact_path)) {
        throw std::invalid_argument("--loop-scope thinking applies to DeepseekV41ForCausalLM "
                                    "artifacts with a loop adapter: the other models' looped "
                                    "layers keep state in every pass that a token of one pass "
                                    "would leave undefined");
    }
    // LoopCD-Logits runs the coda and head a second time a token: Inkling 2 implements it; a
    // Qwen3.5-core loop adapter takes LoopCD-Hidden (docs/looped-qwen.md#loopcd-logits).
    if (options.loop_depth.cd_mode != LoopCdMode::Hidden) {
        if (!inkling2) {
            throw std::invalid_argument("--loop-cd-mode logits and adaptive apply to "
                                        "Inkling2ForCausalLM artifacts; a loop adapter takes "
                                        "LoopCD-Hidden");
        }
        if (!options.loop_depth.cd_omega) {
            throw std::invalid_argument("--loop-cd-mode logits and adaptive take their weight "
                                        "from --loop-cd-omega");
        }
    }
    if ((options.tensor_attention != TensorAttention::Heads || options.invariant_attention) &&
        own_family_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--tensor-attention and --invariant-attention apply to Qwen3_5ForCausalLM and "
            "Qwen3_5MoeForCausalLM artifacts");
    }
    if (options.tensor_parallel_transport != TensorParallelTransport::Auto &&
        own_family_artifact(options.artifact_path) &&
        !runtime::is_qwen4_exp_artifact(options.artifact_path) &&
        !runtime::is_muse_glimmer_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--tensor-parallel-transport applies to Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM, "
            "Qwen4ExpForCausalLM, Qwen4ForCausalLM and Muse Glimmer artifacts");
    }
    if (options.tensor_parallel_prompt_partials != TensorParallelPartials::Fp32 &&
        own_family_artifact(options.artifact_path) &&
        !runtime::is_qwen4_exp_artifact(options.artifact_path) &&
        !runtime::is_muse_glimmer_artifact(options.artifact_path)) {
        throw std::invalid_argument(
            "--tensor-parallel-prompt-partials applies to Qwen3_5ForCausalLM, "
            "Qwen3_5MoeForCausalLM, Qwen4ExpForCausalLM, Qwen4ForCausalLM and Muse Glimmer "
            "artifacts");
    }
    return options;
}

// The device that runs the head and the drafts: the first of --devices, else --device.
int head_device(const EngineOptions& options) {
    return options.devices.empty() ? options.device : options.devices.front();
}

// The head device's compute capability, ten times the major version plus the minor one.
int head_compute_capability(const EngineOptions& options) {
    int major = 0, minor = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                      head_device(options)));
    CUDA_CHECK(
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, head_device(options)));
    return 10 * major + minor;
}

// The lowest compute capability among the devices: each of them verifies its part of every round.
int lowest_compute_capability(const EngineOptions& options) {
    int lowest = head_compute_capability(options);
    int count  = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    for (const int device : options.devices) {
        // DeviceContext names a device that does not exist.
        if (device < 0 || device >= count) { continue; }
        EngineOptions one;
        one.device = device;
        lowest     = std::min(lowest, head_compute_capability(one));
    }
    return lowest;
}

// The head device's memory holds a cache large enough for the experts drafted tokens route to when
// the misses are read from the artifact's files.
bool drafts_disk_experts(const EngineOptions& options,
                         std::size_t memory = SpeculativeOptions::kAutomaticDiskDraftMemory) {
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, head_device(options)));
    return properties.totalGlobalMem >= memory;
}

// Whether Hy4-Flash drafts without --spec.
bool drafts_hy4_flash(const EngineOptions& options) {
    return options.max_concurrency <= kMaximumSpeculativeRows &&
           options.expert_residency != ExpertResidency::Disk;
}

// The speculation of an Engine that starts again without the drafter it chose: what was `asked`,
// and on Hy4-Flash the context lookup it drafts with by default, which takes no memory.
SpeculativeOptions without_drafter(SpeculativeOptions asked, const EngineOptions& options) {
    asked.automatic = false;
    asked.draft_min_p.reset(); // applies only to drafts
    if (asked.lookup_ngram == 0 && runtime::is_hy4_flash_artifact(options.artifact_path) &&
        drafts_hy4_flash(options)) {
        asked.lookup_ngram = SpeculativeOptions::kAutomaticLookupNgram;
    }
    return asked;
}

// Without --spec (SpeculativeOptions::automatic), a Flash-Next artifact with host experts, or a
// Gemma 4 one with host or disk experts, drafts with the drafter it carries: a verification
// window's routes share the layer's missing experts, which the CPU computes while the cached ones
// run (Flash-Next: in calls of up to 64 tokens, past eight only experts with at most eight pairs,
// so its Engine bounds a round of several requests to 64 tokens). Flash-Next's disk experts have no
// CPU share: a layer reads every expert its cache lacks before it runs, so a verification's drafts
// multiply the reads, and four DFlash2 drafts decoded seven prompts 0.89 times as fast as none on
// an RTX 5090 with the file in the page cache. Flash-Next takes its DFlash2 drafter where the
// artifact carries one, which drafted faster than its MTP block, else the block; over pipeline
// stages, where DFlash2 does not run, the block. It also drafts with device experts when it serves
// one request at a time (GSQ-RCO Q2_0 over the same prompts: 1.46 times as fast on an RTX PRO 6000
// and 1.68 on an A40, the slowest prompt 1.13 and 1.16 times). Gemma 4 also takes its assistant
// with device weights when it serves one request on one device. Edge0's latent-MoE form of
// Flash-Next also drafts with device experts when it serves one request at a time: each layer's
// chain of group encoders, latent experts and decoders makes a token's step cost enough that MTP's
// verification pays on prose too (Edge0-120B-q3k on an A40: 1.28 times as fast on prose, 1.84 on
// code, 1.49 after a 5,415-token document, 1.23 on prose over two tensor-parallel ranks), while
// eight requests at once decoded 0.84-0.87 times as fast with drafts as without. With disk experts
// it drafts for one request on a card of 40 GiB or more: on an A40 145B-NVFP4 decoded the seven
// prompts 1.54 times as fast and 120B-q3k 1.38 times, on an RTX 5090 120B-q3k 1.08 times but prose
// 0.80-0.84 times (docs/edge0.md#mtp-with-disk-experts). Qwen4-35B-A3B (hidden 2048) drafts with
// its MTP block with device experts too when it serves up to kMaximumMtpRows requests, through the
// proposal head of the published artifacts: on an RTX 3090 (UD-IQ4_XS, UD-IQ1_S) two drafts a round
// decoded 1.35-1.40 times as fast on code, 1.14-1.19 on greedy prose and 1.09-1.15 on prose at
// the release's sampling. Both MoEs draft up to six tokens a round that ends at the first draft
// at or below 0.9 (docs/qwen4-performance.md#mtp-with-a-confidence-floor-on-one-gpu,
// docs/gemma4.md#speculative-decoding-with-the-assistant). Under the batch gate, 1, 2, 4 and 8
// greedy story requests at once decoded 214.2, 269.6, 359.8 and 472.5 tok/s against 170.8,
// 250.9, 363.5 and 481.6 without drafts (UD-IQ4_XS, RTX 3090). Over two RTX PRO 4000 Blackwell
// the same rounds decoded a chat, code, a file edit and a table at 358, 260, 413 and 356 tok/s
// against 232-233 by tensor parallelism and 238, 242, 336 and 278 against 191-192 by pipeline
// stages, with the same texts. It keeps the block where the artifact also carries RadixArk's
// DFlash2 drafter, which on the same card and artifact (four drafts, the floor 0.7, BF16 or Q8_0
// projections) decoded an AIME problem with thinking 1.21-1.23 times as fast as the block and
// code without thinking 1.06-1.07 times, but code with thinking 0.92-0.96 times, greedy prose
// 0.88-0.89, prose with thinking 0.95-0.98 and sampled prose 0.92-0.94. Inkling 2 drafts with its
// DSpark drafter whenever it serves one request at a time: three passes of its core make a token's
// step cost enough that verification pays with device experts too. Three drafts a round adapting
// from one to three, each round ending after its first draft at or below 0.5, decoded 1.14 times
// as fast on greedy prose, 1.41 on code and 1.26 after a 5,748-token document on an RTX 3090, and
// 0.99-1.05 times as fast on prose and 1.24 on code at the release's temperature; with slower
// decode kernels, a fixed three drafts had decoded sampled prose 0.87-0.95 times as fast, one
// draft 1.06-1.12 times. Its expert parallelism drafts too: the drafter runs on rank 0 and a
// verification of up to eight tokens crosses the devices once per MoE block as a decode step does,
// so on two RTX 3090s without peer access the same rounds decoded 1.33 times as fast on greedy
// prose, 1.70 on code and 1.18 on sampled prose as the split without drafts. A Qwen3.5-core
// artifact (Qwen3.8-27B, Qwen3.6-35B-A3B) and DeepSeek-V4.1 draft whenever they serve one
// request: a decode step reads the whole model for one token, and a verification of a few
// drafts costs little more. Their measurements stand beside their rules below. Where the drafts
// leave the window, the requests' state or the weights too little device memory, construct()
// loads the model again without them.
EngineOptions with_family_speculation(EngineOptions options) {
    SpeculativeOptions& speculative = options.speculative;
    if (speculative.draft_tree > 31) { throw std::invalid_argument("--draft-tree needs 1..31 nodes"); }
    if (speculative.draft_tree) {
        if (speculative.draft_min_p || speculative.draft_min_joint_p) {
            throw std::invalid_argument("--draft-tree conflicts with a draft floor");
        }
        speculative.draft_probes = false;
    }
    if (const auto p = speculative.draft_min_joint_p;
        p && (speculative.draft_min_p || !(*p >= 0.0F && *p <= 1.0F))) {
        throw std::invalid_argument("--draft-min-joint-p requires a value in [0,1] and no --draft-min-p");
    }
    if ((!speculative.draft_probes || speculative.draft_min_joint_p || speculative.draft_gemv_order) &&
        (options.purpose != EnginePurpose::Generation || options.max_concurrency != 1 ||
         speculative.backend != SpeculativeBackend::DFlash2 ||
         speculative.mtp_policy != MtpDraftPolicy::Fixed ||
         !runtime::is_muse_glimmer_artifact(options.artifact_path))) {
        throw std::invalid_argument(
            "--draft-tree, --no-draft-probes, --draft-gemv-order and --draft-min-joint-p "
            "each require Muse Glimmer generation "
            "with --spec dflash2, one slot and no --adaptive-mtp");
    }
    if (!speculative.batch_draft_tokens.empty() &&
        (options.purpose != EnginePurpose::Generation ||
         speculative.backend != SpeculativeBackend::DFlash2 ||
         !runtime::is_muse_glimmer_artifact(options.artifact_path))) {
        throw std::invalid_argument(
            "--batch-draft-tokens requires Muse Glimmer generation with --spec dflash2");
    }
    if (!speculative.automatic || speculative.backend != SpeculativeBackend::None ||
        options.purpose != EnginePurpose::Generation) {
        return options;
    }
    if (runtime::is_flint_artifact(options.artifact_path)) {
        // Flint has no drafter: it drafts by context lookup, which proposes only where the
        // sequence repeats itself. Requests that decode together divide a round of eight rows
        // (SharedRoundPlanner). With device experts on two RTX 3090 a server of eight slots, greedy
        // answers of up to 300 tokens, decoded file edits at 531 tok/s for one client against 147
        // without drafts, 596 against 268 for two, 633 against 370 for three, 652 against 465 for
        // four and as fast for eight; chat and code stayed within 0.8%. With host experts on an RTX
        // PRO 4000 Blackwell edits decoded at 470, 514, 529 and 542 tok/s against 165, 272, 371 and
        // 439, chat and code within 0.9%; with disk experts there at 444, 481, 465 and 506 against
        // 157, 252, 334 and 385, chat 0.8% slower to 5.7% faster.
        if (options.max_concurrency <= kMaximumSpeculativeRows && speculative.lookup_ngram == 0) {
            speculative.lookup_ngram = SpeculativeOptions::kAutomaticLookupNgram;
        }
        return options;
    }
    if (runtime::is_hy4_flash_artifact(options.artifact_path)) {
        // Hy4-Flash drafts with the DFly2 draft model where its artifact carries one, and by a
        // context lookup without it, as Flint does. Beside the draft model the lookup proposes the
        // rows of tables alone: on output that copies its input the draft model copies too, up to
        // seven tokens a round, and copies beside it left a file edit 644 accepted drafts of 766
        // against 663 of 738. With host experts one request's six greedy answers decoded 1.35 to
        // 2.43 times as fast as without drafts on one RTX 4090 and 1.52 to 3.90 times on two. Of
        // several clients on one card two decoded at 61.4 tok/s against 50.2, four at 59.6 against
        // 57.3 and eight at 67.3 against 71.3: a round of eight requests has no row for a draft,
        // and the draft model's 0.5 GiB come from the expert cache. Disk experts draft only when
        // asked: from the page cache the draft model decoded 1.18 to 1.78 times as fast, from the
        // drive 2 to 22% slower.
        // By lookup alone a server of eight slots, greedy answers of up to 300 tokens, with device
        // experts on four RTX 3090 decoded file edits at 98.7 tok/s for one client against 45.1
        // without drafts, 152 against 82 for two and 224 against 221 for eight, chat and code as
        // fast to 4% faster. With host experts on one RTX 3090 edits decoded at 40.7 against 22.9
        // for one client, 51.1 against 37.6 for two and 57.1 against 53.4 for four, chat 4% faster
        // for one and 3% slower for two and four.
        if (!drafts_hy4_flash(options)) { return options; }
        const bool drafter =
            artifact::Reader(options.artifact_path).directory().components.contains("dfly2");
        if (drafter) { speculative.backend = SpeculativeBackend::DFly2; }
        if (speculative.lookup_ngram == 0) {
            speculative.lookup_ngram     = SpeculativeOptions::kAutomaticLookupNgram;
            speculative.lookup_rows_only = drafter;
        }
        return options;
    }
    if (runtime::is_muse_glimmer_artifact(options.artifact_path)) {
        // A single request already reserves seven lookup drafts. On Volta and newer,
        // seven DFlash2 drafts plus the anchor fit the same eight-row verification tile. Requests
        // that decode together share the rows of a round as the Engine plans them
        // (SharedRoundPlanner), and plain steps run where they commit tokens faster
        // (BatchSpeculationGate). With eight slots, one, four and eight clients that send prompt
        // after prompt decoded chat at temperature 1 at 160, 552 and 901 tok/s together on an RTX
        // 5090 against 97, 374 and 701 without drafts, at 99, 348 and 538 against 56, 222 and 437
        // on an RTX 4090 and at 70, 222 and 313 against 45, 169 and 327 on an RTX 3090; code at
        // 283, 871 and 1,327, 165, 523 and 729, and 122, 311 and 367. A GGUF's text model costs
        // more a verified row up to eight rows and little more past them, so on Ampere and newer a
        // lone request's rounds adapt between one and fifteen drafts; older cards take three. The
        // IQ3_XXS build decoded a 4,097-token document's
        // summary at 309, 281 and 268 tok/s with three, four and seven drafts on an RTX 5090, 208,
        // 216 and 216 on an RTX 4090, 135, 126 and 120 on an RTX 3090, 93, 92 and 80 on a Tesla
        // V100, 14.8, 12.8 and 10.8 on a P40; a story at 217, 214 and 190, 148, 148 and 141, 99, 91
        // and 77, 69, 62 and 54, 11.2, 9.7 and 8.0; code at 250, 259 and 241, 174, 190 and 192,
        // 110, 109 and 93, 76, 73 and 63, 12.6, 11.6 and 9.1.
        if (options.max_concurrency > kMaximumSpeculativeRows) { return options; }
        if (speculative.lookup_ngram == 0) {
            speculative.lookup_ngram = SpeculativeOptions::kAutomaticLookupNgram;
        }
        const artifact::Reader reader(options.artifact_path);
        const auto& components = reader.directory().components;
        if (const auto it = components.find("dflash2"); it != components.end()) {
            auto width = SpeculativeOptions::kAutomaticDFlash2Tokens;
            // Over two RTX PRO 4000 Blackwell the NVFP4 text decoded a chat, code, a file edit and
            // a table at 155, 179, 409 and 319 tok/s with up to seven drafts against 149, 168, 396
            // and 239 with four, and the IQ3_XXS one at 147, 163, 344 and 229 with four against
            // 146, 160, 327 and 240 with the adaptive width.
            const int capability = lowest_compute_capability(options);
            if (!models::muse_glimmer::has_gguf_text(reader)) {
                if (capability >= 70) { width = SpeculativeOptions::kAutomaticMuseDFlash2Tokens; }
            } else if (options.devices.size() <= 1 && !options.tensor_parallel) {
                if (capability >= 80) {
                    width = SpeculativeOptions::kAutomaticGgufAdaptiveDFlash2Tokens;
                    speculative.mtp_policy = MtpDraftPolicy::Adaptive;
                } else {
                    width = SpeculativeOptions::kAutomaticGgufDFlash2Tokens;
                }
            }
            // Leave malformed blocks to the model's config validation.
            const auto block         = it->second.config.value("block_size", 0U);
            speculative.backend      = SpeculativeBackend::DFlash2;
            speculative.draft_tokens = block > 1 ? std::min(width, block - 1) : width;
        }
        return options;
    }
    if (runtime::is_inkling2_artifact(options.artifact_path)) {
        // Inkling 2 drafts with the DSpark drafter its artifact carries, on one device or over its
        // expert parallelism, a lone round's width adapting to how far the drafts survive. With
        // experts in RAM the adapted width chose narrow rounds too often: with 45% of them cached
        // an RTX 3090 decoded seven greedy texts at 124.9 tok/s, in one start at 107, against 130.7
        // with three drafts a round. With experts in files both decoded them at 75. A context
        // lookup beside it proposes the rows of tables and copies of what the context already
        // holds. On a server of several slots two or three requests that decode together divide a
        // round of eight rows (SharedRoundPlanner): an RTX 3090 with eight slots and device
        // experts, greedy answers of up to 300 tokens, decoded 143, 182 and 231 tok/s for one
        // client (chat, code, file edits) against 129, 134 and 130 without drafts, 201, 248 and 296
        // against 196, 207 and 205 for two, 230, 274 and 316 against 245, 263 and 254 for three,
        // and up to 4% less for four to eight, which run plain steps; its experts divided over two
        // RTX PRO 4000 Blackwell, one, two, three, four and eight clients got 156, 228, 266, 282
        // and 409 tok/s together against 109, 178, 239, 276 and 416. GSQ-RCO IQ3_S on an RTX 5090,
        // 8,192 greedy tokens of a numbered JSON array: 650 tok/s with a lookup against 459 with
        // device experts and 596 against 417 with host experts, the same texts. UD-IQ4_XS with
        // device experts on an RTX 3090, greedy, without and with copies of 24 tokens that match:
        // file edits 274 and 310 tok/s, JSON lists 202 and 213, quotes of a document 217 and 218, a
        // file explained with quotes 199 and 207, an essay 155 and 163, a proof 165 and 163, a
        // table 187 and 188, arithmetic 194 and 195, Russian prose 122 and 122. Matches of 8 tokens
        // did as well for one request and lost 6% on the JSON lists of three and four, which 24
        // changed by -4 and +10%.
        const bool device = options.expert_residency == ExpertResidency::Device;
        const artifact::Reader reader(options.artifact_path);
        const auto& components = reader.directory().components;
        const bool eagle3      = components.contains("eagle3");
        if (options.max_concurrency > (device ? kMaximumSpeculativeRows : 1) ||
            (!eagle3 && !components.contains("dspark"))) {
            return options;
        }
        speculative.backend      = eagle3 ? SpeculativeBackend::Eagle3 : SpeculativeBackend::DSpark;
        speculative.draft_tokens = eagle3 ? SpeculativeOptions::kAutomaticEagle3Tokens
                                          : SpeculativeOptions::kAutomaticDSparkTokens;
        if (options.expert_residency != ExpertResidency::Host) {
            speculative.mtp_policy = MtpDraftPolicy::Adaptive;
        }
        if (!speculative.draft_min_p) {
            speculative.draft_min_p = eagle3 ? SpeculativeOptions::kAutomaticEagle3MinP
                                             : SpeculativeOptions::kAutomaticDSparkMinP;
        }
        if (speculative.lookup_ngram == 0) {
            speculative.lookup_ngram = SpeculativeOptions::kAutomaticCopyNgram;
        }
        return options;
    }
    if (runtime::is_mistral5_artifact(options.artifact_path)) {
        // Mistral 5 Nano drafts with its MTP block while it serves one request at a time with its
        // experts on the GPU or in host memory, two drafts a round. With host experts a
        // verification's three tokens share the experts the GPU cache lacks, and a floor ends a
        // round at its first draft at or below it, so that rounds whose drafts would fail copy
        // fewer of them. 256 greedy tokens, every answer the same per card: after 4,096 tokens an
        // RTX 5090 decoded 172.4 tok/s with the floor 0.5, 172.8 with 0.8, 170.2 without a floor
        // and 128.5 without drafts, after 64,000 tokens 170.9, 164.5, 171.3 and 121.8; an RTX
        // 3090 85.2, 84.8, 85.1 and 69.5, then 82.1, 76.6, 81.6 and 64.2; a Tesla
        // V100 65.7, 57.1, 65.9 and 57.6, then 59.8, 59.7, 59.4 and 55.3. Turing verifies on slower
        // routes: a Quadro RTX 6000 decoded 39.0, 44.7, 38.4 and 38.3 after 4,096 tokens
        // and 36.2, 36.4, 36.6 and 31.5 after 64,000. A Tesla P40, without tensor cores,
        // decoded 21.1, 21.2, 21.5 and 22.0 after 4,096 tokens, so it decodes host experts without
        // drafts. Disk experts draft where the card's memory holds a larger cache: 256 greedy
        // tokens with the floor 0.5 and without drafts, the file in the page cache, an RTX 5090
        // decoded 125.2 and 110.2 tok/s after 4,096 tokens and 117.0 and 103.4 after 64,000, a
        // Tesla V100 32 GB 55.6 and 49.4, then 54.0 and 48.1, both with about 60% of the experts in
        // the cache; an RTX 3090, 24 GB with 43% in its cache, 42.1 and 44.3, then 42.9 and 44.0.
        // Beside the drafts it verifies a context lookup, which proposes where the reply repeats
        // its context: 512 greedy tokens of code, prose, arithmetic and a file edit, three runs
        // each on an RTX PRO 6000 Blackwell Server, decoded 234.1, 234.8, 277.0 and 251.0 tok/s
        // with it against 234.4, 222.1, 271.6 and 253.3 without it with device experts, and 206.5,
        // 209.1, 240.2 and 217.7 against 206.6, 197.6, 235.4 and 221.2 with host experts, and
        // 209.3, 212.2, 243.6 and 220.0 against 209.4, 199.4, 238.2 and 221.0 with disk experts.
        // Four lookup drafts instead of seven lost 0.8% with device experts. Several slots draft
        // with device and host experts: on an RTX 3090 with host experts, clients that sent file
        // edits, chats and JSON lists decoded 236, 170 and 199 tok/s together against 132, 155 and
        // 148 without drafts for two of them, 239, 220 and 282 against 190, 214 and 240 for four,
        // and on eight slots 228, 258 and 282 against 218, 257 and 264 for six and 236, 302 and 312
        // against 239, 305 and 315 for eight.
        const std::uint32_t drafted_requests =
            options.expert_residency == ExpertResidency::Disk
                ? 1U
                : SpeculativeOptions::kAutomaticNanoDraftConcurrency;
        if (options.max_concurrency <= drafted_requests &&
            artifact::Reader(options.artifact_path).directory().components.contains("mtp")) {
            int major = 0, minor = 0;
            if (options.expert_residency != ExpertResidency::Device) {
                const int head = head_device(options);
                CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, head));
                CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, head));
                if (major < 7) { return options; }
                if (options.expert_residency == ExpertResidency::Disk && !drafts_disk_experts(options)) {
                    return options;
                }
            }
            speculative.backend      = SpeculativeBackend::Mtp;
            speculative.draft_tokens = SpeculativeOptions::kAutomaticNanoDraftTokens;
            if (options.expert_residency != ExpertResidency::Device && !speculative.draft_min_p) {
                speculative.draft_min_p = major == 7 && minor >= 5
                                              ? SpeculativeOptions::kAutomaticNanoTuringDraftMinP
                                              : SpeculativeOptions::kAutomaticNanoDraftMinP;
            }
            if (speculative.lookup_ngram == 0) {
                speculative.lookup_ngram = SpeculativeOptions::kAutomaticLookupNgram;
            }
        }
        return options;
    }
    if (runtime::is_deepseek_v41_artifact(options.artifact_path)) {
        // DeepSeek-V4.1 drafts with its DSpark drafter on a Volta or newer card while it serves one
        // request, or up to two with host experts that the CPU shares, or with disk experts where
        // the card's memory holds a larger cache. The 1214 GSQ-RCO IQ1_M, 512 greedy tokens each of
        // code, prose, arithmetic, JSON, a file edit and answers after 4,086 and 63,986 tokens,
        // every answer the one without drafts (docs/deepseek-execution.md#drafting-by-default):
        // with host experts an RTX 4090 decoded 1.33 times as fast in the geometric mean (1.13 at
        // the least), an RTX 5090 1.42 (1.11) and an RTX PRO 6000 2.07 (1.49); with disk experts
        // from the page cache the RTX PRO 6000 2.03 (1.51) and the RTX 5090 1.09 (0.94, on prose),
        // while the RTX 4090 decoded 9.7, 9.5, 9.3 and 11.2 tok/s against 12.4, 14.1, 14.4 and 9.9.
        // Two clients at once decoded 52.7, 96.5 and 200.4 tok/s together with host experts against
        // 43.0, 78.7 and 134.6, and with disk experts 35.9 (RTX 5090) and 176.5 against 35.3 and
        // 130.9. The Core picks the confidence a draft must reach (dspark_confidence_floor).
        const bool shared_misses =
            options.expert_residency == ExpertResidency::Host
                ? options.hybrid_experts.dma_share.value_or(0.0F) < 1.0F
                : options.expert_residency == ExpertResidency::Device ||
                      drafts_disk_experts(options);
        const std::uint32_t requests = options.expert_residency == ExpertResidency::Device
                                           ? 1U
                                           : SpeculativeOptions::kAutomaticHostDraftConcurrency;
        if (options.max_concurrency <= requests && shared_misses &&
            head_compute_capability(options) >= 70 &&
            artifact::Reader(options.artifact_path).directory().components.contains("dspark")) {
            speculative.backend = SpeculativeBackend::DSpark;
        }
        return options;
    }
    if (!own_family_artifact(options.artifact_path)) {
        // A Qwen3.5-core artifact drafts with up to kMaximumSpeculativeRows slots where every
        // device is a Volta or newer, with the copy proposals --spec mtp and dflash2 give. With
        // several slots it drafts with the MTP block, whose rounds of several requests stay ahead
        // of plain steps up to eight clients (docs/performance-qwen.md, "Drafts with several
        // slots"); the choice below is for one slot. 512 tokens each of code, prose,
        // arithmetic and a file edit, thinking off, on an RTX 3090 at its stock 350 W: the 27B
        // GSQ-RCO IQ3_S decoded 139.0, 134.8, 165.7 and 171.4 tok/s greedy with five DFlash2
        // drafts against 59.8 each without drafts, 128.3, 103.0, 138.8 and 162.2 with three MTP
        // drafts, 136.8, 104.4, 159.1 and 141.0 with four DFlash2 drafts and 122.4, 79.7, 161.7 and
        // 125.6 with seven; at its sampling 137.8, 101.8, 158.9 and 128.9 with five DFlash2
        // drafts against 60.0-60.2. A sampled text changes with the rounds, so sampled sums vary by
        // text: four to seven drafts summed 528.8-548.1, three seeds 515.5-543.3 with five drafts
        // and 541.9-569.2 with six adapting (--adaptive-mtp), whose greedy sum was 585.1 against
        // 609.5; an adapting round's width follows its timing, so its sampled text also changes
        // between runs. On a Tesla V100 a round of seven DFlash2 drafts takes 82 ms against 80 with
        // four and 75 with three MTP drafts, and decoded 23% more than MTP in the geometric mean of
        // six texts. A GGUF's verification costs more a row: the IQ3_S decoded short chats there at
        // 77.0 tok/s with three MTP drafts and 65.3 with five DFlash2 drafts. On Turing the dense
        // model drafts with its MTP block: the TITAN RTX decoded 41.6 tok/s with three MTP
        // drafts, 32.5 with three DFlash2 drafts and 34.8 without drafts, and a Quadro RTX 6000 2%
        // more in the geometric mean of four texts with three MTP drafts than with five DFlash2
        // drafts, which won on code and reasoning (docs/performance-qwen.md). Qwen3.6-35B-A3B
        // drafts with its MTP block: the groupwise artifact decoded 377.2, 363.3, 398.0 and 473.6
        // greedy and 380.7, 378.8, 413.5 and 452.5 sampled with three drafts against 218.6-220.3
        // without drafts and 327.4, 265.4, 443.4 and 439.3, then 342.2, 281.1, 404.5 and 439.7 with
        // seven DFlash drafts; with host experts 265.4, 313.0, 345.5 and 418.1 greedy and 266.9,
        // 327.2, 358.6 and 399.1 sampled against 191.6-192.7; with disk experts, the file in the
        // page cache, 184.2, 294.1, 334.6 and 401.7, then 182.2, 305.2, 346.0 and 386.4 against
        // 190.1-192.0.
        // Several devices draft as the oldest of them does alone: on two RTX PRO 4000 Blackwell the
        // 27B GSQ-RCO IQ3_S decoded a chat, code, a file edit and a table at 147, 159, 189 and 213
        // tok/s with five DFlash2 drafts and 145, 157, 163 and 201 with three MTP drafts over
        // tensor parallelism, 87, 87, 79 and 87 without drafts, and at 104, 112, 128 and 161, then
        // 92, 98, 101 and 131 over pipeline stages, 47, 52, 47 and 51 without
        // (docs/performance-qwen.md#drafts-over-several-gpus).
        const bool single = options.max_concurrency == 1;
        // --max-concurrency auto fits as many requests as the memory holds, which drafts would lower.
        if (!single && options.max_concurrency_auto) { return options; }
        const int capability = options.max_concurrency <= kMaximumSpeculativeRows
                                   ? lowest_compute_capability(options)
                                   : 0;
        if (capability < 70) { return options; }
        const artifact::Reader reader(options.artifact_path);
        const auto& components = reader.directory().components;
        const auto text        = components.find("text");
        if (text == components.end()) { return options; }
        const auto& config = text->second.config;
        // The dense model drafts with its DFlash2 drafter on Volta and on Ampere and newer, which
        // predicts the official vocabulary's ids; with a condensed vocabulary, on Turing, a GGUF on
        // Volta, and the MoE, with the MTP block.
        const bool dense = config.value("num_experts", std::uint64_t{0}) == 0;
        const bool official_vocabulary = config.value("vocab_size", std::uint64_t{0}) ==
                                         models::qwen3_5::kOfficialVocabularyRows;
        const bool volta =
            capability < 75 && !models::qwen3_5::stored_as_gguf(reader, "text/layers/0/mlp/down");
        if (single && dense && official_vocabulary && (volta || capability >= 80) &&
            components.contains("dflash2")) {
            speculative.backend      = SpeculativeBackend::DFlash2;
            speculative.draft_tokens = volta ? SpeculativeOptions::kAutomaticVoltaDenseDFlash2Tokens
                                             : SpeculativeOptions::kAutomaticDenseDFlash2Tokens;
        } else if (components.contains("mtp")) {
            speculative.backend      = SpeculativeBackend::Mtp;
            speculative.draft_tokens = SpeculativeOptions::kAutomaticDraftTokens;
            // A round of several requests drafts one to three tokens a request, whichever commits
            // tokens fastest.
            if (!single) { speculative.mtp_policy = MtpDraftPolicy::Adaptive; }
        } else {
            return options;
        }
        // The copy proposals that ride along with --spec mtp or dflash2.
        speculative.ngram_draft_tokens = SpeculativeOptions::kDefaultNgramDraftTokens;
        return options;
    }
    const bool flash_next = runtime::is_qwen4_exp_artifact(options.artifact_path);
    if (!flash_next && !runtime::is_gemma4_artifact(options.artifact_path)) { return options; }
    const artifact::Reader reader(options.artifact_path);
    const auto& components = reader.directory().components;
    const auto& text  = components.at("text").config;
    const bool latent = flash_next && text.contains("latent_moe");
    const bool moe    = flash_next && !latent && text.contains("num_experts");
    const bool a3b    = moe && text.value("hidden_size", std::int64_t{0}) == 2048;
    const bool gemma_moe   = !flash_next && text.value("enable_moe_block", false);
    const bool gemma_dense = !flash_next && !gemma_moe;
    const bool lone        = options.max_concurrency == 1;
    const bool single      = lone && options.devices.size() <= 1;
    // Qwen4-35B-A3B drafts with up to kMaximumMtpRows requests, on several devices too: the
    // Engine's batch gate runs plain steps for the counts of requests whose plain steps commit
    // faster. Over several devices five running requests and more take plain steps
    // (device_mtp_drafts).
    const bool few = options.max_concurrency <= kMaximumMtpRows;
    // Gemma 4 26B-A4B with device experts drafts with several slots too: requests that decode
    // together divide a round of eight rows (SharedRoundPlanner). On an RTX 3090 a server of eight
    // slots, greedy answers of up to 300 tokens, decoded 333, 413 and 684 tok/s for one client
    // (chat, code, file edits) against 232, 233 and 225 without drafts, 453-680 against 350-363 for
    // two, 540-685 against 426-456 for three, 589-701 against 508-543 for four, 631-705 against
    // 607-671 for six, and up to 3% less for eight, which run plain steps. Divided over two RTX PRO
    // 4000 Blackwell one request decoded a chat, code, a file edit and a table at 314, 393, 713 and
    // 533 tok/s against 189-196, and one, two, four and eight clients got 391, 511, 587 and 731
    // against 191, 309, 469 and 737.
    const bool gemma_slots = gemma_moe && options.max_concurrency <= kMaximumSpeculativeRows;
    const bool stages = options.devices.size() > 1 && !options.tensor_parallel;
    // Qwen3.8-Flash-Next with device experts takes either drafter on one device, its MTP block over
    // pipeline stages, and DFlash2 alone over tensor parallelism: the MTP block's answers there
    // differed from those without drafts. Over two stages on RTX PRO 4000 Blackwell the GSQ-RCO
    // Q2_0 decoded a chat, code, a file edit and a table at 153, 171, 189 and 215 tok/s against
    // 112, 121, 112 and 121, the same texts.
    const bool flash = moe && !a3b && lone && (single || stages || components.contains("dflash2"));
    const bool device_drafts =
        gemma_slots || (single && gemma_dense) || (few && a3b) || (lone && latent) || flash;
    const bool device = options.expert_residency == ExpertResidency::Device;
    const bool disk   = options.expert_residency == ExpertResidency::Disk;
    // With disk experts Qwen4-35B-A3B drafts where the cache holds most of the experts
    // (Engine::Impl::require_disk_draft_cache).
    const bool disk_drafts =
        single &&
        (a3b || (latent && drafts_disk_experts(
                               options, SpeculativeOptions::kAutomaticLatentDiskDraftMemory)));
    if ((device && !device_drafts) || (flash_next && disk && !disk_drafts)) { return options; }
    // Beside Qwen3.8-Flash-Next's drafter a context lookup proposes the rows of tables alone, for
    // one request on one device. The GSQ-RCO Q2_0 with host experts on an RTX 5090 decoded 7,230
    // greedy tokens of a numbered JSON array at 602 tok/s with a lookup against 486, the same text;
    // its copies helped an essay by 3.7% and lost 10.6% on a proof that repeats its terms.
    const auto table_rows = [&] {
        if (single && !latent && speculative.lookup_ngram == 0) {
            speculative.lookup_ngram     = SpeculativeOptions::kAutomaticLookupNgram;
            speculative.lookup_rows_only = true;
        }
    };
    // The block drafter keeps a slot for every request; past kMaximumSpeculativeRows requests MTP
    // drafts instead. Qwen4-35B-A3B keeps its MTP block beside RadixArk's drafter.
    if (flash_next && !a3b && !stages && components.contains("dflash2") &&
        options.max_concurrency <= kMaximumSpeculativeRows) {
        speculative.backend      = SpeculativeBackend::DFlash2;
        speculative.draft_tokens = SpeculativeOptions::kAutomaticDFlash2Tokens;
        // The round verifies through the first draft the selector is unsure of, unless
        // --draft-min-p sets another floor.
        if (!speculative.draft_min_p) {
            speculative.draft_min_p = SpeculativeOptions::kAutomaticDFlash2MinP;
        }
        table_rows();
        return options;
    }
    // Gemma 4 31B drafts with its assistant, or with the DSpark drafter of an artifact that carries
    // block drafters in the assistant's place: up to seven tokens a round that ends at the first
    // draft at or below 0.7, over seven greedy prompts (docs/gemma4.md#drafting-by-default) 2.54,
    // 3.03 and 2.73 times as fast as without drafts on an A40, an RTX 4090 and an RTX 5090, and
    // 1.02, 1.18 and 1.11 times as fast as three drafts every round (1.05 on a Tesla P40). On Volta
    // and Turing three drafts lead by 3% with the assistant and by 8% with DSpark.
    const auto dense_drafts = [&](SpeculativeBackend backend) {
        const bool wide          = head_compute_capability(options) / 10 != 7;
        speculative.backend      = backend;
        speculative.draft_tokens = wide ? SpeculativeOptions::kAutomaticDenseGemmaDraftTokens
                                        : SpeculativeOptions::kAutomaticDraftTokens;
        if (wide && !speculative.draft_min_p) {
            speculative.draft_min_p = SpeculativeOptions::kAutomaticDenseGemmaDraftMinP;
        }
        return options;
    };
    if (gemma_dense) {
        return components.contains("mtp")      ? dense_drafts(SpeculativeBackend::Mtp)
               : components.contains("dspark") ? dense_drafts(SpeculativeBackend::DSpark)
                                               : options;
    }
    if (!components.contains("mtp")) { return options; }
    speculative.backend      = SpeculativeBackend::Mtp;
    // The chain stops at an unlikely draft, which the round would likely reject, unless
    // --draft-min-p sets the floor. A high floor lets it run long where the block is sure (code,
    // copies) and keeps it short in prose.
    const bool long_chain    = a3b || gemma_moe;
    speculative.draft_tokens = long_chain ? SpeculativeOptions::kAutomaticLongDraftTokens
                                          : SpeculativeOptions::kAutomaticDraftTokens;
    if (!speculative.draft_min_p) {
        speculative.draft_min_p = long_chain ? SpeculativeOptions::kAutomaticLongDraftMinP
                                             : SpeculativeOptions::kAutomaticDraftMinP;
    }
    // Qwen4-35B-A3B also verifies a context lookup, up to kAutomaticLookupDraftTokens: a copy of
    // the context then commits several tokens a round, where the MTP block's chain stops at its
    // first unlikely draft. With device experts it does for several requests and over several
    // devices too, and so does Gemma 4 26B-A4B; with host or disk experts for one request on one
    // device. KV streamed from the host over tensor parallelism takes no lookup
    // (validate_tensor_streaming).
    const bool streams = options.tensor_parallel && options.kv_resident_positions.value_or(0) != 0;
    const bool lookup  = !streams && ((single && a3b) || (device && (gemma_slots || (few && a3b))));
    if (lookup && speculative.lookup_ngram == 0) {
        speculative.lookup_ngram = SpeculativeOptions::kAutomaticLookupNgram;
    }
    if (flash_next && !a3b) { table_rows(); }
    return options;
}

// The Engine's options: each family's resolution of the request's, then their normalization.
EngineOptions prepared_engine_options(EngineOptions options) {
    if (ActionEngine::accepts(options.artifact_path)) {
        throw std::invalid_argument("this artifact is an action model (DexterPolicy): it answers "
                                    "observations with cursor rows, not prompts with text, and "
                                    "runs in a server of its own, ninfer-serve FILE");
    }
    if (options.memory_plan) {
        ContextCacheOptions& cache = options.context_cache;
        cache.hybrid.persistent_file.clear();
        cache.disk_kv_path.clear();
        cache.disk_kv_capacity_bytes = 0;
        cache.disk_kv_restore        = false;
        cache.disk_kv_directstorage  = false;
        options.hybrid_experts.record_profile.clear();
        options.slot_auto_save.enabled = false;
    }
    return runtime::normalize_engine_options(with_family_speculation(with_family_context_cache(
        with_family_attention(with_family_steering(with_family_vision(with_family_embedding(
            with_family_kv_host_tier(with_expert_options(std::move(options))))))))));
}

// One line naming the pairs of devices without peer access: their transfers, a tensor-parallel
// exchange included, stage through pinned host memory instead of reading each other's memory.
void report_peer_access(const EngineOptions& options, const DeviceContext& device) {
    if (device.size() < 2) { return; }
    std::vector<std::pair<int, int>> staged;
    for (std::size_t from = 0; from < device.size(); ++from) {
        for (std::size_t to = from + 1; to < device.size(); ++to) {
            if (device.peer_access(from, to) && device.peer_access(to, from)) { continue; }
            const std::pair<int, int> pair{device.rank(from).device, device.rank(to).device};
            if (std::find(staged.begin(), staged.end(), pair) == staged.end()) {
                staged.push_back(pair);
            }
        }
    }
    if (staged.empty()) {
        runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                    "peer access: every pair of devices reads peer memory");
        return;
    }
    std::string pairs;
    for (const auto& [a, b] : staged) {
        pairs += (pairs.empty() ? "" : ", ") + std::to_string(a) + "-" + std::to_string(b);
    }
    runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                "peer access: none between CUDA devices %s; their transfers stage "
                                "through host memory",
                                pairs.c_str());
}

DeviceContext initialize_device(const EngineOptions& options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    runtime::run_beside_gpus(options.diagnostic_observer,
                             options.devices.empty() ? std::span<const int>(&options.device, 1)
                                                     : std::span<const int>(options.devices));
    if (options.devices.empty()) {
        DeviceContext device(options.device);
        phase.complete();
        return device;
    }
    DeviceContext device{std::span<const int>(options.devices)};
    for (const std::string& note : device.peer_notes()) {
        runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                    "peer access: %s", note.c_str());
    }
    report_peer_access(options, device);
    phase.complete();
    return device;
}

// One diagnostic line per device that EngineOptions::gpu_clock_floor_mhz was asked for.
void report_gpu_clock_floor(const EngineOptions& options, const GpuClockFloor& floor) {
    for (const std::string& line : floor.report()) {
        runtime::publish_diagnostic(
            options.diagnostic_observer,
            floor.complete() ? DiagnosticLevel::Info : DiagnosticLevel::Warning,
            "gpu clock floor: %s", line.c_str());
    }
}

// A generation's hold on the clock floor beside its reference to the Engine, both kept until its
// handle ends; the hold ends first.
struct HeldEngine {
    std::shared_ptr<void> engine;
    std::shared_ptr<void> clock_floor;
};

// `reasoning`: the reply may reason, so post-thinking sampling applies (PreparedPrompt::Impl).
// `gumbel`: EngineOptions::gumbel_sampling.
runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, bool reasoning,
                                                        RequestOptions options, bool gumbel) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    text::validate_structured_output(options.execution.structured_output);
    if (options.execution.readout_tokens.size() > kMaximumReadoutTokens) {
        throw std::invalid_argument("readout_tokens names more than " +
                                    std::to_string(kMaximumReadoutTokens) + " tokens");
    }
    if (!options.execution.readout_tokens.empty() && !options.execution.logprobs) {
        throw std::invalid_argument("readout_tokens requires logprobs");
    }
    if (!options.execution.speculative_drafting && options.execution.requested_output_tokens != 1) {
        throw std::invalid_argument("speculative_drafting off requires one output token");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.sampling.gumbel = gumbel;
    if (reasoning && options.execution.post_thinking_sampling) {
        SamplingOverrides post_thinking = *options.execution.post_thinking_sampling;
        if (!post_thinking.seed) { post_thinking.seed = resolved.execution.sampling.seed; }
        resolved.execution.post_thinking_sampling =
            runtime::resolve_sampling(defaults.post_thinking, post_thinking);
        resolved.execution.post_thinking_sampling->gumbel = gumbel;
    }
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    // A scored prompt runs whole: none of it may come from the context cache.
    resolved.execution.allow_prefix_reuse =
        options.execution.allow_prefix_reuse && !options.execution.prompt_logprobs;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.execution.structured_output       = std::move(options.execution.structured_output);
    resolved.execution.bad_words = text::normalize_bad_words(options.execution.bad_words);
    resolved.execution.banned_scripts =
        text::normalize_banned_scripts(options.execution.banned_scripts);
    resolved.execution.logprobs                = options.execution.logprobs;
    resolved.execution.readout_tokens          = std::move(options.execution.readout_tokens);
    resolved.execution.prompt_logprobs         = options.execution.prompt_logprobs;
    resolved.execution.speculative_drafting    = options.execution.speculative_drafting;
    resolved.stop                            = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.ngram_session                      = std::move(options.ngram_session);
    return resolved;
}

// Requests the families with an Engine core of their own run at once: up to `maximum`. They choose
// no automatic count.
void require_own_core_concurrency(const EngineOptions& options, const char* family,
                                  std::uint32_t maximum) {
    if (options.max_concurrency_auto) {
        throw std::invalid_argument(std::string("--max-concurrency auto is not available for ") +
                                    family + "; give a count of 1 to " + std::to_string(maximum));
    }
    if (options.max_concurrency > maximum) {
        throw std::invalid_argument(std::string(family) + " runs at most " +
                                    std::to_string(maximum) +
                                    " requests at once; max_concurrency is " +
                                    std::to_string(options.max_concurrency));
    }
}

std::string context_capacity_error(std::size_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

} // namespace

class PreparedPrompt::Impl {
public:
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         models::qwen3_5::PreparedPrompt prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          reasoning(summary.starts_in_reasoning || summary.model_opens_reasoning),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    // The reply may reason: the prompt opens the reasoning or leaves it to the model. Only then
    // does post-thinking sampling apply; a raw token prompt does neither.
    bool reasoning = false;
    models::qwen3_5::PreparedPrompt value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return impl_ != nullptr ? impl_->value.token_ids() : std::span<const TokenId>{};
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
        virtual std::optional<std::uint32_t> effective_thinking_budget() const noexcept       = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

        std::optional<std::uint32_t> effective_thinking_budget() const noexcept override {
            return submission_.effective_thinking_budget();
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling,
         models::qwen3_5::PreparedPrompt::ReplyKeeper keep_reply = {})
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling), keep_reply_(std::move(keep_reply)) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        GenerationResult result = state_->wait(sink, cancellation);
        // Before the caller has the whole reply, so before a prompt can repeat it.
        if (keep_reply_) {
            try {
                keep_reply_(result.generated_token_ids);
            } catch (const std::bad_alloc&) {
                // The next prompt takes the tokenizer's tokens for this reply.
            }
        }
        return result;
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

    [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept {
        return state_->effective_thinking_budget();
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
    models::qwen3_5::PreparedPrompt::ReplyKeeper keep_reply_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

std::optional<std::uint32_t> GenerationHandle::effective_thinking_budget() const noexcept {
    return impl_ != nullptr ? impl_->effective_thinking_budget() : std::nullopt;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

namespace {

// What a session snapshot binds to: the model, its weight formats and quantization, the artifact
// size, since the prefill signature describes weight geometry but not weight values, and the
// control vectors every request runs with.
std::string slot_model_binding(const EngineOptions& options, const LoadSummary& load) {
    std::string binding = load.architecture + '\n' + load.model_name + '\n';
    for (const std::string& format : load.weight_formats) { binding += format + ','; }
    binding += '\n' + load.prefill_signature + '\n';
    if (const auto top = options.hybrid_experts.experts_per_token) {
        binding += "experts-per-token=" + std::to_string(*top) + '\n';
        if (options.hybrid_experts.token_alpha) { binding += "token-alpha\n"; }
    }
    std::error_code size_error;
    const std::uintmax_t size = std::filesystem::file_size(options.artifact_path, size_error);
    binding += size_error ? std::string("?") : std::to_string(size);
    if (!load.control_vectors_digest.empty()) {
        binding += "\ncontrol=" + load.control_vectors_digest;
    }
    if (options.kv_recall.enabled()) {
        binding += "\nrecall=" + std::to_string(options.kv_recall.tokens);
    }
    return binding;
}

// Auto-save spills queue at most this many snapshots. Each holds a whole session, several GB for
// a deep one; beyond the bound a spill is dropped and reported rather than growing host memory.
constexpr std::size_t kMaximumPendingSlotWrites = 2;

} // namespace

class Engine::Impl {
public:
    using GenerationCore = runtime::EngineCore<runtime::ModelInstance>;
    using HybridGenerationCore =
        runtime::EngineCore<runtime::ModelInstance,
                            runtime::HybridResourceManager<runtime::ModelInstance::ModelContract>>;
    using ScoringCore = runtime::CausalScoreCore<runtime::ModelInstance>;
    // Qwen3.8-Flash-Next: its own model family and core, which serves generation and scoring.
    using Qwen4ExpCore = runtime::Qwen4ExpCore;
    // Gemma 4: its own model family and core, which serves generation and scoring.
    using Gemma4Core = runtime::Gemma4Core;
    // Flint: likewise.
    using FlintCore = runtime::FlintCore;
    using Mistral5Core = runtime::Mistral5Core;
    using MuseGlimmerCore = runtime::MuseGlimmerCore;
    using DeepSeekV41Core = runtime::DeepSeekV41Core;
    using Hy4FlashCore    = runtime::Hy4FlashCore;
    using Inkling2Core    = runtime::Inkling2Core;
    using Core = std::variant<std::monostate, std::unique_ptr<GenerationCore>,
                              std::unique_ptr<HybridGenerationCore>, std::unique_ptr<ScoringCore>,
                              std::unique_ptr<Qwen4ExpCore>, std::unique_ptr<Gemma4Core>,
                              std::unique_ptr<FlintCore>, std::unique_ptr<Mistral5Core>, std::unique_ptr<DeepSeekV41Core>,
                              std::unique_ptr<Hy4FlashCore>, std::unique_ptr<Inkling2Core>,
                              std::unique_ptr<MuseGlimmerCore>>;

    explicit Impl(EngineOptions engine_options)
        : options(prepared_engine_options(engine_options)),
          device(initialize_device(options)),
          clock_floor(device.device_ids(), options.gpu_clock_floor_mhz) {
        if (options.speculative.backend == SpeculativeBackend::DMtp &&
            !runtime::is_qwen4_exp_artifact(options.artifact_path)) {
            throw std::invalid_argument("--spec dmtp requires Qwen4-35B-A3B");
        }
        if (options.kv_page_budget_mib && !own_family_artifact(options.artifact_path)) {
            throw std::invalid_argument(
                "--kv-page-budget pools the KV of the families with a core of their own; "
                "Qwen3.5-family models size their paged KV with --kv-capacity");
        }
        if (options.kv_page_budget_mib && kv_storage_sealed(options.kv_cache) &&
            !runtime::is_inkling2_artifact(options.artifact_path)) {
            throw std::invalid_argument(
                "--kv-page-budget: a sealed KV cache keeps pages of its own (--kv-dtype)");
        }
        if (options.qsa_indexer_dtype != QsaIndexerDtype::Fp32 &&
            !runtime::is_qwen4_exp_artifact(options.artifact_path)) {
            throw std::invalid_argument("--qsa-indexer-dtype requires Qwen4/Flash-Next");
        }
        if (options.vision_adaptive_video &&
            (!options.enable_vision || !runtime::is_qwen4_exp_artifact(options.artifact_path))) {
            throw std::invalid_argument(
                "--vision-adaptive-video requires --vision on Qwen4/Flash-Next");
        }
        report_gpu_clock_floor(options, clock_floor);
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        idle.enable(device.device_ids(), options.device_profile == "auto" && !options.suspend.enabled,
                    options.cuda_graph_mode != CudaGraphMode::Off);
        runtime::IdleBinding binding(idle.observer());
        ops::DeviceRouteScope routes;
        construct(std::move(engine_options));
        profiles = ops::DeviceRouteScope::capture();
        idle.start();
        if (options.device_profile == "auto" || options.device_profile == "startup") {
            monitor = watch_gpu_conditions(device.device_ids());
        }
    }

    // Whether the experts' division over the devices is the Engine's own (no --tensor-split) and
    // can leave the first device more room (EngineOptions::first_device_reserve_bytes).
    [[nodiscard]] static bool divides_experts(const EngineOptions& options) {
        return options.tensor_parallel && options.tensor_split.empty() &&
               options.expert_residency == ExpertResidency::Device &&
               (runtime::is_gemma4_artifact(options.artifact_path) ||
                runtime::is_flint_artifact(options.artifact_path) ||
                runtime::is_hy4_flash_artifact(options.artifact_path) ||
                runtime::is_inkling2_artifact(options.artifact_path) ||
                runtime::is_mistral5_artifact(options.artifact_path));
    }

    // The family's prompt chunk where the device's memory does not narrow it.
    template <typename Instance>
    [[nodiscard]] static std::uint32_t whole_chunk(const EngineOptions& options) {
        if constexpr (std::is_same_v<Instance, runtime::Mistral5Instance>) {
            return std::min({8192U, options.prefill_chunk != 0 ? options.prefill_chunk : 8192U,
                             std::max(256U, options.max_context)});
        }
        return 2048;
    }

    // A start with narrower prompt chunks than another division of the experts may give.
    struct NarrowedChunk : DeviceMemoryExhausted {
        using DeviceMemoryExhausted::DeviceMemoryExhausted;
    };

    // Before its core is built, refuses an instance whose prompt chunks the first device's memory
    // narrowed where its experts could make the room for whole ones: what the other devices can
    // take of them, by the memory their own took, against the workspace grown with the chunk and
    // 1 GiB.
    template <typename Instance>
    void require_whole_chunks(const Instance& instance) const {
        const std::uint32_t chunk = instance.executor->options().prefill_chunk,
                            whole = whole_chunk<Instance>(options);
        if (free_at_start.empty() || chunk >= whole) { return; }
        const auto& layers = [&]() -> const auto& {
            if constexpr (std::is_same_v<Instance, runtime::Mistral5Instance>) {
                return instance.model->owners;
            } else {
                return instance.model->expert_owners();
            }
        }();
        if (layers.empty()) { return; }
        const auto& held                      = layers.front(); // each device's experts of a layer
        constexpr double kept                 = double(1ULL << 30);
        const std::vector<std::uint64_t> free = rank_free_bytes(device);
        double room = 0.0, expert = std::numeric_limits<double>::max();
        for (std::size_t rank = 1; rank < free.size(); ++rank) {
            room += std::max(0.0, double(free[rank]) - kept);
            expert = std::min(expert, (double(free_at_start[rank]) - double(free[rank])) /
                                          double(std::max<std::size_t>(held[rank].size(), 1)));
        }
        const double movable = std::min(room, expert * (double(held[0].size()) - 1.0));
        const std::uint64_t workspace = [&] {
            if constexpr (requires { instance.executor->rank_memory(0); }) {
                return instance.executor->rank_memory(0).workspace_bytes;
            } else {
                return instance.executor->memory().workspace_bytes;
            }
        }();
        const double missing = double(workspace) * (double(whole) / double(chunk) - 1.0);
        if (movable > missing + kept) {
            throw NarrowedChunk("its memory narrowed the prompt chunks to " +
                                std::to_string(chunk) + " tokens");
        }
    }

    // A start whose chosen drafter leaves the expert cache too few of the experts.
    struct DraftsOutgrowCache : DeviceMemoryExhausted {
        using DeviceMemoryExhausted::DeviceMemoryExhausted;
    };

    // Before its core is built, refuses an instance with host or disk experts whose drafter the
    // Engine chose where the cache beside it, sized by the Engine too, holds less than one in
    // kAutomaticDraftCacheShare of the experts: without the drafter its memory holds more of them
    // (docs/inkling-results.md#drafts-with-a-small-expert-cache). The banks lent to the cache
    // between prompts are not counted.
    void require_draft_cache(const ExpertDeliveryMemory& experts) const {
        if (!options.speculative.automatic ||
            options.speculative.backend == SpeculativeBackend::None ||
            options.expert_residency == ExpertResidency::Device || options.expert_cache_bytes) {
            return;
        }
        if (std::uint64_t{experts.cache_slots} * SpeculativeOptions::kAutomaticDraftCacheShare >=
            experts.experts) {
            return;
        }
        throw DraftsOutgrowCache("the expert cache beside the drafter holds " +
                                 std::to_string(experts.cache_slots) + " of " +
                                 std::to_string(experts.experts) + " experts");
    }

    // Once the core's cache has its size, refuses Qwen4-35B-A3B with disk experts and the drafts
    // the Engine chose where the cache holds less than kAutomaticDiskDraftCachePercent of them:
    // a verification routes to more experts than a step, and each one the cache lacks is read. On
    // an RTX 3090 six drafts of the UD-IQ4_XS file decoded six texts 1.01 to 1.75 times as fast as
    // plain steps with a cache of 12,000 MiB, 0.78 to 1.39 times with 9,000 and 0.72 to 1.03 with
    // 6,000, the file in the page cache (docs/qwen4-performance.md#drafts-with-disk-experts).
    void require_disk_draft_cache() const {
        const auto& config = flash->model->config();
        if (!options.speculative.automatic ||
            options.speculative.backend == SpeculativeBackend::None || config.latent_moe ||
            options.expert_residency != ExpertResidency::Disk) {
            return;
        }
        const auto& mtp = flash->model->mtp_config();
        const std::uint64_t experts = std::uint64_t{config.num_experts} * config.num_hidden_layers +
                                      (mtp ? mtp->num_experts : 0);
        const std::uint64_t slots = flash->executor->expert_cache_stats().slots;
        if (slots * 100 >= experts * SpeculativeOptions::kAutomaticDiskDraftCachePercent) {
            return;
        }
        throw DraftsOutgrowCache("the expert cache holds " + std::to_string(slots) + " of " +
                                 std::to_string(experts) + " experts");
    }

    // What the first device needs beside its weights for whole prompt chunks: a start without
    // reading the weights (EngineOptions::memory_plan), with as few experts there as the other
    // devices' memory allows, and 1 GiB for the kernels' code and the buffers of a request. Empty
    // when even that start does not fit or narrows its chunks.
    [[nodiscard]] std::optional<std::uint64_t> first_device_need(EngineOptions plan) {
        plan.memory_plan                  = true;
        plan.first_device_reserve_bytes   = std::numeric_limits<std::uint64_t>::max();
        plan.startup_observer             = {};
        plan.diagnostic_observer.callback = [](const Diagnostic&) {};
        plan                              = prepared_engine_options(std::move(plan));
        const auto need = [&](const auto& constructed) -> std::optional<std::uint64_t> {
            const auto& instance = *constructed.instance;
            using Instance       = std::remove_cvref_t<decltype(instance)>;
            if (instance.executor->options().prefill_chunk < whole_chunk<Instance>(plan)) {
                return std::nullopt;
            }
            return instance.free_after_weights -
                   std::min(instance.free_after_weights, instance.free_after_startup) +
                   (std::uint64_t{1} << 30);
        };
        std::optional<std::uint64_t> bytes;
        try {
            bytes = runtime::is_gemma4_artifact(plan.artifact_path)
                        ? need(runtime::construct_gemma4(plan, device))
                    : runtime::is_flint_artifact(plan.artifact_path)
                        ? need(runtime::construct_flint(plan, device))
                    : runtime::is_hy4_flash_artifact(plan.artifact_path)
                        ? need(runtime::construct_hy4_flash(plan, device))
                    : runtime::is_inkling2_artifact(plan.artifact_path)
                        ? need(runtime::construct_inkling2(plan, device))
                        : need(runtime::construct_mistral5(plan, device));
        } catch (const std::exception&) {}
        return settled() ? bytes : std::nullopt;
    }

    // Measures what the first device needs and asks for it. False when no division gives it.
    [[nodiscard]] bool divide_again(EngineOptions& requested, const char* reason) {
        const auto need = first_device_need(requested);
        if (!need) { return false; }
        requested.first_device_reserve_bytes = need;
        runtime::publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "expert parallelism: the first device needs %.1f GiB beside its weights (%s); loading "
            "again with fewer experts on it",
            double(*need) / double(1ULL << 30), reason);
        return true;
    }

    // The family's instance and core. Where the device refuses the weights, the requests' state,
    // KV, workspace or graphs, the Engine frees the attempt and loads again without what it put
    // there by itself:
    // - Routed experts it divided over the devices by itself move from the first device to the
    //   others, by a measurement of what the first needs. So they do where the first device's
    //   memory narrowed the prompt chunks. The fixed reservation of default_expert_split suits a
    //   few short sequences: Hy4-Flash with eight slots of 4,096 tokens needs 4.4 GiB on the first
    //   of four RTX 3090, and did not start while the others had 10 GiB free.
    // - The Vision tower (--vision-residency auto) of a family with a core of its own goes to
    //   pinned host memory.
    // - The drafter (no --spec, with_family_speculation) goes, with its rounds' buffers.
    //   Qwen4-35B-A3B at two requests of 524,288 positions with INT8 KV and Vision in overlay on
    //   an RTX 3090 (24 GB) started with 406 MiB free without its MTP block, whose 0.7 GiB then
    //   left too little. A Qwen3.5-core artifact's DFlash2 drafter gives way to its MTP block
    //   first: on an RTX 3090 the 27B GSQ-RCO IQ3_S keeps 124,928 tokens of BF16 KV beside
    //   DFlash2 (13.4 GiB of weights), 149,120 beside the block (11.6 GiB) and 178,368
    //   without drafts (10.9 GiB), so a 131,072-token window drafts with the block.
    //   It also goes where the expert cache beside it holds too few experts (require_draft_cache).
    void construct(EngineOptions requested) {
        const SpeculativeOptions asked = requested.speculative;
        bool divides                   = divides_experts(options);
        bool worked                    = false; // a division that starts, with narrower chunks
        for (;;) {
            free_at_start    = divides ? rank_free_bytes(device) : std::vector<std::uint64_t>{};
            const bool tower = options.enable_vision &&
                               requested.vision_residency == VisionResidency::Auto &&
                               options.vision_residency != VisionResidency::Overlay &&
                               own_family_artifact(options.artifact_path);
            const bool drafts = options.speculative.automatic &&
                                options.speculative.backend != SpeculativeBackend::None;
            const bool auto_graphs = requested.cuda_graph_mode == CudaGraphMode::Auto;
            if (!tower && !drafts && !divides && !auto_graphs) {
                attempt_family();
                return;
            }
            // The attempt's failed phases end the startup only where the Engine does not load
            // again: they wait here and reach the observer when the failure is not the device's
            // memory.
            const StartupObserver observer = options.startup_observer;
            const auto failed              = std::make_shared<std::vector<StartupEvent>>();
            if (observer.callback) {
                options.startup_observer.callback = [observer, failed](const StartupEvent& event) {
                    if (event.status == StartupStatus::Failed) {
                        failed->push_back(event);
                    } else {
                        observer.callback(event);
                    }
                };
            }
            const auto replay = [&] {
                options.startup_observer = observer;
                for (const StartupEvent& event : *failed) {
                    try {
                        observer.callback(event);
                    } catch (...) {}
                }
            };
            try {
                attempt_family();
                options.startup_observer = observer;
                return;
            } catch (const GraphMemoryExhausted& error) {
                // A fixed graph family can already have warmed some of its profiles. Drop the
                // entire unpublished attempt and its state before constructing the eager program.
                if (!auto_graphs || !release_family()) {
                    replay();
                    throw;
                }
                runtime::publish_diagnostic(
                    requested.diagnostic_observer,
                    DiagnosticLevel::Warning, "CUDA graphs: %s. Loading again in eager mode.",
                    error.what());
                requested.cuda_graph_mode = CudaGraphMode::Off;
                requested.cuda_graph_allowance_bytes = 0;
            } catch (const DeviceMemoryExhausted& error) {
                // The load itself may have streamed the tower (construct_qwen4_exp).
                const bool resident = options.vision_residency != VisionResidency::Overlay;
                const bool gives_way = (tower && resident) || drafts;
                if (!gives_way && !divides && !worked) {
                    replay();
                    throw;
                }
                // CUDA keeps some errors for the rest of the process, so no other attempt can
                // start: the first one's error is the report.
                if (!release_family()) {
                    replay();
                    throw;
                }
                if (std::exchange(divides, false)) {
                    worked = dynamic_cast<const NarrowedChunk*>(&error) != nullptr;
                    if (divide_again(requested, error.what()) || worked) {
                        options = prepared_engine_options(requested);
                        continue;
                    }
                } else if (std::exchange(worked, false) && requested.first_device_reserve_bytes) {
                    // Back to the division that started with narrower chunks.
                    requested.first_device_reserve_bytes.reset();
                    options = prepared_engine_options(requested);
                    continue;
                }
                if (!gives_way) {
                    replay();
                    throw;
                }
                if (const auto* small = dynamic_cast<const DraftsOutgrowCache*>(&error)) {
                    runtime::publish_diagnostic(
                        options.diagnostic_observer, DiagnosticLevel::Info,
                        "speculation: %s, too few for the drafts to pay; loading again without "
                        "drafts (--spec keeps them)",
                        small->what());
                    requested.speculative = without_drafter(asked, options);
                } else if (tower && resident) {
                    runtime::publish_diagnostic(
                        options.diagnostic_observer, DiagnosticLevel::Warning,
                        "Vision: the tower does not fit the device beside the other weights, the "
                        "requests' state, KV and workspace (%s); loading again with it in pinned "
                        "host memory",
                        error.what());
                    requested.vision_residency = VisionResidency::Overlay;
                } else if (options.speculative.backend == SpeculativeBackend::DFlash2 &&
                           !own_family_artifact(options.artifact_path) &&
                           artifact::Reader(options.artifact_path)
                               .directory()
                               .components.contains("mtp")) {
                    runtime::publish_diagnostic(
                        options.diagnostic_observer, DiagnosticLevel::Warning,
                        "speculation: the DFlash2 drafter chosen without --spec does not fit "
                        "the device beside the weights, the requests' state, KV and workspace "
                        "(%s); loading again with the MTP block",
                        error.what());
                    requested.speculative.backend      = SpeculativeBackend::Mtp;
                    requested.speculative.draft_tokens = SpeculativeOptions::kAutomaticDraftTokens;
                    requested.speculative.ngram_draft_tokens =
                        SpeculativeOptions::kDefaultNgramDraftTokens;
                } else {
                    runtime::publish_diagnostic(
                        options.diagnostic_observer, DiagnosticLevel::Warning,
                        "speculation: the drafts chosen without --spec do not fit the device "
                        "beside the weights, the requests' state, KV and workspace (%s); loading "
                        "again without drafts",
                        error.what());
                    requested.speculative = without_drafter(asked, options);
                }
                // The first device needs less now.
                worked = false;
                requested.first_device_reserve_bytes.reset();
                divides = divides_experts(options);
            } catch (...) {
                replay();
                throw;
            }
            options = prepared_engine_options(requested);
        }
    }

    // construct_family(). When it throws on Windows or WSL2, the log gets what the process then held
    // of every GPU's memory.
    void attempt_family() {
        try {
            construct_family();
        } catch (const NarrowedChunk&) { throw; } catch (const DraftsOutgrowCache&) {
            throw;
        } catch (...) {
            if (const std::string memory = video_memory_report(device); !memory.empty()) {
                runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                            "WDDM memory when the start failed: %s",
                                            memory.c_str());
            }
            throw;
        }
        if (const std::string memory = video_memory_report(device); !memory.empty()) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Debug,
                                        "WDDM memory: %s", memory.c_str());
        }
    }

    // Frees a construction attempt's core and instance, and with them their device memory. False
    // when a GPU then refuses to wait for its work.
    [[nodiscard]] bool release_family() {
        core.emplace<std::monostate>();
        active.reset();
        flash.reset();
        gemma.reset();
        flint.reset();
        mistral5.reset();
        muse.reset();
        deepseek.reset();
        hy4.reset();
        inkling.reset();
        return settled();
    }

    // Makes the first device active again (a failed allocation on another leaves that one active)
    // and waits for the devices' work. False when a GPU refuses to wait.
    [[nodiscard]] bool settled() {
        try {
            device.activate_rank(0);
        } catch (const std::exception&) { return false; }
        return device.try_synchronize() == cudaSuccess;
    }

    // The instance and core of the artifact's family under options.
    void construct_family() {
        if (runtime::is_gemma4_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "Gemma 4", kMaximumConcurrency);
            auto constructed    = runtime::construct_gemma4(options, device);
            require_whole_chunks(*constructed.instance);
            gemma               = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = gemma->frontend.sampling_defaults();
            // options() reports whether decode runs in CUDA Graphs (On or Off), here and for the
            // families below as for the Qwen3.5 path: the core resolved CudaGraphMode::Auto
            // (resolve_cuda_graphs) before it built the executor.
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(gemma->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<Gemma4Core>(*gemma, device, options);
            finalize_phase.complete();
            return;
        }
        if (runtime::is_flint_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "Flint", kMaximumConcurrency);
            auto constructed    = runtime::construct_flint(options, device);
            require_whole_chunks(*constructed.instance);
            flint               = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = flint->frontend.sampling_defaults();
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(flint->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<FlintCore>(*flint, device, options);
            finalize_phase.complete();
            return;
        }
        if (runtime::is_mistral5_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "Mistral5", kMaximumConcurrency);
            auto constructed    = runtime::construct_mistral5(options, device);
            require_whole_chunks(*constructed.instance);
            mistral5               = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = mistral5->frontend.sampling_defaults();
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(mistral5->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<Mistral5Core>(*mistral5, device, options);
            finalize_phase.complete();
            return;
        }
        if (runtime::is_muse_glimmer_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "Muse Glimmer", kMaximumConcurrency);
            auto constructed    = runtime::construct_muse_glimmer(options, device);
            muse                = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = muse->frontend.sampling_defaults();
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(muse->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<MuseGlimmerCore>(*muse, device, options);
            finalize_phase.complete();
            return;
        }
        if (runtime::is_inkling2_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "Inkling 2", kMaximumConcurrency);
            auto constructed    = runtime::construct_inkling2(options, device);
            require_whole_chunks(*constructed.instance);
            require_draft_cache(constructed.instance->executor->memory().experts);
            inkling             = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = inkling->frontend.sampling_defaults();
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(inkling->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<Inkling2Core>(*inkling, device, options);
            finalize_phase.complete();
            return;
        }
        if (runtime::is_hy4_flash_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "Hy4-Flash", kMaximumConcurrency);
            auto constructed    = runtime::construct_hy4_flash(options, device);
            require_whole_chunks(*constructed.instance);
            hy4                 = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = hy4->frontend.sampling_defaults();
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(hy4->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<Hy4FlashCore>(*hy4, device, options);
            finalize_phase.complete();
            return;
        }
        if (options.expert_placement != ExpertPlacement::Contiguous) {
            throw std::invalid_argument("--expert-placement applies to the device experts of "
                                        "Gemma 4, Flint, Hy4-Flash, Inkling 2 and Mistral 5");
        }
        if (runtime::is_deepseek_v41_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "DeepSeek-V4.1-Flash", kMaximumConcurrency);
            auto constructed    = runtime::construct_deepseek_v41(options, device);
            deepseek            = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = deepseek->frontend.sampling_defaults();
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(deepseek->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<DeepSeekV41Core>(*deepseek, device, options);
            finalize_phase.complete();
            return;
        }
        if (runtime::is_qwen4_exp_artifact(options.artifact_path)) {
            require_own_core_concurrency(options, "Qwen3.8-Flash-Next", kMaximumConcurrency);
            auto constructed    = runtime::construct_qwen4_exp(options, device);
            flash               = std::move(constructed.instance);
            load                = std::move(constructed.load);
            load.cuda_sync_mode = device.sync_mode();
            load.driver_model   = driver_model_description();
            model_metadata      = std::move(constructed.model_metadata);
            sampling_defaults   = flash->frontend.sampling_defaults();
            options.cuda_graph_mode =
                runtime::resolved_cuda_graph_mode(flash->executor->options().cuda_graphs);
            StartupPhaseScope finalize_phase(options.startup_observer,
                                             StartupPhase::EngineFinalize);
            core = std::make_unique<Qwen4ExpCore>(*flash, device, options);
            require_disk_draft_cache();
            finalize_phase.complete();
            return;
        }
        // Native Qwen3.5 MoE host or disk experts: the CPU computes a share of a call's misses,
        // the GPU's products bit for bit. Routing profiles fill and record their cache.
        if (options.hybrid_experts.mapped_misses || options.hybrid_experts.tail_skip_rank != 0 ||
            options.hybrid_experts.prefill_buffers != 0 || options.hybrid_experts.adaptive_cache) {
            throw std::invalid_argument(
                "mapped misses, tail skip, prefill buffers and the adaptive expert cache require "
                "Qwen3.8-Flash-Next host or disk experts");
        }
        runtime::check_expert_route_bias(options);
        if ((options.hybrid_experts.dma_share || options.hybrid_experts.cpu_threads != 0) &&
            options.expert_residency == ExpertResidency::Device) {
            throw std::invalid_argument("expert DMA shares and CPU threads require host or disk "
                                        "experts (--expert-residency host|disk)");
        }
        if ((!options.hybrid_experts.routing_profile.empty() ||
             !options.hybrid_experts.record_profile.empty()) &&
            options.expert_residency == ExpertResidency::Device) {
            throw std::invalid_argument("expert routing profiles require host or disk experts");
        }
        if (options.speculative.draft_min_p.value_or(0.0F) != 0) {
            throw std::invalid_argument("--draft-min-p requires Qwen3.8-Flash-Next or dense "
                                        "Qwen4 drafts or a DSpine drafter of Gemma 4, Flint, "
                                        "DeepSeek-V4.1 or Inkling 2");
        }
        auto constructed  = runtime::construct_model(options, device);
        // construct_model returns the resolved options for this instance. Anything the model had
        // to derive (the single host RAM budget's Host split and long-anchor count) is only known
        // after planning, so the Engine adopts the resolved copy here — before the core that
        // sizes its admission capacity from it exists — and reports it through options().
        options             = std::move(constructed.options);
        active            = std::move(constructed.instance);
        load              = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        load.driver_model   = driver_model_description();
        model_metadata    = std::move(constructed.model_metadata);
        sampling_defaults = active->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        if (options.purpose == EnginePurpose::CausalScoring) {
            core = std::make_unique<ScoringCore>(*active, device);
        } else {
            auto start_generation = [&]<class Generation>() {
                auto generation = std::make_unique<Generation>(
                    *active, device, options, std::move(constructed.context_cost));
                if (options.slot_auto_save.enabled) {
                    generation->set_eviction_sink(
                        slot_model_binding(options, load),
                        [this](std::string path, runtime::ModelInstance::ModelContract::SessionSnapshot&& snapshot) {
                            enqueue_write(std::move(path), std::move(snapshot));
                        });
                }
                core = std::move(generation);
            };
            if (options.context_cache.mode == ContextCacheMode::Hybrid) {
                start_generation.template operator()<HybridGenerationCore>();
            } else {
                start_generation.template operator()<GenerationCore>();
            }
        }
        finalize_phase.complete();
    }

    ~Impl() noexcept {
        device.bind_to_current_thread_noexcept();
        const bool persists = persists_prefix_cache();
        stop();
        // Joins the generation core's orderly stop, which saves the Host tier before dropping it.
        core.emplace<std::monostate>();
        stop_writer();
        try {
            device.synchronize();
        } catch (...) {}
        if (persists) { report_prefix_cache_save(); }
    }

    void stop() noexcept {
        if (stop_requested.exchange(true)) { return; }
        idle.stop();
        if (persists_prefix_cache()) {
            runtime::publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Info, "saving the prefix cache to %s",
                options.context_cache.hybrid.persistent_file.string().c_str());
        }
        std::visit(
            [](auto& state) {
                using CoreState = std::remove_cvref_t<decltype(state)>;
                if constexpr (!std::is_same_v<CoreState, std::monostate>) { state->stop(); }
            },
            core);
    }

    [[nodiscard]] bool persists_prefix_cache() const noexcept {
        return std::holds_alternative<std::unique_ptr<HybridGenerationCore>>(core) &&
               !options.context_cache.hybrid.persistent_file.empty();
    }

    void report_prefix_cache_save() const noexcept {
        try {
            const std::optional<models::qwen3_5::HybridCachePersistence> result =
                active->program->hybrid_shutdown_save();
            if (!result) {
                runtime::publish_diagnostic(
                    options.diagnostic_observer, DiagnosticLevel::Warning,
                    "prefix cache not saved: the Engine did not stop cleanly");
                return;
            }
            const models::qwen3_5::HybridCachePersistence& saved = *result;
            if (saved.ok) {
                runtime::publish_diagnostic(
                    options.diagnostic_observer, DiagnosticLevel::Info,
                    "prefix cache saved: %llu blocks, %llu snapshots, %.1f MiB in %.1f s",
                    static_cast<unsigned long long>(saved.blocks),
                    static_cast<unsigned long long>(saved.snapshots),
                    static_cast<double>(saved.bytes) / 1048576.0, saved.seconds);
            } else {
                runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                            "prefix cache not saved: %s", saved.message.c_str());
            }
        } catch (const std::exception& error) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: %s", error.what());
        } catch (...) {}
    }

    // File I/O on slot paths is serialized by slot_io_mutex: the writer holds it for each spill,
    // from popping the item to publishing the file, and every explicit save, restore and erase
    // holds it for its whole operation. An explicit operation first claims its path, which
    // advances the path's generation; a spill queued under an older generation is then skipped as
    // superseded, since the client has just declared the file's content. Spills queued after the
    // claim are newer states of the session and are written after the explicit operation.

    // Writes the spills still queued for `path`, so a restore reads the newest saved state instead
    // of the file a pending spill was about to replace. Called with slot_io_mutex held; the writer
    // cannot be part-way through one of them, because it pops items only under that mutex.
    void flush_pending_for_path(const std::string& path) {
        std::deque<PendingWrite> matching;
        {
            std::scoped_lock lock(writer_mutex);
            for (auto it = pending_writes.begin(); it != pending_writes.end();) {
                if (it->path == path) {
                    matching.push_back(std::move(*it));
                    it = pending_writes.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (PendingWrite& item : matching) { write_spill(item); }
    }

    // Calls `f` with the Engine core of a family that has one of its own (session_slots.h) and
    // returns true; false for the Qwen3.5-core and scoring cores.
    template <class F>
    bool with_own_core(F&& f) const {
        return std::visit(
            [&](const auto& state) {
                using CoreState = std::remove_cvref_t<decltype(state)>;
                if constexpr (std::is_same_v<CoreState, std::unique_ptr<Qwen4ExpCore>> ||
                              std::is_same_v<CoreState, std::unique_ptr<Gemma4Core>> ||
                              std::is_same_v<CoreState, std::unique_ptr<FlintCore>> ||
                              std::is_same_v<CoreState, std::unique_ptr<Mistral5Core>> ||
                              std::is_same_v<CoreState, std::unique_ptr<MuseGlimmerCore>> ||
                              std::is_same_v<CoreState, std::unique_ptr<DeepSeekV41Core>> ||
                              std::is_same_v<CoreState, std::unique_ptr<Hy4FlashCore>> ||
                              std::is_same_v<CoreState, std::unique_ptr<Inkling2Core>>) {
                    if (state == nullptr) { throw std::logic_error("Engine core is unavailable"); }
                    f(*state);
                    return true;
                } else {
                    return false;
                }
            },
            core);
    }

    // The Qwen3.5-core session slots are private catalog cells of the Legacy context cache.
    [[nodiscard]] GenerationCore& generation_core() {
        auto* generation = std::get_if<std::unique_ptr<GenerationCore>>(&core);
        if (generation == nullptr || *generation == nullptr) {
            throw std::invalid_argument(
                "session slots require a generation Engine with the legacy context cache");
        }
        return **generation;
    }

    // The model's frontend and prompt capacity, whichever family it is.
    [[nodiscard]] const models::qwen3_5::Frontend& frontend() const {
        return gemma      ? gemma->frontend
               : mistral5 ? mistral5->frontend
               : muse     ? muse->frontend
               : flint    ? flint->frontend
               : deepseek ? deepseek->frontend
               : hy4      ? hy4->frontend
               : inkling  ? inkling->frontend
               : flash    ? flash->frontend
                          : active->frontend;
    }

    [[nodiscard]] std::uint32_t capacity() const {
        return gemma      ? gemma->capacity
               : mistral5 ? mistral5->capacity
               : muse     ? muse->capacity
               : flint    ? flint->capacity
               : deepseek ? deepseek->capacity
               : hy4      ? hy4->capacity
               : inkling  ? inkling->capacity
               : flash    ? flash->capacity
                          : active->capacity;
    }

    // A request arrived: its devices are in use (core/device_wait.h).
    void note_use() const {
        if (options.memory_plan) {
            throw std::logic_error("a memory plan holds no weights and answers no request");
        }
        for (const int id : device.device_ids()) { note_device_use(id); }
    }

    EngineOptions options;
    DeviceContext device;
    // Held by each generation and scoring call (GpuClockFloor::hold).
    GpuClockFloor clock_floor;
    // Own-family scoring and session operations that resume the model can execute
    // on the caller's thread, outside the generation worker's scope.
    ops::DeviceRouteScope::Snapshot profiles;
    std::jthread monitor;
    runtime::IdleProfile idle;
    std::unique_ptr<runtime::ModelInstance> active;
    std::unique_ptr<runtime::Qwen4ExpInstance> flash;
    std::unique_ptr<runtime::Gemma4Instance> gemma;
    std::unique_ptr<runtime::FlintInstance> flint;
    std::unique_ptr<runtime::Mistral5Instance> mistral5;
    std::unique_ptr<runtime::MuseGlimmerInstance> muse;
    std::unique_ptr<runtime::DeepSeekV41Instance> deepseek;
    std::unique_ptr<runtime::Hy4FlashInstance> hy4;
    std::unique_ptr<runtime::Inkling2Instance> inkling;
    // Each device's free memory before a start whose division of the experts may be measured and
    // drawn again (require_whole_chunks); empty for the others.
    std::vector<std::uint64_t> free_at_start;
    LoadSummary load;
    ModelMetadata model_metadata;
    ModelSamplingDefaults sampling_defaults;
    Core core;
    std::atomic<bool> stop_requested{false};
    SlotSpillGuard spill_guard;
    std::mutex slot_io_mutex;

private:
    struct PendingWrite {
        std::string path;
        runtime::ModelInstance::ModelContract::SessionSnapshot snapshot;
        // The path's generation when the spill was queued; a later explicit claim supersedes it.
        std::uint64_t generation = 0;
    };

    void enqueue_write(std::string path, runtime::ModelInstance::ModelContract::SessionSnapshot&& snapshot) {
        std::unique_lock lock(writer_mutex);
        if (pending_writes.size() >= kMaximumPendingSlotWrites) {
            SlotAutoSaveEvent event;
            event.path   = std::move(path);
            event.tokens = snapshot.tokens;
            event.bytes  = snapshot.bytes.size();
            event.error  = "auto-save queue is full; the evicted session was not saved";
            lock.unlock();
            notify(event);
            return;
        }
        if (!writer.joinable()) { writer = std::thread([this] { writer_loop(); }); }
        const std::uint64_t generation = spill_guard.generation(path);
        pending_writes.push_back(PendingWrite{std::move(path), std::move(snapshot), generation});
        lock.unlock();
        writer_cv.notify_one();
    }

    void notify(const SlotAutoSaveEvent& event) const noexcept {
        if (!options.slot_auto_save.listener) { return; }
        try {
            options.slot_auto_save.listener(event);
        } catch (...) {}
    }

    // One spill, with slot_io_mutex held: skipped when an explicit operation has claimed the path
    // since it was queued, or when the file already holds a deeper state of the session.
    void write_spill(PendingWrite& item) {
        SlotAutoSaveEvent event;
        event.path         = item.path;
        event.tokens       = item.snapshot.tokens;
        event.bytes        = item.snapshot.bytes.size();
        const auto started = std::chrono::steady_clock::now();
        try {
            if (spill_guard.generation(item.path) != item.generation) {
                event.superseded = true;
            } else if (const std::optional<std::uint32_t> deeper =
                           spill_guard.blocks(item.path, item.snapshot.tokens)) {
                event.skipped_behind_tokens = deeper;
            } else {
                write_snapshot_file(item.path, item.snapshot.bytes);
                spill_guard.note_spilled(item.path, item.snapshot.tokens);
            }
        } catch (const std::exception& error) {
            event.error = error.what();
        } catch (...) { event.error = "unknown auto-save failure"; }
        event.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        notify(event);
    }

    void writer_loop() {
        for (;;) {
            {
                std::unique_lock lock(writer_mutex);
                writer_cv.wait(lock, [this] { return writer_stop || !pending_writes.empty(); });
                if (pending_writes.empty()) { return; }
            }
            // Take slot_io_mutex before popping, so an explicit operation holding it sees every
            // spill still queued and none half-taken.
            std::scoped_lock io(slot_io_mutex);
            std::optional<PendingWrite> item;
            {
                std::scoped_lock lock(writer_mutex);
                if (pending_writes.empty()) { continue; }
                item.emplace(std::move(pending_writes.front()));
                pending_writes.pop_front();
            }
            write_spill(*item);
        }
    }

    // Pending spills are flushed before the thread exits.
    void stop_writer() noexcept {
        {
            std::scoped_lock lock(writer_mutex);
            writer_stop = true;
        }
        writer_cv.notify_all();
        if (writer.joinable()) {
            try {
                writer.join();
            } catch (...) {}
        }
    }

public:
    void warn_if_wddm_vram_spilled() const {
        for (std::size_t rank = 0; rank < device.size(); ++rank) {
            bool duplicate = false;
            for (std::size_t prev = 0; prev < rank; ++prev) {
                if (device.same_physical_device(prev, rank)) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) { continue; }
            const RankContext& ctx = device.rank(rank);
            const auto local       = local_video_memory_bytes(ctx.props.luid);
            if (!local || local->usage_bytes <= local->budget_bytes) { continue; }
            const double usage_gib  = static_cast<double>(local->usage_bytes) / double(1ULL << 30);
            const double budget_gib = static_cast<double>(local->budget_bytes) / double(1ULL << 30);
            const double over_budget_mib =
                static_cast<double>(local->usage_bytes - local->budget_bytes) / double(1ULL << 20);
            runtime::publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Warning,
                "device %d (%s) exceeds its WDDM dedicated VRAM budget (%.2f GiB used vs %.2f "
                "GiB budget, %.0f MiB over budget). WDDM may evict allocations. Decode and "
                "prefill may slow down sharply; reduce --max-context, use a narrower --kv-dtype, "
                "or move routed experts with --expert-residency host",
                ctx.device, ctx.props.name, usage_gib, budget_gib, over_budget_mib);
        }
    }

private:
    std::mutex writer_mutex;
    std::condition_variable writer_cv;
    std::deque<PendingWrite> pending_writes;
    bool writer_stop = false;
    std::thread writer;
};

Engine::Engine(EngineOptions options) {
    // Opt out of Windows EcoQoS CPU/timer throttling before loading or spawning worker threads.
    (void)disable_power_throttling();
    // Before the artifact is read: Windows throttles the reads of a process that inherited a low
    // I/O priority (a Task Scheduler task, a service, some IDE terminals).
    if (const auto io = raise_low_io_priority()) {
        if (io->after >= kIoPriorityNormal) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                        "raised the I/O priority this process inherited (%d, "
                                        "below normal) to normal: Windows throttles low-priority "
                                        "reads",
                                        io->before);
        } else {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "this process inherited I/O priority %d (below normal) "
                                        "and Windows refused to raise it: model, table and disk "
                                        "tier reads may be several times slower; start the engine "
                                        "from a normal-priority process",
                                        io->before);
        }
    }
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    impl_->warn_if_wddm_vram_spilled();
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

std::shared_ptr<RequestActivity> Engine::begin_ingress() const {
    if (!impl_) { throw std::logic_error("Engine is moved from"); }
    return impl_->idle.begin_ingress();
}

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    auto prepared      = impl_->frontend().prepare(std::move(input), control);
    PromptSummary info = prepared.summary();
    const SamplingMode sampling_mode = info.starts_in_reasoning || info.model_opens_reasoning
                                           ? SamplingMode::Thinking
                                           : SamplingMode::NonThinking;
    if (info.prompt_tokens > impl_->capacity()) {
        throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
    }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(info, preparation, sampling_mode,
                                                                 std::move(prepared)));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity,
                                      bool anchor_prompt_end, bool speculative_drafting,
                                      const std::optional<std::vector<LoraScale>>& lora) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    if (token_ids.size() > impl_->capacity()) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           context_capacity_error(token_ids.size(), impl_->capacity()));
    }
    auto prepared = impl_->frontend().prepare_tokens(std::move(token_ids), allow_prefix_identity,
                                                     anchor_prompt_end, speculative_drafting, lora);
    PromptSummary info = prepared.summary();
    if (info.prompt_tokens > impl_->capacity()) {
        throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
    }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        info, preparation, SamplingMode::Thinking, std::move(prepared)));
}

PreparedPrompt Engine::append_read_tokens(PreparedPrompt prompt,
                                          std::span<const TokenId> tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    const auto previous = prompt.impl_->summary.prompt_tokens;
    if (previous > impl_->capacity() || tokens.size() > impl_->capacity() - previous) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           context_capacity_error(previous + tokens.size(), impl_->capacity()));
    }
    auto prepared = impl_->frontend().append_read_tokens(std::move(prompt.impl_->value), tokens);
    prompt.impl_->summary = prepared.summary();
    prompt.impl_->value   = std::move(prepared);
    return prompt;
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text, bool parse_special) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->frontend().tokenize_text(text, parse_special);
}

std::string Engine::token_bytes(TokenId token) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->frontend().token_bytes(token);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    runtime::IdleBinding binding(impl_->idle.observer());
    ops::DeviceRouteScope routes(impl_->profiles);
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    impl_->note_use();
    const std::shared_ptr<void> clock_floor = impl_->clock_floor.hold();
    std::vector<float> result  = std::visit(
        [&](auto& core) -> std::vector<float> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::Qwen4ExpCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::Gemma4Core>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::FlintCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::Mistral5Core>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::MuseGlimmerCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::DeepSeekV41Core>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::Hy4FlashCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::Inkling2Core>>) {
                return core->score(std::move(prompt.impl_->value), first_target);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.size() != expected) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->frontend().count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    std::vector<GenerationSubmission> one;
    one.push_back(GenerationSubmission{.prompt           = std::move(prompt),
                                       .options          = std::move(options),
                                       .consumer_mode    = consumer_mode,
                                       .observation      = observation,
                                       .pending_deadline = pending_deadline});
    return std::move(submit_group(std::move(one)).front());
}

namespace {

// A request licensed no output tokens completes at submission, without entering the queue.
struct ImmediateSubmission {
    GenerationResult result;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
        if (streaming != (sink != nullptr)) {
            throw std::invalid_argument(
                "GenerationHandle wait sink does not match its submitted consumer mode");
        }
        if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
        return std::move(result);
    }

    [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept {
        return result.thinking.effective_budget;
    }
};

} // namespace

std::vector<GenerationHandle> Engine::submit_group(std::vector<GenerationSubmission> submissions) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    struct Resolved {
        runtime::ResolvedRequestOptions options;
        ResolvedSamplingParameters sampling;
        PromptSummary summary;
        double prepare_seconds = 0.0;
    };
    std::vector<Resolved> resolved;
    resolved.reserve(submissions.size());
    for (GenerationSubmission& submission : submissions) {
        if (submission.prompt.impl_ == nullptr) {
            throw std::invalid_argument("PreparedPrompt is empty");
        }
        GenerationObservationOptions& observation = submission.observation;
        if (observation.live_timings) { observation.phase_timings = true; }
        if (submission.consumer_mode != OutputConsumerMode::Streaming &&
            (observation.live_timings || observation.prompt_progress)) {
            throw std::invalid_argument("live generation observations require a Streaming consumer");
        }
        Resolved entry{.options = resolve_request_options(impl_->sampling_defaults,
                                                          submission.prompt.impl_->sampling_mode,
                                                          submission.prompt.impl_->reasoning,
                                                          std::move(submission.options),
                                                          impl_->options.gumbel_sampling)};
        entry.sampling        = entry.options.execution.sampling;
        entry.summary         = submission.prompt.impl_->summary;
        entry.prepare_seconds = submission.prompt.impl_->prepare.seconds;
        if (entry.summary.prompt_tokens > impl_->options.max_context) {
            throw RequestError(
                RequestErrorKind::ContextLengthExceeded,
                context_capacity_error(entry.summary.prompt_tokens, impl_->options.max_context));
        }
        if (entry.options.execution.prompt_logprobs && !scores_prompts()) {
            throw std::invalid_argument(
                "this Engine does not score prompts (prompt_logprobs needs --prompt-logprobs)");
        }
        resolved.push_back(std::move(entry));
    }

    std::vector<GenerationHandle> handles(submissions.size());
    std::vector<std::size_t> queued;
    for (std::size_t index = 0; index < submissions.size(); ++index) {
        Resolved& entry = resolved[index];
        // A scored prompt runs whatever its output budget: its records are the answer.
        if (entry.options.execution.requested_output_tokens != 0 ||
            entry.options.execution.prompt_logprobs) {
            queued.push_back(index);
            continue;
        }
        ImmediateSubmission immediate{.consumer_mode = submissions[index].consumer_mode};
        immediate.result.prompt                    = entry.summary;
        immediate.result.finish_reason             = FinishReason::OutputLimit;
        immediate.result.thinking.requested_budget = entry.options.execution.thinking.budget;
        // No output is licensed, so the cap never binds: effective equals requested.
        immediate.result.thinking.effective_budget = entry.options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds   = entry.prepare_seconds;
        immediate.result.timings.total_seconds     = entry.prepare_seconds;
        submissions[index].prompt.impl_.reset();
        handles[index] = GenerationHandle(
            std::make_unique<GenerationHandle::Impl>(impl_, std::move(immediate), entry.sampling));
    }
    if (queued.empty()) { return handles; }

    std::visit(
        [&](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                impl_->note_use();
                // Held before the core can start a request, so its prompt runs at the floor.
                std::vector<std::shared_ptr<void>> keep_alive;
                keep_alive.reserve(queued.size());
                for (std::size_t k = 0; k < queued.size(); ++k) {
                    std::shared_ptr<void> held = impl_;
                    if (auto clock_floor = impl_->clock_floor.hold()) {
                        held = std::make_shared<HeldEngine>(
                            HeldEngine{.engine = impl_, .clock_floor = std::move(clock_floor)});
                    }
                    keep_alive.push_back(std::move(held));
                }
                using Core = typename CoreState::element_type;
                std::vector<typename Core::GroupMember> group;
                std::vector<models::qwen3_5::PreparedPrompt::ReplyKeeper> keepers;
                group.reserve(queued.size());
                keepers.reserve(queued.size());
                for (const std::size_t index : queued) {
                    GenerationSubmission& submission = submissions[index];
                    keepers.push_back(submission.prompt.impl_->value.take_reply_keeper());
                    group.push_back(typename Core::GroupMember{
                        .prompt           = std::move(submission.prompt.impl_->value),
                        .prompt_summary   = resolved[index].summary,
                        .prepare_seconds  = resolved[index].prepare_seconds,
                        .options          = std::move(resolved[index].options),
                        .consumer_mode    = submission.consumer_mode,
                        .observation      = submission.observation,
                        .pending_deadline = submission.pending_deadline});
                }
                auto members = core->submit_group(std::move(group));
                for (std::size_t k = 0; k < queued.size(); ++k) {
                    handles[queued[k]] = GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                        std::move(keep_alive[k]), std::move(members[k]),
                        resolved[queued[k]].sampling, std::move(keepers[k])));
                }
            }
        },
        impl_->core);
    return handles;
}

GenerationHandle Engine::submit_branches(std::vector<GenerationBranch> branches,
                                         RequestOptions options, OutputConsumerMode consumer_mode,
                                         GenerationObservationOptions observation,
                                         std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit_branches requires a Generation Engine");
    }
    if (branches.empty() || branches.size() > kMaximumGenerationBranches) {
        throw std::invalid_argument("submit_branches reads 1 to " +
                                    std::to_string(kMaximumGenerationBranches) + " prompts");
    }
    if (!runs_branches()) { throw std::invalid_argument("this Engine runs no branched reads"); }
    if (options.execution.requested_output_tokens != 1 || !options.execution.logprobs ||
        options.execution.structured_output.kind != StructuredOutputKind::None ||
        !options.execution.readout_tokens.empty() || options.execution.prompt_logprobs) {
        throw std::invalid_argument("branched reads take one token with logprobs, no structured "
                                    "output, no readout of their own and no prompt scoring");
    }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }
    std::vector<models::qwen3_5::PreparedPrompt> prompts;
    prompts.reserve(branches.size());
    auto read         = std::make_shared<std::vector<runtime::ReadBranch>>(branches.size());
    SamplingMode mode = SamplingMode::Thinking;
    bool reasoning    = false;
    for (std::size_t index = 0; index < branches.size(); ++index) {
        GenerationBranch& branch = branches[index];
        if (branch.prompt.impl_ == nullptr) {
            throw std::invalid_argument("PreparedPrompt is empty");
        }
        if (branch.readout_tokens.size() > kMaximumReadoutTokens) {
            throw std::invalid_argument("readout_tokens names more than " +
                                        std::to_string(kMaximumReadoutTokens) + " tokens");
        }
        if (branch.prompt.impl_->summary.prompt_tokens > impl_->options.max_context) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               context_capacity_error(branch.prompt.impl_->summary.prompt_tokens,
                                                      impl_->options.max_context));
        }
        if (index == 0) {
            mode      = branch.prompt.impl_->sampling_mode;
            reasoning = branch.prompt.impl_->reasoning;
        }
        (*read)[index].readout_tokens = std::move(branch.readout_tokens);
        prompts.push_back(std::move(branch.prompt.impl_->value));
    }
    models::qwen3_5::BranchedPrompt split = models::qwen3_5::split_branches(std::move(prompts));
    const std::uint32_t limit             = branch_token_limit();
    for (std::size_t index = 0; index < read->size(); ++index) {
        if (split.suffixes[index].size() > limit) {
            throw std::length_error("a branch is longer than branch_token_limit()");
        }
        (*read)[index].tokens = std::move(split.suffixes[index]);
    }
    options.execution.speculative_drafting = false;
    runtime::ResolvedRequestOptions resolved =
        resolve_request_options(impl_->sampling_defaults, mode, reasoning, std::move(options),
                                impl_->options.gumbel_sampling);
    const ResolvedSamplingParameters sampling = resolved.execution.sampling;
    if (sampling.temperature > 0.0F || sampling.presence_penalty != 0.0F ||
        sampling.frequency_penalty != 0.0F) {
        throw std::invalid_argument("branched reads are greedy and take no penalties");
    }
    resolved.execution.branches  = std::move(read);
    const PromptSummary summary  = split.prefix.summary();
    const double prepare_seconds = split.prefix.preparation_stats().seconds;
    std::shared_ptr<void> held   = impl_;
    impl_->note_use();
    if (auto clock_floor = impl_->clock_floor.hold()) {
        held = std::make_shared<HeldEngine>(
            HeldEngine{.engine = impl_, .clock_floor = std::move(clock_floor)});
    }
    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                using Core = typename CoreState::element_type;
                std::vector<typename Core::GroupMember> group;
                group.push_back(typename Core::GroupMember{.prompt = std::move(split.prefix),
                                                           .prompt_summary   = summary,
                                                           .prepare_seconds  = prepare_seconds,
                                                           .options          = std::move(resolved),
                                                           .consumer_mode    = consumer_mode,
                                                           .observation      = observation,
                                                           .pending_deadline = pending_deadline});
                auto members = core->submit_group(std::move(group));
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    std::move(held), std::move(members.front()), sampling));
            }
        },
        impl_->core);
}

bool Engine::scores_prompts() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options.purpose == EnginePurpose::Generation && impl_->options.prompt_logprobs;
}

bool Engine::runs_branches() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) { return false; }
    if (impl_->flash || impl_->gemma || impl_->flint || impl_->mistral5 || impl_->muse ||
        impl_->deepseek || impl_->hy4 || impl_->inkling) {
        return true;
    }
    return impl_->active->program->runs_branched_reads();
}

bool Engine::read_endpoints_need_drafting() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation || impl_->flash || impl_->gemma ||
        impl_->flint || impl_->mistral5 || impl_->muse || impl_->deepseek || impl_->hy4 ||
        impl_->inkling) {
        return false;
    }
    return impl_->options.speculative.backend != SpeculativeBackend::None;
}

std::uint32_t Engine::branch_token_limit() const {
    if (!runs_branches()) { return 0; }
    if (impl_->flash || impl_->gemma || impl_->flint || impl_->mistral5 || impl_->muse ||
        impl_->deepseek || impl_->hy4 || impl_->inkling) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return impl_->active->program->prefill_batch_capacity();
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    LoadSummary summary = impl_->load;
    if (const auto top = impl_->options.hybrid_experts.experts_per_token) {
        summary.prefill_signature += "-k" + std::to_string(*top);
        if (impl_->options.hybrid_experts.token_alpha) { summary.prefill_signature += "-token-alpha"; }
    }
    return summary;
}

ModelMetadata Engine::model_metadata() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->model_metadata;
}

std::uint32_t Engine::concurrent_output_budget(const PreparedPrompt& prompt) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("concurrent_output_budget requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (impl_->flash || impl_->gemma || impl_->flint || impl_->mistral5 || impl_->muse ||
        impl_->deepseek || impl_->hy4 || impl_->inkling) {
        // One sequence at a time: the whole window past the prompt.
        const std::uint32_t prompt_tokens = prompt.impl_->summary.prompt_tokens;
        return prompt_tokens >= impl_->capacity() ? 0U : impl_->capacity() - prompt_tokens + 1U;
    }
    return impl_->active->program->concurrent_output_budget(prompt.impl_->summary.prompt_tokens);
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> MemorySummary {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->memory_summary();
            }
        },
        impl_->core);
}

SlotSaveResult Engine::save_slot(std::uint32_t slot, const std::string& path,
                                 const std::string& expected_digest) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    ops::DeviceRouteScope routes(impl_->profiles);
    const auto started = std::chrono::steady_clock::now();
    std::scoped_lock io(impl_->slot_io_mutex);
    SlotSaveResult result;
    if (impl_->with_own_core([&](auto& core) {
            runtime::SessionSlotRecord record = core.save_slot(slot, expected_digest);
            result.bytes                      = write_snapshot_file(path, record.bytes);
            result.tokens                     = record.tokens;
            result.session_digest = std::move(record.session_digest);
        })) {
        result.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return result;
    }
    if (auto* hybrid = std::get_if<std::unique_ptr<Impl::HybridGenerationCore>>(&impl_->core)) {
        auto record = (*hybrid)->save_branch(
            slot, slot_model_binding(impl_->options, impl_->load), expected_digest, path,
            [&] { impl_->spill_guard.claim(path); });
        result.bytes = write_snapshot_file(path, record.bytes);
        if (impl_->options.slot_auto_save.enabled) {
            impl_->spill_guard.note_authoritative(path, record.tokens);
        }
        result.tokens = record.tokens;
        result.session_digest = std::move(record.session_digest);
        result.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return result;
    }
    auto snapshot = impl_->generation_core().save_slot(
        slot, slot_model_binding(impl_->options, impl_->load), expected_digest, path,
        [&] { impl_->spill_guard.claim(path); });
    result.bytes = write_snapshot_file(path, snapshot.bytes);
    impl_->spill_guard.note_authoritative(path, snapshot.tokens);

    result.tokens         = snapshot.tokens;
    result.session_digest = std::move(snapshot.session_digest);
    result.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

SlotRestoreResult Engine::restore_slot(std::uint32_t slot, const std::string& path) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    ops::DeviceRouteScope routes(impl_->profiles);
    const auto started = std::chrono::steady_clock::now();
    std::scoped_lock io(impl_->slot_io_mutex);
    impl_->flush_pending_for_path(path);
    // Checked against its checksum before anything is allocated or uploaded.
    const HostBytes snapshot = read_snapshot_file(path);

    SlotRestoreResult result;
    result.bytes = snapshot_file_bytes(snapshot.size());
    if (impl_->with_own_core([&](auto& core) {
            auto [tokens, digest] = core.restore_slot(slot, snapshot.span());
            result.tokens         = tokens;
            result.session_digest = std::move(digest);
        })) {
        result.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return result;
    }
    if (auto* hybrid = std::get_if<std::unique_ptr<Impl::HybridGenerationCore>>(&impl_->core)) {
        auto state = (*hybrid)->restore_branch(
            slot, snapshot.span(), slot_model_binding(impl_->options, impl_->load), path,
            [&] { impl_->spill_guard.claim(path); });
        if (impl_->options.slot_auto_save.enabled) {
            impl_->spill_guard.note_authoritative(path, state.prompt_tokens);
        }
        result.tokens = state.prompt_tokens;
        result.session_digest = std::move(state.session_digest);
        result.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return result;
    }
    auto [tokens, digest] = impl_->generation_core().restore_slot(
        slot, snapshot.span(), slot_model_binding(impl_->options, impl_->load), path,
        [&] { impl_->spill_guard.claim(path); });
    impl_->spill_guard.note_authoritative(path, tokens);

    result.tokens         = tokens;
    result.session_digest = std::move(digest);
    result.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

std::uint32_t Engine::erase_slot(std::uint32_t slot, const std::string& expected_digest) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    ops::DeviceRouteScope routes(impl_->profiles);
    std::scoped_lock io(impl_->slot_io_mutex);
    std::uint32_t erased = 0;
    if (impl_->with_own_core(
            [&](auto& core) { erased = core.erase_slot(slot, expected_digest); })) {
        return erased;
    }
    if (auto* hybrid = std::get_if<std::unique_ptr<Impl::HybridGenerationCore>>(&impl_->core)) {
        return (*hybrid)->erase_branch(
            slot, expected_digest,
            [&](const std::string& path) { impl_->spill_guard.claim(path); });
    }
    return impl_->generation_core().erase_slot(
        slot, expected_digest,
        [&](const std::string& bound_path) { impl_->spill_guard.claim(bound_path); });
}

void Engine::clear_context_cache() {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    ops::DeviceRouteScope routes(impl_->profiles);
    std::scoped_lock io(impl_->slot_io_mutex);
    if (impl_->with_own_core([](auto& core) { core.clear_context_cache(); })) {
        impl_->frontend().clear_caches();
        return;
    }
    std::visit(
        [&](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::HybridGenerationCore>>) {
                core->clear_context_cache(
                    [&](const std::string& path) { impl_->spill_guard.claim(path); });
            } else {
                throw std::invalid_argument("a scoring Engine keeps no context cache");
            }
        },
        impl_->core);
    impl_->frontend().clear_caches();
}

std::vector<SlotState> Engine::slot_states() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::vector<SlotState> states;
    if (impl_->with_own_core([&](auto& core) { states = core.slot_states(); })) { return states; }
    if (const auto* catalog = std::get_if<std::unique_ptr<Impl::GenerationCore>>(&impl_->core)) {
        return (*catalog)->slot_states();
    }
    if (const auto* hybrid = std::get_if<std::unique_ptr<Impl::HybridGenerationCore>>(&impl_->core)) {
        return (*hybrid)->slot_states();
    }
    return {};
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->frontend().media_cache_summary();
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

bool Engine::has_failed() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->has_failed();
            }
        },
        impl_->core);
}

ResidencyStatus Engine::suspend(std::optional<bool> auto_resume) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    ops::DeviceRouteScope routes(impl_->profiles);
    return std::visit(
        [&](auto& core) -> ResidencyStatus {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::HybridGenerationCore>>) {
                return core->suspend(auto_resume);
            } else {
                throw std::invalid_argument("model suspend applies to Generation Engines");
            }
        },
        impl_->core);
}

ResidencyStatus Engine::resume() {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::IdleProfile::Admission admission(impl_->idle);
    ops::DeviceRouteScope routes(impl_->profiles);
    return std::visit(
        [&](auto& core) -> ResidencyStatus {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::HybridGenerationCore>>) {
                return core->resume();
            } else {
                throw std::invalid_argument("model suspend applies to Generation Engines");
            }
        },
        impl_->core);
}

ResidencyStatus Engine::residency() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& core) -> ResidencyStatus {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::HybridGenerationCore>>) {
                return core->residency();
            } else {
                return ResidencyStatus{};
            }
        },
        impl_->core);
}

void Engine::stop() noexcept {
    if (impl_ != nullptr) { impl_->stop(); }
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_memory_peaks();
            }
        },
        impl_->core);
}

} // namespace ninfer

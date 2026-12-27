#include "models/mistral5/executor.h"

#include "core/decode_graph.h"
#include "models/weight_read_ahead.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/stage_link.h"
#include "core/growable_region.h"
#include "core/image_blocks.h"
#include "core/mapped_host_copy.h"
#include "core/sealed_kv.h"
#include "core/stage_link.h"
#include "core/pinned_memory.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"
#include "core/cpu_spin_pool.h"
#include "core/host_copy.h"
#include "core/prompt_span.h"
#include "core/vmm.h"
#include "models/kv_page_pool.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/host_kv_layout.h"
#include "models/mistral5/kernels.h"
#include "models/mistral5/pipeline_cache.h"
#include "models/mistral5/pipeline_experts.h"
#include "models/mistral5/pipeline_graph.h"
#include "models/mistral5/pipeline_trail.h"
#include "models/mistral5/verify_head.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/kv_cache_seal.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"
#include "ops/sparse_attention/sealed.h"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer::models::mistral5 {
namespace {

using kernels::B;
using Tokens  = std::span<const std::int32_t>;
using Indices = std::span<const std::uint32_t>;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Mistral 5 projection failed, ") +
                                 cublasGetStatusString(status));
    }
}

struct Blas {
    cublasHandle_t handle{};

    Blas() { check_blas(cublasCreate(&handle)); }

    Blas(Blas&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}

    Blas& operator=(Blas&& other) noexcept {
        std::swap(handle, other.handle);
        return *this;
    }

    ~Blas() {
        if (handle) { cublasDestroy(handle); }
    }
};

// What a device multiplies the model's matrices with. Core's are the first device's; another's take
// their place while it multiplies the matrices it holds (Core::on_holder).
struct Products {
    // The device that is current.
    Products(cudaStream_t on, const RankContext& rank)
        : stream(on), tensor_cores(rank.compute_capability() >= 80),
          fp16(!tensor_cores && kernels::fp16_products()) {}

    cudaStream_t stream;
    bool tensor_cores;
    bool fp16; // wide calls on FP16 tensor cores (Volta, Turing)
    Blas blas;
    DeviceBuffer handle_workspace;
    DeviceBuffer products32; // linear_fp32()'s, on a card without tensor cores for BF16
    // The BF16 words of a coded matrix for a wide call's products: the whole matrix, or a band of
    // the head's rows; FP16 ones on a card whose wide calls take linear_fp16() (`fp16`).
    DeviceBuffer words;
    std::unique_ptr<WorkspaceArena> block_space; // gguf_project's, for matrices in ggml blocks

    void use_stream(cudaStream_t on) {
        stream = on;
        check_blas(cublasSetStream(blas.handle, stream));
        check_blas(cublasSetWorkspace(blas.handle, handle_workspace.p, handle_workspace.bytes));
    }
};

// A sequence's attention caches, each layer's rows for every position of the context: owned whole,
// or, beside an elastic expert cache, a growable region whose rows are backed only as far as the
// sequence has reached (Core::back), so that the expert cache holds the rest of the device until
// then.
struct Caches {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0;
    std::uint32_t backed = 0; // positions backed in every device layer
    // Host NUMA mode keeps the K/V plane here, independently of the device index plane above.
    std::unique_ptr<HostNumaRegion> numa;
    void* host = nullptr;
    std::size_t host_bytes = 0;
};

struct Sequence {
    std::uint32_t position{};
    std::uint32_t proposed{};
    std::size_t trail_offset{};
    Caches kv;
    DeviceBuffer recurrence, checkpoint, image;
    // Banned words (Options::holds): the state after the first `held_at` tokens, where a hold
    // began; hold_wanted, the position whose state the round that commit() keeps is to leave there.
    DeviceBuffer held;
    std::optional<std::uint32_t> held_at, hold_wanted;
    // A sealed cache's edge store, Core::edge_slot a layer, the checkpoint's and, with holds, the
    // one where the hold began. Pages [1, sealed) of every target layer are sealed, and pages
    // [1, checkpoint_sealed) of the checkpoint's.
    DeviceBuffer edges, checkpoint_edges, held_edges;
    std::uint32_t sealed = 0, checkpoint_sealed = 0;
    std::vector<qwen3_5::VisionItem> items;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::size_t next_image = 0;
    bool encoded           = false;
    std::optional<CudaEventTimer> vision_timer;
    double prior_vision_ms = 0;
    bool timed             = false;
    bool steered           = false; // a nonzero scale of Executor::set_lora
    std::array<std::uint64_t, 2> lora{};
};

// The three capture halves of one PP2 pass. The middle graph belongs to rank one; the other two
// belong to rank zero. Payload copies are nodes of these graphs, while StageLink fences are issued
// by launch_pipeline_graphs() between the launches.
struct PipelineGraph {
    DecodeGraphExecutable forward, middle, head;
    // A graph executable belongs to the device that instantiated it. Keep that information with
    // the three halves so vector moves, replacement and destruction never destroy rank one's graph
    // while rank zero is current.
    DeviceContext* device = nullptr;
    std::size_t owner_rank = 0, middle_rank = 0;

    PipelineGraph() = default;
    PipelineGraph(PipelineGraph&& other) noexcept
        : forward(std::move(other.forward)), middle(std::move(other.middle)),
          head(std::move(other.head)), device(other.device), owner_rank(other.owner_rank),
          middle_rank(other.middle_rank) {
        other.device      = nullptr;
        other.owner_rank  = 0;
        other.middle_rank = 0;
    }
    PipelineGraph& operator=(PipelineGraph&& other) noexcept {
        if (this == &other) { return *this; }
        reset();
        forward     = std::move(other.forward);
        middle      = std::move(other.middle);
        head        = std::move(other.head);
        device      = other.device;
        owner_rank  = other.owner_rank;
        middle_rank = other.middle_rank;
        other.device      = nullptr;
        other.owner_rank  = 0;
        other.middle_rank = 0;
        return *this;
    }
    ~PipelineGraph() { reset(); }

    void reset() noexcept {
        const auto log_binding_error = [](const std::exception& error) {
            std::fprintf(stderr, "CUDA cleanup failed during PipelineGraph device binding: %s\n",
                         error.what());
        };
        if (device == nullptr) {
            forward.reset();
            middle.reset();
            head.reset();
        } else {
            try {
                RankBinding owner(*device, owner_rank);
                forward.reset();
                head.reset();
                if (middle_rank == owner_rank) { middle.reset(); }
            } catch (const std::exception& error) {
                log_binding_error(error);
            }
            if (middle_rank != owner_rank) {
                try {
                    RankBinding middle_bind(*device, middle_rank);
                    middle.reset();
                } catch (const std::exception& error) {
                    log_binding_error(error);
                }
            }
        }
        device      = nullptr;
        owner_rank  = 0;
        middle_rank = 0;
    }

    [[nodiscard]] bool ready() const noexcept {
        return forward.ready() && middle.ready() && head.ready();
    }
};

// A recurrent layer's state and convolution history in a sequence's recurrence buffer.
template <class G>
constexpr std::size_t stride_of =
    kernels::state_values<G> * sizeof(float) + kernels::history<G> * sizeof(B);

// One geometry's executor (weights.h): Nano's or Flash's widths, fixed at compile time.
template <class G>
struct Core : Products {
    static constexpr int hidden = G::hidden, latent = G::latent, width = G::width, heads = G::heads;
    // A GDP layer's projections, an attention layer's query and output width, its indexer's
    // query rows.
    static constexpr int gdp_q = heads * key, gdp_k = 3 * gdp_q, gdp_v = 3 * heads * value,
                         gdp_beta = 3 * heads, gdp_out = heads * value,
                         attention_width = G::query_heads * 256, index_q = G::index_heads * 128;
    static constexpr std::size_t state_stride = stride_of<G>;
    std::unique_ptr<Model> local_model;
    const Model& model;
    const Model& global_model;
    DeviceContext& device;
    Options options;
    // PP2 compacts the global adapters to this rank's layers. The public Options keeps the global
    // object for adapter diagnostics; execution always uses this rank-local view.
    std::shared_ptr<const Lora> lora_edits;
    std::size_t rank = 0, stage_begin = 0, stage_end = 0;
    bool pipeline = false;
    // Shared by both PP2 ranks. The pointer keeps cancellation binding and clearing noexcept; the
    // callback itself is borrowed only for the worker scope that installed it.
    std::shared_ptr<std::function<bool()>> cancellation;
    bool pipeline_call_active = false;
    // Pipeline ranks borrow a rank-local model view, so sequence and workspace allocations contain
    // only the layers and state owned by that rank.
    std::unique_ptr<Core> next;
    // Every public Executor call passes through this gate. In PP2 it protects the shared
    // rank-local workspaces and the single StageLink slot in each direction until both streams
    // have drained in finish_pipeline_call().
    PipelineCallGate pipeline_calls;
    std::unique_ptr<StageLink> forward_link, backward_link;
    DeviceBuffer stage_input;
    // Routed experts a token: the trained ten, or --experts-per-token's.
    const int routes = options.experts_per_token ? int(options.experts_per_token) : selected;
    Memory memory;
    // Beside an automatic cache of host or disk experts on one rank the attention caches grow with
    // their sequences, and the expert cache is elastic (ExpertDeliveryOptions::elastic). PP2 owns
    // these growing caches independently on each rank; its two deliveries have independent memory
    // and workspace loans. Products owns cuBLAS and its stream workspace.
    bool growing = false;
    // Where the sequences' caches cannot all reach max_context, the device bytes they share
    // (Options::share_context); 0 otherwise.
    std::uint64_t shared = 0;
    static constexpr std::size_t kKvHeadroom = std::size_t(256) << 20;
    // What the device keeps free beside the planned memory, as the other own families do: room for
    // the CUDA graphs where this run captures them, else for the kernels CUDA loads at their first
    // launch (lazy module loading), which a prompt or reply reaches after startup.
    static constexpr std::size_t kGraphReserve  = std::size_t(320) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;
    [[nodiscard]] std::size_t launch_reserve() const {
        return options.cuda_graphs ? kGraphReserve : kKernelReserve;
    }
    std::uint64_t kv_fixed = 0; // the bytes that do not grow
    std::atomic<std::uint64_t> kv_backed{0};
    // The shared KV page pool (Options::kv_page_budget_bytes) behind the sequences' caches, which
    // give their granules back to it before it goes.
    std::unique_ptr<KvPagePool> pages;
    std::vector<Sequence> sequences;
    ImageFloors image_floors;
    // In a span of several chunks the coded matrices of the layer that runs stay in `words` after
    // its first chunk (`decoded`, their offsets), so each is decoded and converted once a span.
    std::vector<std::pair<Weight, std::int64_t>> decoded;
    std::int64_t decoded_end = 0;
    bool keeps_decoded       = false;
    // --fast-prefill: a prompt's wide products of the text layers' matrices with BF16 outputs (not
    // the router's FP32 ones) in integer arithmetic on the MMQ kernels, the weights rounded to
    // ggml Q8_0 rows (`rounded`, each matrix once a layer) and the inputs to Q8_1. The products of
    // a band of q8_band rows pass through an FP32 plane. Every Core, including a PP2 child,
    // allocates and rounds these buffers on its own rank.
    DeviceBuffer q8_weights, q8_input, q8_plane, q8_fixup;
    std::vector<std::pair<Weight, std::int64_t>> rounded;
    std::int64_t rounded_end = 0;
    int q8_band              = 0;
    bool integer_layers      = false;
    // --fast-prefill: a prompt's grouped expert calls in E4M3 where the card has its tensor cores,
    // in int8 on the other cards of the Ampere tier.
    bool fast_experts = false;
    static constexpr std::size_t kPlaneBytes = std::size_t(64) << 20;
    static constexpr std::int64_t rounded_bytes(std::int64_t values) {
        return (values / 32 * 34 + 255) / 256 * 256;
    }
    // A wide call multiplies the head a band of rows at a time, either form, so that a 12-bit head
    // gives the products of the BF16 one.
    static constexpr int kHeadRows = 8192;
    DeviceBuffer scratch, logits, tokens, position, streams, indices, scores, top;
    // Experimental PP2 verification head: a persistent T2 copy and call-scoped candidate planes.
    DeviceBuffer verify_codes, verify_scales, verify_band, verify_rows, verify_candidates, verify_scores;
    int verify_columns = 0;
    bool verify_ready = false, fused_verify_active = false;
    DeviceBuffer router, weights, branch, routing;
    int index_rows = 0;
    std::unique_ptr<CpuExperts> cpu_experts; // outlives `delivery`, whose service calls it
    std::unique_ptr<ExpertDelivery> delivery;
    // Expert parallelism: device r serves experts [ranges[r].first, ranges[r].second) of every MoE
    // layer, from a delivery and cache of its own or, with the experts on the devices, from its
    // piece of the banks (Model::pieces). Rank 0 routes a call, sends its latent inputs and routes
    // to the others (route()), which reply with the product rows of their pairs, and takes those
    // rows beside its own before combine(): every pair's row is the one a single device computes.
    // A hot placement (Model::owners) first numbers the routes in its order (`place`).
    struct Peer {
        cudaStream_t stream = nullptr;
        // Its CPU share of a narrow call's misses (outlives `delivery`, whose service calls it).
        std::unique_ptr<CpuExperts> cpu;
        std::unique_ptr<ExpertDelivery> delivery;
        DeviceBuffer local, intermediate, workspace; // its pairs' IDs, up products, grouping
        // Beside an elastic expert cache the three hold kept_tokens' pairs, enough for decoding and
        // verification; a wider prompt call borrows them for its chunk from this device's own
        // cache (lend_peers(), give_back_peers()), `lent` while it runs.
        bool elastic = false; // its expert cache gives memory back (peer_elastic())
        GrowableRegion lent;
        int* lent_local       = nullptr;
        B* lent_intermediate  = nullptr;
        void* lent_workspace  = nullptr;

        [[nodiscard]] int* ids() const { return lent ? lent_local : static_cast<int*>(local.p); }
        [[nodiscard]] B* products() const {
            return lent ? lent_intermediate : static_cast<B*>(intermediate.p);
        }

        [[nodiscard]] void* grouping() const { return lent ? lent_workspace : workspace.p; }
    };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
    std::vector<Peer> peers; // by rank; rank 0's is unused
    std::unique_ptr<ExpertParallelExchange> exchange;
    DeviceBuffer pack, local; // rank 0's input of a call and its pairs' IDs

    // The matrices that another device holds (Matrix::rank): a call's input goes there, the product
    // comes back, and the device computes it on the stream of its experts (on_holder()).
    struct Holder {
        std::optional<Products> products;
        std::unique_ptr<StageLink> down, up;
        DeviceBuffer rows, middle; // the input, and an MLP's inner rows or the head's logits
        std::size_t slot = 0;
    };

    std::vector<Holder> holders; // by rank, empty where the first device holds every matrix
    DeviceBuffer place;       // a hot placement's position of every expert of every MoE layer
    // Per-slot and ordered pair graphs, adapted from Kim OpenSourcer's E2 and B2
    // (2026 Nano graph recipe contributors, #1170). Bound graph storage independently
    // of the request limit. The two orders bind different KV and recurrence pointers.
    static constexpr std::uint32_t kGraphTokens = 4;
    struct SlotGraphs {
        std::vector<DecodeGraphExecutable> plain, steered, draft;
        DecodeGraphExecutable pair_decode, pair_verify; // this slot first, its peer second
        // PP2 needs a separate graph for each rank and for the return/head half. These families
        // are populated only for a pipeline; the single-rank families above remain unchanged.
        std::vector<PipelineGraph> pipeline_plain, pipeline_steered;
        PipelineGraph pipeline_pair_decode, pipeline_pair_verify;
    };
    std::array<SlotGraphs, 2> graphs;
    // The LoRA adapters (Options::lora, kernels::Directions): their directions, factors and
    // owners, each sequence's scales, the sequence numbers and the sequence of each row of a call
    // of several sequences.
    DeviceBuffer lora_units, lora_factors, lora_owners, lora_scales, lora_sequences, lora_rows;
    // Reads a narrow call's weights into the L2 cache beside the kernels before those that take
    // them. Null where the device's cache is too small (ops::weight_read_ahead_budget).
    std::unique_ptr<models::WeightReadAhead> ahead;
    bool reads_ahead = false; // the call that runs
    // Rank-local prompt state; PP2 inherits it through ScopedPipelinePrompt.
    bool prompting   = false; // the call that runs is a prompt's (forward(), forward_pieces())

    // The side stream of fork_experts().
    struct Side {
        cudaStream_t stream = nullptr;
        std::unique_ptr<WorkspaceArena> block_space; // its own, as Core::block_space

        ~Side() {
            if (stream) { (void)cudaStreamDestroy(stream); }
        }
    } side;

    struct Mark {
        cudaEvent_t event = nullptr;

        Mark() = default;
        void create() {
            if (!event) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
        }
        ~Mark() { (void)cudaEventDestroy(event); }
    } forked, joined;

    ExpertDelivery::Call call; // of the MoE layer that runs
    DeviceBuffer draft_ids, draft_probs, draft_state, image_input;
    std::unique_ptr<PinnedHostBuffer> drafted; // the drafts and then their log-probabilities
    DeviceBuffer pixels;
    // A streamed tower's window (Model::Vision::streamed): block i's matrices go to slot i % 2 on
    // `copy` while block i - 1 computes from the other.
    struct Window {
        DeviceBuffer slot[2];
        std::size_t bytes = 0;
        cudaStream_t copy = nullptr;
        Mark copied[2], used[2];

        Window() {
            for (auto* mark : {&copied[0], &copied[1], &used[0], &used[1]}) { mark->create(); }
        }
        ~Window() {
            if (copy) { (void)cudaStreamDestroy(copy); }
        }
    };
    std::unique_ptr<Window> window;
    std::unique_ptr<WorkspaceArena> head_space;
    // A prompt step (prompt_step()): one chunk, or a span of up to kSpanChunks of them that run
    // layer by layer: with host or disk experts, so that a layer's missing experts cross the bus
    // once for the span, and with device experts beside 12-bit matrices, decoded once for it
    // (coded_span()). Every chunk computes the bits it would alone, except a last one that alone
    // runs as two calls (prompt()).
    static constexpr std::uint32_t kSpanChunks = 8;
    std::uint32_t span_tokens                  = 0;
    // Beside an elastic expert cache the workspace and residual rows of kept_tokens stay reserved,
    // enough for decoding and verification; a prompt call of more tokens borrows its residual rows
    // and, past kept_tokens, the workspace of its chunk from the cache (borrow_span(),
    // give_back()), so that the cache keeps that memory while the sequences decode. A fixed cache
    // leaves all of them in the workspace. `span_rows` and `prompt_scratch`: the borrowed memory of
    // the call that runs.
    static constexpr std::uint32_t kKeptTokens = 2048;
    std::uint32_t kept_tokens                  = 0;
    bool borrows                               = false;
    float* span_rows                           = nullptr;
    B* prompt_scratch                          = nullptr;
    // One verification is live until commit. Its sequences use disjoint ranges, in input
    // order, for all but their last states (which are already in recurrence).
    DeviceBuffer verification_trail;
    // Host NUMA K/V rows have a fixed host reservation and a compact device index row. The host
    // allocation is per sequence and rank; its address stays fixed for graphs and image copies.
    bool host_kv = false;
    std::optional<vmm::HostNumaAllocation> host_allocation;
    DeviceBuffer image_row; // one canonical combined row used to pack split rows for context images

    // A sealed cache (KvForm::Index, docs/maintainer/sealed-kv.md): a target layer's cache holds the
    // rows of its index keys, then the pages of its keys, then those of its values, context_rows
    // positions each; a sequence's edge store holds each layer's first page and its last three. A
    // call of more than kSealedKVStoreColumns tokens seals the pages it completes; the pages a
    // narrower one completes are sealed before a later call reads past them (back()).
    bool sealed_kv = false;
    std::uint32_t context_rows = 0;  // a plane's positions: max_context, to whole pages if sealed
    std::size_t key_row = 0, value_row = 0, edge_slot = 0; // a position's, a layer's edge store
    DeviceBuffer page_table, masks, counts, list_positions, key_window, value_window;
    DeviceBuffer branch_edges; // a sequence's edge store before its branches
    std::unique_ptr<WorkspaceArena> sealed_space;
    // By device rank: the addresses of the experts the devices keep whole, as ExpertDelivery's
    // tables list a bank's (resident()).
    std::vector<DeviceBuffer> resident_tables;

    // One sequence's rows of a call: all of them, or beside other sequences' a few from `first` on.
    struct Part {
        Sequence* sequence;
        int first, n;
        kernels::Trail trail;
    };

    using Parts = std::span<const Part>;

    // Host-side description of the rank-one half of a call. It is built outside capture and is
    // shared by eager execution, graph capture and graph replay; no device pointer is recomputed
    // while a stream is being captured.
    struct PipelineCall {
        std::vector<Part> child;
        std::array<int, kernels::projection_tokens> at{};
    };

    std::size_t recurrent_bytes() const {
        return state_stride * model.recurrent + (model.mtp ? hidden * sizeof(B) : 0);
    }

    // The target layers keep their caches in the rows of --kv-dtype (kv_rows.h); the MTP layer,
    // whose keys and values are not rounded, in BF16 rows after them.
    KvForm form(int state) const {
        return model.mtp && state == model.mtp->layer.state ? KvForm::Bf16 : options.kv_form;
    }
    // Canonical combined-row bytes are also the persistent context-image row size. Device rows
    // are smaller only when the split host path is active; sealed pages retain their own planes.
    std::size_t row_bytes(int state) const {
        return row_layout(form(state)).bytes +
               (form(state) == KvForm::Index ? key_row + value_row : 0);
    }
    std::size_t device_row_bytes(int state) const {
        return host_kv && form(state) != KvForm::Index
                   ? std::size_t(split_kv_row_layout(form(state)).index.bytes)
                   : row_bytes(state);
    }
    std::size_t host_row_bytes(int state) const {
        return host_kv && form(state) != KvForm::Index
                   ? std::size_t(split_kv_row_layout(form(state)).host.bytes)
                   : 0;
    }
    // Calls fn(offset, bytes) for each device plane of layer `state`'s cache: its offset in the
    // layer and the bytes a position takes. Host K/V planes are addressed separately.
    template <class Fn>
    void each_plane(int state, Fn&& fn) const {
        if (form(state) != KvForm::Index) {
            fn(std::size_t(0), device_row_bytes(state));
            return;
        }
        constexpr std::size_t index = row_layout(KvForm::Index).bytes;
        fn(std::size_t(0), index);
        fn(index * context_rows, key_row);
        fn((index + key_row) * context_rows, value_row);
    }
    // The bytes of a sequence's edge stores of the sealed layers.
    std::size_t edge_bytes() const {
        std::size_t bytes = 0;
        for (int i = 0; i < model.attention; ++i) {
            if (form(i) == KvForm::Index) { bytes += edge_slot; }
        }
        return bytes;
    }
    // Device bytes of a position in the caches of the layers before `state`, of all of them by
    // default. Host K/V bytes are not part of device growth or page-pool accounting.
    std::size_t position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) {
            bytes += device_row_bytes(i);
        }
        return bytes;
    }
    std::size_t host_position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) {
            const std::size_t row = host_row_bytes(i);
            if (row > std::numeric_limits<std::size_t>::max() - bytes) {
                throw HostNumaAllocationFailed("Mistral 5 host K/V plane size overflows");
            }
            bytes += row;
        }
        return bytes;
    }
    std::size_t host_cache_bytes() const {
        const std::size_t rows = host_position_bytes();
        if (rows != 0 && context_rows > std::numeric_limits<std::size_t>::max() / rows) {
            throw HostNumaAllocationFailed("Mistral 5 host K/V reservation size overflows");
        }
        return rows * context_rows;
    }
    // Persistent images always use the canonical combined rows, including in split mode.
    std::size_t image_position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) { bytes += row_bytes(i); }
        return bytes;
    }
    // The whole blocks of positions an image at `position` starts with.
    std::uint32_t image_blocks(std::uint32_t position) const {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    // The aggregate image layout of this rank and, for PP2, the next rank. Keeping the rank-local
    // position and fixed parts separate lets the host layout helper account for their order.
    PipelineImageLayout image_layout(std::uint32_t position) const {
        std::array<PipelineImageRank, 2> ranks{{
            {image_position_bytes(), recurrent_bytes() + edge_bytes()},
            {0, 0},
        }};
        std::size_t count = 1;
        if (next) {
            ranks[1] = {next->image_position_bytes(), next->recurrent_bytes() + next->edge_bytes()};
            count    = 2;
        }
        return pipeline_image_layout(std::span<const PipelineImageRank>(ranks).first(count),
                                     position, options.image_blocks);
    }

    void* layer_cache(const Sequence& s, int state) const {
        return static_cast<std::byte*>(s.kv.p) + position_bytes(state) * context_rows;
    }
    void* host_layer_cache(const Sequence& s, int state) const {
        return static_cast<std::byte*>(s.kv.host) + host_position_bytes(state) * context_rows;
    }

    // A sealed layer's pages and edge store of `s` for a call of n tokens.
    PagedKVLayerView sealed_view(const Sequence& s, int state, int n) const {
        auto* base             = static_cast<std::uint8_t*>(layer_cache(s, state));
        constexpr auto index   = std::size_t(row_layout(KvForm::Index).bytes);
        const int pages        = int(context_rows / kPagedKVPageSize);
        PagedKVLayerView view;
        view.k_pages      = Tensor(base + index * context_rows, DType::U8,
                                   {int(key_row), kPagedKVPageSize, 1, pages});
        view.v_pages      = Tensor(base + (index + key_row) * context_rows, DType::U8,
                                   {int(value_row), kPagedKVPageSize, 1, pages});
        view.block_table  = Tensor(page_table.p, DType::I32, {pages});
        view.head_dim     = 256;
        view.num_kv_heads = 1;
        view.storage      = options.sealed_kv;
        auto* edges       = static_cast<std::uint8_t*>(s.edges.p) + edge_slot * state;
        view.edges.keys       = edges;
        view.edges.values     = edges + edge_slot / 2;
        view.edges.slot_bytes = std::int64_t(edge_slot);
        if (n > kSealedKVStoreColumns) {
            view.edges.key_window   = static_cast<std::uint8_t*>(key_window.p);
            view.edges.value_window = static_cast<std::uint8_t*>(value_window.p);
        }
        return view;
    }

    // Seals pages [max(1, from), end / 64) of every sealed layer of `s` from `edges`, its edge
    // store or its checkpoint's.
    void seal(const Sequence& s, std::uint32_t from, std::uint32_t end, const DeviceBuffer& edges) {
        const std::uint32_t first = std::max(1U, from), last = end / kPagedKVPageSize;
        if (!sealed_kv || first >= last) { return; }
        constexpr auto index    = std::size_t(row_layout(KvForm::Index).bytes);
        const auto page_bytes   = std::size_t(sealed_kv_edge_page_bytes(256));
        std::vector<ops::SealedKVPage> pages;
        for (int i = 0; i < model.attention; ++i) {
            if (form(i) != KvForm::Index) { continue; }
            auto* base       = static_cast<std::uint8_t*>(layer_cache(s, i));
            const auto* edge = static_cast<const std::uint8_t*>(edges.p) + edge_slot * i;
            for (std::uint32_t page = first; page < last; ++page) {
                const std::size_t at = page_bytes * std::size_t(sealed_kv_edge_index(int(page)));
                const std::size_t row = std::size_t(page) * kPagedKVPageSize;
                pages.push_back({.key_edges   = edge + at,
                                 .value_edges = edge + edge_slot / 2 + at,
                                 .key_page    = base + index * context_rows + row * key_row,
                                 .value_page  = base + (index + key_row) * context_rows +
                                               row * value_row});
            }
        }
        if (!pages.empty()) {
            ops::kv_cache_seal(pages, options.sealed_kv, 256, 1, stream,
                               ops::SealedKVReader::SelectedBlocks);
        }
    }

    // Before a call of `s`: the pages its kept positions complete.
    void seal(Sequence& s) {
        seal(s, s.sealed, s.position, s.edges);
        s.sealed = std::max(s.sealed, s.position / kPagedKVPageSize);
    }

    // After a call of n positions of `s` from `first`: the pages its chunks of more than
    // kSealedKVStoreColumns tokens sealed, each the pages it completed.
    void sealed_by(Sequence& s, std::uint32_t first, std::uint32_t n) {
        if (!sealed_kv || !n) { return; }
        const std::uint32_t chunk = std::min(n, options.prefill_chunk);
        const std::uint32_t last  = (n - 1) / chunk * chunk;
        if (n - last > std::uint32_t(kSealedKVStoreColumns)) {
            s.sealed = std::max(s.sealed, (first + n) / kPagedKVPageSize);
        } else if (last) {
            s.sealed = std::max(s.sealed, (first + last) / kPagedKVPageSize);
        }
    }

    B* last_hidden(Sequence& s) const {
        return reinterpret_cast<B*>(static_cast<std::byte*>(s.recurrence.p) +
                                    model.recurrent * state_stride);
    }

    BoundedWaitControl pipeline_wait_control() const {
        BoundedWaitControl control;
        control.timeout = std::chrono::milliseconds(options.pipeline_wait_timeout_ms);
        // A client cancellation is handled at the next step boundary: an already issued PP2 call
        // must drain on both ranks before its state can be reused. Only the hard watchdog timeout
        // (and Engine stop/failure handling) may abort the wait.
        return control;
    }

    cudaError_t wait_stream(cudaStream_t target) {
        if (!pipeline || !pipeline_call_active) { return ninfer::wait_for_stream(target); }
        return ninfer::wait_for_stream_bounded(target, pipeline_wait_control());
    }

    void bind_cancellation(std::function<bool()> cancelled) {
        auto state = std::make_shared<std::function<bool()>>(std::move(cancelled));
        cancellation = state;
        if (next) { next->cancellation = std::move(state); }
    }

    void clear_cancellation() noexcept {
        cancellation.reset();
        if (next) { next->clear_cancellation(); }
    }

    Core(const Model& m, DeviceContext& context, Options opt, std::size_t rank = 0,
         bool pipeline = false)
        : Products(context.rank(rank).stream, context.rank(rank)),
          local_model(pipeline ? std::make_unique<Model>(m.stage_view(rank)) : nullptr),
          model(local_model ? *local_model : m), global_model(m), device(context),
          options(std::move(opt)), lora_edits(options.lora), rank(rank), stage_begin(0),
          stage_end(model.layers.size()), pipeline(pipeline),
          growing(!model.banks.empty() && !options.expert_cache_bytes &&
                  !options.kv_page_budget_bytes &&
                  vmm::granularity(context.rank(rank).device) != 0),
          sequences(options.sequences) {
        RankBinding bind(context, rank);
        if (pipeline && options.pipeline_wait_timeout_ms == 0) {
            throw std::invalid_argument("Mistral 5 PP2 needs a positive pipeline wait timeout");
        }
        if (pipeline && options.lora) {
            lora_edits = std::make_shared<const Lora>(
                pipeline_view(*options.lora, global_model, rank));
        }
        forked.create();
        joined.create();
        sealed_kv    = options.kv_form == KvForm::Index;
        if (options.host_numa_kv) {
            if (!pipeline) {
                throw std::invalid_argument("Mistral 5 host NUMA KV requires PP2 pipeline ranks");
            }
            if (!host_kv_supported(options.kv_form, options.kv_page_budget_bytes != 0)) {
                throw std::invalid_argument(
                    "Mistral 5 host NUMA KV does not support sealed or paged caches");
            }
            try {
                host_allocation = vmm::host_numa(device.rank(rank).device);
            } catch (const std::exception& error) {
                throw HostNumaAllocationFailed("Mistral 5 rank " + std::to_string(rank) +
                                               " host-NUMA query failed: " + error.what());
            }
            if (!host_allocation) {
                throw HostNumaAllocationFailed(
                    "Mistral 5 rank " + std::to_string(rank) +
                    " has no usable host-NUMA VMM allocation");
            }
            host_kv = true;
        }
        context_rows = options.max_context;
        if (sealed_kv) {
            if (std::max({options.lookup_tokens, options.mtp_tokens, options.ngram_tokens}) >=
                    kSealedKVStoreColumns ||
                options.prefill_chunk <= kSealedKVStoreColumns) {
                throw std::invalid_argument("Mistral 5: a sealed cache takes verifications of up "
                                            "to 64 tokens and prompt chunks of more");
            }
            const auto bits = [&](bool values) {
                switch (options.sealed_kv) {
                case KvCacheStorage::SealedK4V4: return 4;
                case KvCacheStorage::SealedK4V2: return values ? 2 : 4;
                case KvCacheStorage::SealedK2V2: return 2;
                default: throw std::invalid_argument("Mistral 5: not a sealed KV format");
                }
            };
            context_rows = (options.max_context + kPagedKVPageSize - 1) / kPagedKVPageSize *
                           kPagedKVPageSize;
            key_row   = std::size_t(sealed_kv_row_bytes(bits(false), 256));
            value_row = std::size_t(sealed_kv_row_bytes(bits(true), 256));
            edge_slot = 2 * std::size_t(sealed_kv_edge_role_bytes(256, 1));
            ops::sealed::load_selected(256, options.sealed_kv);
            ops::sealed::load_sparse(options.sealed_kv);
        }
        if (options.trail_rows) {
            verification_trail = DeviceBuffer(options.trail_rows * recurrent_bytes());
            memory.trail_bytes = verification_trail.bytes;
            memory.kv_bytes += memory.trail_bytes;
            kv_fixed += memory.trail_bytes;
        }
        image_floors.assign(options.sequences);
        if (options.kv_page_budget_bytes) {
            pages = std::make_unique<KvPagePool>(options.kv_page_budget_bytes,
                                                 device.rank(rank).device, options.sequences, 256);
        }
        for (auto& s : sequences) {
            if (host_kv) {
                s.kv.host_bytes = host_cache_bytes();
                if (s.kv.host_bytes != 0) {
                    s.kv.numa = std::make_unique<HostNumaRegion>(
                        s.kv.host_bytes, device.rank(rank).device, *host_allocation);
                    s.kv.host = s.kv.numa->data();
                    memory.host_kv_bytes += s.kv.numa->reserved_bytes();
                }
            }
            s.recurrence = DeviceBuffer(recurrent_bytes());
            s.kv.bytes   = position_bytes() * context_rows;
            if (pages) {
                // The pool's granules, as far as the sequence's grant reaches in every layer.
                s.kv.region     = GrowableRegion(s.kv.bytes, pages->region_options());
                s.kv.p          = s.kv.region.data();
                const auto slot = std::uint32_t(&s - sequences.data());
                for (int i = 0; i < model.attention; ++i) {
                    each_plane(i, [&](std::size_t plane, std::size_t row) {
                        pages->add(slot, s.kv.region, position_bytes(i) * context_rows + plane, 1,
                                   0, row, context_rows);
                    });
                }
            } else if (growing) {
                s.kv.region = GrowableRegion(s.kv.bytes, {.device = device.rank(rank).device});
                s.kv.p      = s.kv.region.data();
            } else {
                s.kv.owned = DeviceBuffer(s.kv.bytes);
                s.kv.p     = s.kv.owned.p;
            }
            s.checkpoint = DeviceBuffer(s.recurrence.bytes);
            if (options.holds) { s.held = DeviceBuffer(s.recurrence.bytes); }
            if (sealed_kv) {
                for (DeviceBuffer* edges : {&s.edges, &s.checkpoint_edges, &s.held_edges}) {
                    if (edges == &s.held_edges && !options.holds) { continue; }
                    *edges = DeviceBuffer(edge_slot * model.attention);
                    if (edges->bytes) {
                        CUDA_CHECK(cudaMemsetAsync(edges->p, 0, edges->bytes, stream));
                    }
                }
            }
            const std::size_t fixed = s.recurrence.bytes + s.checkpoint.bytes +
                                      s.held.bytes + s.edges.bytes + s.checkpoint_edges.bytes +
                                      s.held_edges.bytes;
            memory.kv_bytes += fixed + (pages ? 0 : s.kv.bytes);
            kv_fixed += fixed + (growing || pages ? 0 : s.kv.bytes);
        }
        if (pages) {
            pages->require_sequence("Mistral 5");
            const std::uint64_t pool = std::uint64_t(pages->pages()) * pages->page_bytes();
            memory.kv_bytes += pool;
            kv_fixed += pool;
            memory.kv_pages          = pages->pages();
            memory.kv_page_bytes     = pages->page_bytes();
            memory.kv_page_positions = pages->positions(0);
        }
        memory.kv_grows = growing;
        kv_backed       = kv_fixed;
        const std::size_t n    = options.prefill_chunk;
        auto reserve           = [&](DeviceBuffer& block, std::size_t bytes) {
            block = DeviceBuffer(bytes);
            memory.workspace_bytes += bytes;
        };
        if (host_kv) { reserve(image_row, kernels::bf16_row); }
        reserve(handle_workspace, 8U << 20);
        use_stream(stream);
        if (!tensor_cores) { reserve(products32, kernels::product_space * sizeof(float)); }
        if (options.fast_prefill && integer_dense()) {
            std::int64_t most = 0;
            for (const Layer& l : model.layers) {
                std::int64_t sum = 0;
                for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate,
                                        &l.idx_q, &l.idx_k, &l.idx_w, &l.up, &l.down, &l.compress,
                                        &l.expand}) {
                    sum += *w && !w->blocks && !w->rank ? rounded_bytes(w->values) : 0;
                }
                most = std::max(most, sum);
            }
            constexpr int widest =
                std::max({hidden, gdp_out, attention_width, G::mlp, width, latent});
            q8_band = std::max(128, int(kPlaneBytes / (n * sizeof(float))) / 128 * 128);
            reserve(q8_weights, std::size_t(most));
            reserve(q8_input, ops::gguf::matrix_activation_bytes(widest, int(n)));
            reserve(q8_plane, std::size_t(q8_band) * n * sizeof(float));
            reserve(q8_fixup, ops::gguf::matrix_fixup_capacity_bytes());
        }
        reserve(branch, recurrent_bytes());
        if (rank == 0) {
            reserve(logits, std::size_t(Executor::kMaxLogitRows) * vocab * sizeof(B));
            if (options.fused_verify_head && pipeline) {
                const int widest = int(std::max({options.lookup_tokens, options.mtp_tokens,
                                                 options.ngram_tokens})) + 1;
                const std::int64_t columns = std::int64_t(std::max(1U, options.sequences)) * widest;
                verify_columns = static_cast<int>(std::min<std::int64_t>(Executor::kMaxLogitRows,
                                                                         columns));
                reserve(verify_codes, std::size_t(vocab) * (hidden / 4));
                reserve(verify_scales, std::size_t(vocab) * (hidden / 128) * sizeof(std::uint16_t));
                reserve(verify_band, std::size_t(std::min(vocab, kernels::fused_verify_band_rows)) * hidden *
                                         sizeof(B));
                reserve(verify_rows, std::size_t(verify_columns) * kernels::fused_verify_candidates * hidden *
                                         sizeof(B));
                reserve(verify_candidates,
                        std::size_t(verify_columns) * kernels::fused_verify_candidates * sizeof(std::int32_t));
                reserve(verify_scores,
                        std::size_t(verify_columns) * kernels::fused_verify_candidates * sizeof(B));
            }
        }
        // A call's first positions, or those of every draft step of several sequences (propose()).
        reserve(position, std::max({kSpanChunks, std::uint32_t(kernels::projection_tokens),
                                    options.mtp_tokens * draft_rows()}) *
                              sizeof(int));
        reserve(router, n * experts * sizeof(float));
        reserve(indices, n * routes * sizeof(int));
        reserve(weights, n * routes * sizeof(float));
        if (options.max_context > index_top) {
            index_rows = kernels::index_rows(options.max_context, n);
            reserve(scores, index_rows * std::size_t(kernels::index_stride(options.max_context)) *
                                sizeof(unsigned));
            reserve(top, n * index_top * sizeof(int));
        }
        if (sealed_kv) {
            if (!top.p) { reserve(top, n * index_top * sizeof(int)); }
            reserve(masks, n * index_top);
            reserve(counts, n * sizeof(int));
            reserve(list_positions, n * sizeof(int));
            const auto window = std::size_t(sealed_kv_window_bytes(256, 1, int(n)));
            reserve(key_window, window);
            reserve(value_window, window);
            std::vector<std::int32_t> identity(context_rows / kPagedKVPageSize);
            std::iota(identity.begin(), identity.end(), 0);
            reserve(page_table, identity.size() * sizeof(std::int32_t));
            page_table.copy_from_host(identity.data(), page_table.bytes);
            reserve(branch_edges, edge_slot * model.attention);
            const std::size_t space = std::max<std::size_t>(
                256, ops::sealed::sparse_attention_workspace_bytes(G::query_heads, int(n)));
            sealed_space = std::make_unique<WorkspaceArena>(space);
            memory.workspace_bytes += space;
        }
        // A pipeline has no span loan: its wide call uses the rank-local scratch allocated for the
        // whole chunk, even when the single-rank growing path would borrow the expert cache.
        kept_tokens = growing && !pipeline
                          ? std::min<std::uint32_t>(std::uint32_t(n), kKeptTokens)
                          : std::uint32_t(n);
        reserve(scratch, scratch_bytes(kept_tokens));
        reserve(routing, grouping_bytes(int(n), routes));
        list_residents();
        if (model.vision) {
            const std::size_t cells = options.image_cells;
            // Patches, residual and projected activations share storage over disjoint lifetimes.
            reserve(pixels, vision_activation_bytes(cells));
            if (model.mtp) { reserve(image_input, n * hidden * sizeof(B)); }
            memory.vision_encode_bytes = pixels.bytes;
            for (auto& seq : sequences) {
                reserve(seq.image, cells * hidden * sizeof(B));
                seq.vision_timer.emplace(device, stream);
            }
            if (model.vision->streamed) {
                window = std::make_unique<Window>();
                for (const Matrix* w : block_matrices(model.vision->blocks[0])) {
                    window->bytes += slot_bytes(*w);
                }
                memory.vision_pinned_bytes = window->bytes * std::size(model.vision->blocks);
                for (auto& slot : window->slot) { reserve(slot, window->bytes); }
                memory.vision_window_bytes = 2 * window->bytes;
                CUDA_CHECK(cudaStreamCreateWithFlags(&window->copy, cudaStreamNonBlocking));
            }
        }
        if (model.mtp) {
            const std::uint32_t rows = draft_rows();
            draft_ids                = DeviceBuffer((1 + options.mtp_tokens) * rows * sizeof(int));
            draft_probs              = DeviceBuffer(options.mtp_tokens * rows * sizeof(float));
            draft_state              = DeviceBuffer(rows * hidden * sizeof(B));
            auto bytes               = ops::argmax_logprobs_workspace_bytes(vocab, int(rows));
            if (const auto& head = model.mtp->head) {
                bytes = std::max(bytes, ops::linear_workspace_capacity_bytes(
                                            head->qtype, vocab, hidden, ops::LinearPolicy::AllowA8,
                                            1, int(rows)));
            }
            head_space = std::make_unique<WorkspaceArena>(bytes);
            drafted =
                std::make_unique<PinnedHostBuffer>(options.mtp_tokens * rows * 2 * sizeof(float));
            memory.drafter_bytes = draft_ids.bytes + draft_probs.bytes + draft_state.bytes + bytes;
        }
        // A decode graph that waits for the experts' delivery and exchanges experts with other
        // devices keeps few branches open (core/expert_parallel.h).
        const bool graph_waits = options.expert_parallel && !m.banks.empty() && options.cuda_graphs;
        if (tensor_cores) { ahead = std::make_unique<models::WeightReadAhead>(graph_waits); }
        if (ahead && !ahead->active()) { ahead.reset(); }
        if (model.banks.empty() && n >= 64) { // fork_experts() needs room in `scratch`
            CUDA_CHECK(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking));
        }
        if (!global_model.blocks.empty()) {
            const std::size_t space = block_workspace(std::numeric_limits<int>::max());
            block_space             = std::make_unique<WorkspaceArena>(space);
            memory.workspace_bytes += space;
            if (side.stream) {
                const std::size_t few = block_workspace(kernels::projection_tokens);
                side.block_space      = std::make_unique<WorkspaceArena>(few);
                memory.workspace_bytes += few;
            }
        }
        if (const auto& lora = lora_edits) {
            if (lora->sites.size() != model.layers.size() || lora->adapters == 0 ||
                lora->adapters > kMaximumLoraAdapters ||
                lora->directions.size() != lora->factors.size() * hidden ||
                lora->owners.size() != lora->factors.size()) {
                throw std::invalid_argument("Mistral 5: LoRA adapters of another model");
            }
            for (const auto& sites : lora->sites) {
                for (const LoraSite& site : sites) {
                    if (site.count > std::uint32_t(kernels::write_directions)) {
                        throw std::invalid_argument("Mistral 5: a LoRA site removes more than " +
                                                    std::to_string(kernels::write_directions) +
                                                    " directions");
                    }
                }
            }
            const std::size_t directions = std::max<std::size_t>(lora->factors.size(), 1);
            reserve(lora_units, directions * hidden * sizeof(float));
            reserve(lora_factors, directions * sizeof(float));
            reserve(lora_owners, directions * sizeof(std::int32_t));
            reserve(lora_scales, sequences.size() * lora->adapters * sizeof(float));
            reserve(lora_sequences, sequences.size() * sizeof(std::int32_t));
            reserve(lora_rows, kernels::projection_tokens * sizeof(std::int32_t));
            if (!lora->factors.empty()) {
                lora_units.copy_from_host(lora->directions.data(),
                                          lora->directions.size() * sizeof(float));
                lora_factors.copy_from_host(lora->factors.data(),
                                            lora->factors.size() * sizeof(float));
                lora_owners.copy_from_host(lora->owners.data(),
                                           lora->owners.size() * sizeof(std::int32_t));
            }
            const std::vector<float> none(sequences.size() * lora->adapters, 0.f);
            lora_scales.copy_from_host(none.data(), none.size() * sizeof(float));
            std::vector<std::int32_t> numbers(sequences.size());
            std::iota(numbers.begin(), numbers.end(), 0);
            lora_sequences.copy_from_host(numbers.data(), numbers.size() * sizeof(std::int32_t));
        }
        if (options.expert_parallel) {
            make_holders();
            plan_ranges();
        }
        span_tokens = pipeline ? n : plan_span();
        borrows     = !pipeline && growing && (span_tokens > n || kept_tokens < n);
        if (pipeline) {
            // The cards exchange one prompt chunk at a time, which bounds every StageLink slot;
            // spans that borrow their rows from the expert cache stay off.
            reserve(stage_input, span_tokens * span_row);
        }
        if (model.coded) {
            std::int64_t coded_values = 0;
            for (std::size_t i = stage_begin; i < stage_end; ++i) {
                const Layer& layer = model.layers[i];
                for (const Matrix* matrix : {&layer.q, &layer.k, &layer.v, &layer.out, &layer.decay,
                                             &layer.beta, &layer.gate, &layer.idx_q, &layer.idx_k,
                                             &layer.idx_w, &layer.up, &layer.down, &layer.router,
                                             &layer.compress, &layer.expand}) {
                    if (matrix->encoded() && matrix->rank == 0) {
                        coded_values = std::max(coded_values, matrix->values);
                    }
                }
            }
            // The output head is read in bands of kHeadRows rows (linear()).
            const std::int64_t band = rank == 0 && model.head.encoded() && !model.head.rank
                                          ? std::int64_t(kHeadRows) * hidden
                                          : 0;
            const std::int64_t span = span_tokens > n ? layer_values() : 0;
            reserve(words, std::max({coded_values, band, span}) * sizeof(B));
        }
        reserve(tokens, span_tokens * sizeof(int));
        reserve(streams, std::size_t(borrows ? kept_tokens : span_tokens) * span_row);
        if (!ranges.empty()) {
            reserve(pack, input_bytes(int(n)));
            reserve(local, n * routes * sizeof(int));
            exchange = std::make_unique<ExpertParallelExchange>(
                device, input_bytes(int(n)), n * routes * latent * sizeof(B), false, graph_waits);
            peers.resize(device.size());
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                Peer& peer = peers[r];
                CUDA_CHECK(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
                if (!holders.empty() && holders[r].products) {
                    holders[r].products->use_stream(peer.stream);
                }
                // Beside an elastic cache, kept_tokens' pairs; a wider chunk borrows its own.
                peer.elastic           = peer_elastic(r);
                const std::size_t kept = peer.elastic ? std::size_t(kept_tokens) : n;
                peer.local        = DeviceBuffer(kept * routes * sizeof(int));
                peer.intermediate = DeviceBuffer(kept * routes * width * sizeof(B));
                peer.workspace         = DeviceBuffer(grouping_bytes(int(kept), routes));
            }
            plan_place();
        }
        {
            // The rows that grow later need their memory too (the elastic cache gives it back,
            // but what else the device holds must leave room for all of them), and the device
            // keeps launch_reserve() free beside the workspace, with every expert on it too.
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t keep = launch_reserve() + (growing ? kKvHeadroom : 0);
            // A chunk wider than kept_tokens borrows its memory from a cache that can give back
            // every slot but the delivery's two transfer banks. A span that finds less runs as its
            // halves (step()).
            const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
            // One transfer bank stays whatever the rows need (ExpertDelivery::make_room).
            const std::uint64_t bank = transfer_slot() * held;
            const auto borrowing     = [&](std::uint32_t tokens) -> std::uint64_t {
                return borrowed_bytes(tokens) + 2 * bank;
            };
            const std::uint64_t lent = growing && kept_tokens < n ? borrowing(std::uint32_t(n)) : 0;
            // Contexts that share their room leave that of a two-chunk span where one fits whole.
            const std::uint64_t context = context_bytes(options.max_context);
            const std::uint64_t pair =
                borrows ? borrowing(std::min(span_tokens, 2 * std::uint32_t(n))) : 0;
            const std::uint64_t left =
                std::max({context + keep + pair <= free ? pair : 0, lent, bank});
            // Where the sequences' caches cannot all reach max_context, they share the room there
            // is, when it holds one sequence's whole context: the Engine core admits a request
            // when the rows of its prompt and output fit beside the running requests'.
            if (growing && options.share_context && options.sequences > 1 &&
                unbacked() + keep + left > free && free > keep + left &&
                context <= free - keep - left) {
                shared          = free - keep - left;
                memory.kv_bytes = kv_fixed + shared;
            } else if (unbacked() + keep + bank > free) {
                throw DeviceMemoryExhausted(
                    "Mistral 5: " + std::to_string(unbacked() >> 20) +
                    " MiB of growing attention caches, " + std::to_string(keep >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading and " +
                    std::to_string(bank >> 20) + " MiB for a block's experts need more than the " +
                    std::to_string(free >> 20) +
                    " MiB free beside the workspace; lower --max-concurrency or --max-context");
            }
            if (!shared && unbacked() + keep + lent > free) {
                throw DeviceMemoryExhausted("Mistral 5: a prompt chunk of " + std::to_string(n) +
                                            " tokens needs more memory than the device keeps "
                                            "beside the workspace; lower --prefill-chunk");
            }
        }
        if (!model.banks.empty()) {
            const std::uint32_t held = ranges.empty() ? experts : ranges[0].second;
            std::vector<ExpertDeliveryLayer> sources = delivery_sources(0, held);
            ExpertDeliveryOptions transport;
            transport.pair_capacity = options.prefill_chunk * routes;
            transport.top_k         = routes;
            // Nano's cache halves its counts every four decode passes where the other families keep
            // 97.5% of them, so a reply's routes displace a long prompt's sooner. RTX 4090, host
            // experts, two drafts a round, 256 new tokens after 64,000 prompt tokens: 147.4 tok/s
            // against 142.0 and 141.7, the same answer, 6% fewer bytes copied. Flash: not measured.
            if constexpr (std::is_same_v<G, Nano>) { transport.tier.decay = 0.5F; }
            transport.cache_bytes   = options.expert_cache_bytes;
            // A growing cache's next positions come from the headroom before the expert cache has
            // to give memory back.
            transport.keep_free_bytes = launch_reserve() + (growing ? kKvHeadroom : 0);
            transport.residents = expert_residents(m.storage_stats().device_bytes(rank), kv_fixed,
                                                   memory.workspace_bytes);
            transport.elastic = growing;
            transport.disk          = options.disk;
            transport.device_waits  = options.cuda_graphs;
            // A graph that also takes rows to the matrices another device holds must not wait for
            // copies of the copy engine: over two RTX 4090 a decode round of Nano's after a prompt
            // of 57,000 tokens once waited for them forever.
            transport.copy_kernel = copy_kernel_default(options.cuda_graphs, !holders.empty());
            const float dma_share   = options.expert_dma_share.value_or(0.F);
            if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
                throw std::invalid_argument(
                    "Mistral 5: the DMA share must be 0..1 and CPU threads 0..256");
            }
            // Every delivery leaves a share of a narrow call's misses to CPU threads when it has a
            // pool. PP2 has two rank-local pools; expert-parallel peers divide shared_pool_threads()
            // over cores of their own. A rank past them copies all its misses.
            const std::uint32_t pools =
                pipeline ? 2U : std::uint32_t(std::max<std::size_t>(peers.size(), 1));
            const std::vector<std::uint32_t> threads =
                pools > 1 ? shared_pool_threads(pools, options.expert_cpu_threads)
                          : std::vector<std::uint32_t>{options.expert_cpu_threads};
            const bool has_cpu_pool = pools == 1 || threads[rank] != 0;
            if (!model.stq && dma_share < 1 && has_cpu_pool) {
                const int most = std::max(kSharedTokens, narrow_tokens());
                cpu_experts = std::make_unique<CpuExperts>(latent, width, routes, model.tiled,
                                                           bank_formats());
                transport.cpu.products      = cpu_experts.get();
                transport.cpu.input_bytes   = CpuExperts::input_bytes(latent, most);
                transport.cpu.product_bytes = CpuExperts::product_bytes(latent, most, routes);
                transport.cpu.share         = 1.0 - double(dma_share);
                transport.cpu.balance       = !options.expert_dma_share;
                transport.cpu.threads       = threads[rank];
                transport.cpu.first_core =
                    std::accumulate(threads.begin(), threads.begin() + std::ptrdiff_t(rank), 0U);
            }
            delivery = std::make_unique<ExpertDelivery>(device.rank(rank), m.files, std::move(sources),
                                                        transport);
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                ExpertDeliveryOptions peer = transport;
                peer.cpu                   = {};
                if (!model.stq && dma_share < 1 && threads[r] != 0) {
                    const int most = std::max(kSharedTokens, narrow_tokens());
                    peers[r].cpu = std::make_unique<CpuExperts>(latent, width, routes, model.tiled,
                                                                bank_formats());
                    peer.cpu.products      = peers[r].cpu.get();
                    peer.cpu.input_bytes   = CpuExperts::input_bytes(latent, most);
                    peer.cpu.product_bytes = CpuExperts::product_bytes(latent, most, routes);
                    peer.cpu.share         = 1.0 - double(dma_share);
                    peer.cpu.balance       = !options.expert_dma_share;
                    peer.cpu.threads       = threads[r];
                    // Each pool on cores of its own, the first device's first.
                    peer.cpu.first_core =
                        std::accumulate(threads.begin(), threads.begin() + std::ptrdiff_t(r), 0U);
                }
                // The attention caches live on the first device: no headroom for their growth
                // here, and the cache gives memory back only to a prompt chunk's pair buffers.
                peer.elastic         = peers[r].elastic;
                peer.keep_free_bytes = launch_reserve();
                peer.residents             = expert_residents(m.storage_stats().device_bytes(r));
                // The delivery serves the calls on the rank's own stream.
                RankContext rank   = device.rank(r);
                rank.stream        = peers[r].stream;
                peers[r].delivery  = std::make_unique<ExpertDelivery>(
                    rank, m.files, delivery_sources(ranges[r].first, ranges[r].second), peer);
            }
        }
        if (options.fused_verify_head && pipeline && rank == 0) { prepare_verify_head(); }
        if (pipeline && rank == 0) {
            {
                RankBinding child(device, 1);
                next = std::make_unique<Core>(m, device, options, 1, true);
            }
            const auto bytes = span_tokens * span_row;
            // Two slots: a prompt's next chunk crosses while the one before it is read.
            forward_link = std::make_unique<StageLink>(
                device, 0, 1,
                StageLinkOptions{.slot_bytes = bytes, .slots = 2, .force_staged = true});
            backward_link = std::make_unique<StageLink>(
                device, 1, 0,
                StageLinkOptions{.slot_bytes = bytes, .slots = 2, .force_staged = true});
        }
    }

    ~Core() {
        RankBinding bind(device, rank);
        if (growing || host_kv) { (void)ninfer::wait_for_stream(stream); }
        if (next) {
            RankBinding child(device, next->rank);
            (void)ninfer::wait_for_stream(next->stream);
            next.reset();
        }
        forward_link.reset();
        backward_link.reset();
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.stream) { continue; }
            RankBinding bind(device, r);
            (void)ninfer::wait_for_stream(peer.stream);
            peer.delivery.reset();
            peer.local        = {};
            peer.intermediate = {};
            peer.workspace    = {};
            if (!holders.empty()) { holders[r] = {}; }
            (void)cudaStreamDestroy(peer.stream);
        }
        exchange.reset();
    }

    Core(const Core&)            = delete;
    Core& operator=(const Core&) = delete;

    // The banks' experts [first, last) of every layer: one device's delivery sources.
    std::vector<ExpertDeliveryLayer> delivery_sources(std::uint32_t first,
                                                      std::uint32_t last) const {
        std::vector<ExpertDeliveryLayer> sources;
        for (const auto& bank : model.banks) {
            if (first > last || last > bank.delivery.experts.size()) {
                throw std::invalid_argument("Mistral 5 expert delivery range is outside its bank");
            }
            ExpertDeliveryLayer layer;
            layer.aliases = bank.delivery.aliases;
            layer.experts.assign(bank.delivery.experts.begin() + first,
                                 bank.delivery.experts.begin() + last);
            sources.push_back(std::move(layer));
        }
        return sources;
    }

    // A pipeline delivery sees only its stage's banks. Translate the global routing profile through
    // the stage view's map before prime(), whose profile must describe exactly its local layers.
    std::optional<ExpertRouteCounts> stage_profile() const {
        if (!options.profile) { return std::nullopt; }
        if (model.bank_sources.size() != model.banks.size()) {
            throw std::logic_error("Mistral 5 pipeline stage has no expert bank map");
        }
        if (options.profile->size() != global_model.banks.size()) {
            throw std::invalid_argument("Mistral 5 routing profile describes other global banks");
        }
        return pipeline_expert_profile(*options.profile, model.bank_sources);
    }

    void prime_stage_delivery() {
        if (!delivery) { return; }
        RankBinding bind(device, rank);
        const auto profile = stage_profile();
        delivery->prime(profile ? &*profile : nullptr);
    }

    // ---- Growing caches -----------------------------------------------------------------------

    // Calls fn(offset, bytes) for each plane of layer i's rows of positions [0, positions) in a
    // sequence's caches.
    template <class Fn>
    void layer_rows(int i, std::uint32_t positions, Fn&& fn) const {
        each_plane(i, [&](std::size_t plane, std::size_t row) {
            fn(position_bytes(i) * context_rows + plane, std::size_t(positions) * row);
        });
    }

    // Device bytes the growing caches may still take.
    std::size_t unbacked() const {
        if (pages) { return 0; } // the pool's granules exist already
        std::size_t bytes = 0;
        for (const Sequence& s : sequences) {
            if (s.kv.region) { bytes += s.kv.region.bytes() - s.kv.region.mapped_bytes(); }
        }
        return bytes;
    }

    // The device bytes of a sequence's caches backed to `positions`, to the 256-position tile that
    // holds them as back() maps them: the granules each layer's planes touch.
    std::uint64_t context_bytes(std::uint32_t positions) const {
        if (!growing || positions == 0) { return 0; }
        const auto tile =
            std::min<std::uint32_t>(options.max_context, (positions + 255) / 256 * 256);
        const std::size_t granule = sequences.front().kv.region.granule();
        std::uint64_t bytes       = 0;
        for (int i = 0; i < model.attention; ++i) {
            layer_rows(i, tile, [&](std::size_t at, std::size_t n) {
                if (n) { bytes += ((at + n + granule - 1) / granule - at / granule) * granule; }
            });
        }
        return bytes;
    }

    // What the start leaves for the growing caches: all of them, or where the sequences may share
    // the room (share_context), one sequence's whole context.
    std::uint64_t growable() const {
        if (!options.share_context || options.sequences < 2) { return unbacked(); }
        return std::min<std::uint64_t>(unbacked(), context_bytes(options.max_context));
    }

    void count_backed() {
        std::uint64_t bytes = kv_fixed;
        if (pages) {
            kv_backed.store(bytes, std::memory_order_relaxed);
            return;
        }
        for (const Sequence& s : sequences) { bytes += s.kv.region.mapped_bytes(); }
        kv_backed.store(bytes, std::memory_order_relaxed);
    }

    // Before a call that writes or reads positions of `s` below `end`: every layer's rows are
    // backed up to the 256-position tile that holds `end`, the expert cache giving memory back when
    // the device keeps less than its headroom beside them. Outside capture.
    void back(Sequence& s, std::uint32_t end) {
        // Sealing reads the completed pages, so it must follow backing. `end` can be below the
        // live position for an image restore: never seal pages that this call did not back.
        const auto seal_backing = [&] {
            if (!sealed_kv) { return; }
            const std::uint32_t through = std::min(s.position, end);
            seal(s, s.sealed, through, s.edges);
            s.sealed = std::max(s.sealed, through / kPagedKVPageSize);
        };
        if (pages) {
            const auto slot = std::uint32_t(&s - sequences.data());
            if (!pages->reserve(slot, end, stream)) {
                throw DeviceMemoryExhausted("Mistral 5: the KV page pool has no pages left for " +
                                            std::to_string(end) + " positions of sequence " +
                                            std::to_string(slot) + "; raise --kv-page-budget");
            }
            seal_backing();
            return;
        }
        if (!growing) {
            seal_backing();
            return;
        }
        const auto positions =
            std::min<std::uint32_t>(options.max_context, (end + 255) / 256 * 256);
        if (positions <= s.kv.backed) {
            seal_backing();
            return;
        }
        std::size_t need = 0;
        for (int i = 0; i < model.attention; ++i) {
            layer_rows(i, positions, [&](std::size_t at, std::size_t bytes) {
                need += s.kv.region.unmapped_bytes(at, bytes);
            });
        }
        const auto apply = [&] {
            bool mapped = true;
            for (int i = 0; i < model.attention && mapped; ++i) {
                layer_rows(i, positions, [&](std::size_t at, std::size_t bytes) {
                    mapped = mapped && s.kv.region.map(at, bytes, stream);
                });
            }
            return mapped;
        };
        if (need) {
            const vmm::GranuleExchange exchange(device.rank(rank).device);
            if (const std::size_t lack = loan_lack(need, launch_reserve())) {
                delivery->make_room(lack);
            }
            while (!apply()) {
                if (delivery->make_room(std::max(need, std::size_t(64) << 20)) == 0) {
                    count_backed();
                    throw DeviceMemoryExhausted(
                        "Mistral 5: no device memory left to grow the attention caches to " +
                        std::to_string(positions) + " positions");
                }
            }
        }
        s.kv.backed = positions;
        count_backed();
        seal_backing();
    }

    // A reset sequence's rows go back to the device, and the expert cache takes what is free beyond
    // its headroom.
    void release(Sequence& s) {
        if (pages) {
            trim_pages(std::uint32_t(&s - sequences.data()), 0);
            return;
        }
        if (!growing || !s.kv.backed) { return; }
        CUDA_CHECK(wait_stream(stream));
        const vmm::GranuleExchange exchange(device.rank(rank).device);
        s.kv.region.unmap(0, s.kv.bytes);
        s.kv.backed = 0;
        count_backed();
        delivery->grow_cache();
    }

    void reset_sequence(std::uint32_t slot, bool keep_pages = false) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        if (!keep_pages) { release(sequence); }
        sequence.position          = 0;
        sequence.sealed            = 0;
        sequence.checkpoint_sealed = 0;
        sequence.items.clear();
        sequence.payloads.clear();
        sequence.next_image = 0;
        image_floors.lower(slot, 0);
        sequence.held_at.reset();
        sequence.hold_wanted.reset();
        CUDA_CHECK(cudaMemsetAsync(sequence.recurrence.p, 0, sequence.recurrence.bytes, stream));
        if (next) { next->reset_sequence(slot, keep_pages); }
    }

    // A request's scales belong to every rank's sequence and scale buffer. The graph families read
    // those buffers at replay, so both ranks must change together before the next pipeline call.
    void set_lora_scales(std::uint32_t slot, std::span<const float> scales,
                         const std::array<std::uint64_t, 2>& key, bool steers) {
        RankBinding bind(device, rank);
        auto& sequence    = sequences.at(slot);
        sequence.lora     = key;
        sequence.steered  = steers && lora_edits != nullptr;
        if (lora_edits) {
            std::array<float, kMaximumLoraAdapters> row{};
            std::copy_n(scales.begin(), std::min<std::size_t>(scales.size(), lora_edits->adapters),
                        row.begin());
            CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(lora_scales.p) +
                                           slot * lora_edits->adapters,
                                       row.data(), lora_edits->adapters * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
        if (next) { next->set_lora_scales(slot, scales, key, steers); }
    }

    // Graph warm-up chooses the plain or steered family without changing a request's scales.
    void set_steered(std::uint32_t slot, bool steered) {
        sequences.at(slot).steered = steered;
        if (next) { next->set_steered(slot, steered); }
    }

    // The pages of sequence `slot` past `tokens` (never past its position) go back to the pool once
    // the stream has finished with them.
    void trim_pages(std::uint32_t slot, std::uint32_t tokens) {
        if (!pages) { return; }
        CUDA_CHECK(wait_stream(stream));
        pages->trim(slot, std::max(tokens, sequences.at(slot).position));
    }

    void trim_pages_all(std::uint32_t slot, std::uint32_t tokens) {
        RankBinding bind(device, rank);
        trim_pages(slot, tokens);
        if (next) { next->trim_pages_all(slot, tokens); }
    }

    // The bytes of one expert of a bank in a device slot. The banks of a GGUF differ in their
    // formats, so in their experts' sizes.
    static std::uint64_t expert_slot(const ExpertBanks& bank) {
        std::uint64_t slot = 0;
        for (const auto& blob : bank.delivery.experts.front()) {
            slot += (blob.bytes + blob.zero_tail + 255) / 256 * 256;
        }
        return slot;
    }

    // An expert's bytes in the delivery's transfer banks, each of which holds any layer's experts.
    std::uint64_t transfer_slot() const {
        std::uint64_t most = 0;
        for (const ExpertBanks& bank : model.banks) { most = std::max(most, expert_slot(bank)); }
        return most;
    }

    // One expert of every bank.
    std::uint64_t expert_slots() const {
        std::uint64_t sum = 0;
        for (const ExpertBanks& bank : model.banks) { sum += expert_slot(bank); }
        return sum;
    }

    // A call's input to the other devices: its latent rows, then its routes.
    std::size_t input_bytes(int n) const {
        return std::size_t(n) * (latent * sizeof(B) + routes * sizeof(int));
    }

    // Each device's experts: in proportion to --tensor-split, or so that every device's misses
    // take the same time, its cache holding what its room beside its own buffers allows and its
    // bus copying the rest (delivery_shares).
    void plan_ranges() {
        if (!model.pieces.empty()) {
            for (std::size_t r = 0; r + 1 < model.ends.size(); ++r) {
                ranges.emplace_back(std::uint32_t(model.ends[r]), std::uint32_t(model.ends[r + 1]));
            }
            return;
        }
        if (model.banks.empty() || device.size() < 2) {
            throw std::invalid_argument("Mistral 5 divides host or disk experts over two or "
                                        "more devices");
        }
        std::vector<double> weights = options.expert_split;
        if (weights.empty()) {
            // A peer's own buffers: the exchange's for a whole chunk, its pair buffers for
            // kept_tokens (a wider chunk borrows them from its elastic cache, lend_peers()).
            const std::size_t n = options.prefill_chunk;
            const auto own = [&](std::size_t r) -> std::uint64_t {
                const std::size_t kept = peer_elastic(r) ? std::size_t(kept_tokens) : n;
                return n * routes * latent * sizeof(B) + input_bytes(int(n)) +
                       kept * routes * width * sizeof(B) + grouping_bytes(int(kept), routes) +
                       ExpertDeliveryOptions{}.keep_free_bytes;
            };
            const auto free = rank_free_bytes(device);
            std::vector<double> room(device.size());
            for (std::size_t r = 0; r < device.size(); ++r) {
                const std::uint64_t peer = own(r);
                // Rank 0 keeps an eighth of its memory for the prompt's spans and workspace.
                const std::uint64_t keep = r ? peer : peer + free[0] / 8;
                room[r] = options.expert_cache_bytes ? double(*options.expert_cache_bytes)
                          : free[r] > keep           ? double(free[r] - keep)
                                                     : 0.0;
            }
            const double all = double(expert_slots()) * experts;
            weights = rank_delivery_shares(device, room, all);
        }
        if (weights.size() != device.size()) {
            throw std::invalid_argument("--tensor-split needs a weight for every device");
        }
        const auto ends = split_experts(experts, weights);
        for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
            ranges.emplace_back(std::uint32_t(ends[r]), std::uint32_t(ends[r + 1]));
        }
        if (ranges[0].second == 0) {
            throw std::invalid_argument(
                "Mistral 5: the first device of --tensor-split needs a share of the experts");
        }
    }

    // A placement whose ranks hold other than consecutive experts: every expert's position in the
    // order of each rank's experts in turn, which route() numbers the routes by.
    void plan_place() {
        std::vector<int> order(model.owners.size() * experts);
        bool plain = true;
        for (std::size_t bank = 0; bank < model.owners.size(); ++bank) {
            for (std::size_t r = 0; r < model.owners[bank].size(); ++r) {
                const auto& held = model.owners[bank][r];
                for (std::size_t j = 0; j < held.size(); ++j) {
                    const auto at = model.ends[r] + j;
                    order[bank * experts + held[j]] = int(at);
                    plain &= held[j] == at;
                }
            }
        }
        if (plain) { return; }
        place = DeviceBuffer(order.size() * sizeof(int));
        CUDA_CHECK(cudaMemcpy(place.p, order.data(), place.bytes, cudaMemcpyHostToDevice));
    }

    struct Rows {
        const Matrix& weights;
        int rows, cols = hidden;
    };

    void read_ahead(std::initializer_list<Rows> matrices) {
        if (!reads_ahead) { return; }
        models::WeightSpans spans;
        for (const Rows& m : matrices) {
            if (m.weights.rank) { continue; }
            spans.add(m.weights.data, kernels::matrix_bytes(m.weights, m.rows, m.cols));
            if (m.weights.scales) { spans.add(m.weights.scales, std::int64_t(m.rows) * m.cols / 32); }
        }
        ahead->launch(spans, stream);
    }

    static constexpr std::size_t span_row = 3 * hidden * sizeof(float); // a token's residual

    // The most chunks (kSpanChunks, 4 or 2, within the context) whose residual rows fit the device
    // beside two whole-layer banks and save more copies than they cost (core/prompt_span.h).
    std::uint32_t plan_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (chunk < 64) { return chunk; }
        if (model.banks.empty()) { return coded_span(); }
        const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        // A wide chunk borrows its workspace with its rows (borrowed_bytes()).
        const std::uint64_t borrowed =
            growing ? borrowed_bytes(chunk) + kKvHeadroom : chunk * std::uint64_t(span_row);
        const std::uint64_t fixed = launch_reserve() + borrowed + 2 * transfer_slot() * held +
                                    options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return chunk; }
        const PromptSpanMemory memory =
            span_memory(growing, options.expert_cache_bytes, free - fixed, expert_slots() * held);
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            if (span_pays(memory, std::uint64_t(tokens - chunk) * span_row, (tokens - 1) / chunk)) {
                return tokens;
            }
        }
        return chunk;
    }

    // Three independent hidden-width slots, a latent vector and the larger of the mixer, dense and
    // routed MLP workspaces of a call of `tokens`. Reuse starts at a stream boundary. The mixer
    // rounds its projections' tokens up to whole spans.
    std::size_t scratch_bytes(std::size_t tokens) const {
        return tokens * (3 * hidden + latent + routes * (width + latent)) * sizeof(B) +
               kernels::span_workspace_bytes<G>(1);
    }

    // What a prompt call of `n` tokens borrows: its residual rows and, for a chunk wider than
    // kept_tokens, the chunk's workspace after them.
    std::size_t borrowed_bytes(std::uint32_t n) const {
        const std::uint32_t chunk = std::min(n, options.prefill_chunk);
        return std::size_t(n) * span_row + (chunk > kept_tokens ? scratch_bytes(chunk) : 0);
    }

    // A prompt call's borrowed memory, the first device's and every other device's, given back
    // when the call ends, also by an error: the next call finds every expert cache whole and no
    // pointer into memory given back. The call gives it back itself when it completes, so that
    // an error there reaches it.
    struct Loan {
        Core& core;
        GrowableRegion& borrowed;
        ~Loan() {
            core.span_rows      = nullptr;
            core.prompt_scratch = nullptr;
            try {
                core.give_back(borrowed);
            } catch (...) {} // a failed wait, under the error that ends the call
        }
    };

    // After the call: its memory back to the expert cache, once the call's work is done.
    void give_back(GrowableRegion& borrowed) {
        give_back_peers();
        if (borrowed) {
            CUDA_CHECK(wait_stream(stream));
            return_span(*delivery, borrowed, stream);
        }
    }

    // Whether device rank r's expert cache is elastic: beside rank 0's, where the rank's device
    // maps VMM granules.
    [[nodiscard]] bool peer_elastic(std::size_t r) const {
        return growing && vmm::granularity(device.rank(r).device) != 0;
    }

    // A peer's pair buffers for a call of `n` tokens: the pairs' IDs, up products and grouping.
    static std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }
    std::size_t peer_bytes(int n) const {
        const std::size_t pairs = std::size_t(n) * routes;
        return aligned(pairs * sizeof(int)) + aligned(pairs * width * sizeof(B)) +
               grouping_bytes(n, routes);
    }

    // Under expert parallelism beside an elastic expert cache, before a prompt call of `n` tokens
    // whose chunk is wider than kept_tokens: every other device's pair buffers for the chunk, its
    // own cache giving memory back as borrow_span() does on the first device, so that those caches
    // keep the memory while the sequences decode. False, every cache whole again, when one has no
    // more to give. Outside capture.
    bool lend_peers(std::uint32_t n) {
        const int chunk = int(std::min(n, options.prefill_chunk));
        if (!growing || chunk <= int(kept_tokens)) { return true; }
        const std::size_t bytes = peer_bytes(chunk), reserve = launch_reserve();
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.elastic || !peer.delivery || peer.lent) { continue; }
            RankBinding bind(device, r);
            CUDA_CHECK(wait_stream(peer.stream));
            const vmm::GranuleExchange exchange(device.rank(r).device);
            make_loan_room(*peer.delivery, bytes, reserve);
            if (loan_fits(bytes, reserve)) { peer.lent = loan_region(bytes); }
            if (!peer.lent) {
                peer.delivery->grow_cache();
                give_back_peers();
                return false;
            }
            const std::size_t pairs = std::size_t(chunk) * routes;
            auto* at                = static_cast<std::byte*>(peer.lent.data());
            peer.lent_local         = reinterpret_cast<int*>(at);
            at += aligned(pairs * sizeof(int));
            peer.lent_intermediate = reinterpret_cast<B*>(at);
            at += aligned(pairs * width * sizeof(B));
            peer.lent_workspace = at;
        }
        return true;
    }

    // After the call: every peer's borrowed pair buffers back to its expert cache.
    void give_back_peers() {
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.lent) { continue; }
            RankBinding bind(device, r);
            CUDA_CHECK(wait_stream(peer.stream));
            const vmm::GranuleExchange exchange(device.rank(r).device);
            peer.lent              = GrowableRegion();
            peer.lent_local        = nullptr;
            peer.lent_intermediate = nullptr;
            peer.lent_workspace    = nullptr;
            peer.delivery->grow_cache();
        }
    }

    // The most values of one layer's coded matrices.
    std::int64_t layer_values() const {
        std::int64_t most = 0;
        for (const Layer& l : model.layers) {
            std::int64_t sum = 0;
            for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate, &l.idx_q,
                                    &l.idx_k, &l.idx_w, &l.up, &l.down, &l.router, &l.compress,
                                    &l.expand}) {
                sum += w->encoded() && !w->rank ? w->values : 0;
            }
            most = std::max(most, sum);
        }
        return most;
    }

    // With device experts, coded matrices take spans of up to kSpanChunks chunks layer by layer,
    // so that a long prompt decodes each matrix once a span and not once a chunk; the span's
    // residual rows and a layer's words take at most half the free memory.
    std::uint32_t coded_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (!model.coded || !options.wide_spans) { return chunk; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t words = std::uint64_t(layer_values()) * sizeof(B);
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra = std::uint64_t(tokens - chunk) * span_row + words;
            if (2 * (extra + launch_reserve()) <= free) { return tokens; }
        }
        return chunk;
    }

    // The words of encoded rows first .. first + rows - 1 of `w` for a wide call: BF16, or FP16
    // where wide calls take linear_fp16() (`fp16`, which leaves --fast-prefill's rounding off).
    const B* words_of(const Matrix& w, int first, int rows, int cols) {
        auto* base                = static_cast<B*>(words.p);
        const std::int64_t values = std::int64_t(rows) * cols;
        const auto decode         = [&](B* to) {
            kernels::decode(w, first, rows, cols, to, stream);
            if (fp16) { kernels::to_half(to, values, stream); }
        };
        if (!keeps_decoded) {
            decode(base);
            return base;
        }
        for (const auto& [data, at] : decoded) {
            if (data == w.data) { return base + at; }
        }
        if ((decoded_end + values) * std::int64_t(sizeof(B)) > std::int64_t(words.bytes)) {
            decoded.clear();
            decoded_end = 0;
        }
        decode(base + decoded_end);
        decoded.emplace_back(w.data, decoded_end);
        decoded_end += values;
        return base + decoded.back().second;
    }

    // Dense projections run on this rank's device. Volta and Turing keep FP16, and the A100 class
    // keeps BF16, as does a card whose profile measured BF16 faster.
    bool integer_dense() const {
        const auto& rank_context = device.rank(rank);
        return !fp16 && rank_context.compute_capability() != 80 &&
               ops::device_route_schedule("mistral5_fast_prefill/dense", 1) != "bf16" &&
               ops::gguf::has_matrix_kernel(ops::gguf::GgmlType::Q8_0);
    }

    // The Q8_0 rows of matrix `w`, rounded at its first wide call of the layer.
    const void* rounded_of(const Matrix& w, int rows, int cols) {
        auto* base = static_cast<std::byte*>(q8_weights.p);
        for (const auto& [data, at] : rounded) {
            if (data == w.data) { return base + at; }
        }
        const std::int64_t values = std::int64_t(rows) * cols, bytes = rounded_bytes(values);
        if (rounded_end + bytes > std::int64_t(q8_weights.bytes)) {
            rounded.clear();
            rounded_end = 0;
        }
        const B* words = w.encoded() ? words_of(w, 0, rows, cols) : static_cast<const B*>(w.data);
        kernels::round_q8_0(words, values, base + rounded_end, stream);
        rounded.emplace_back(w.data, rounded_end);
        rounded_end += bytes;
        return base + rounded.back().second;
    }

    // --fast-prefill's product of a text layer's matrix: Q8_0 weights and Q8_1 inputs, chunk by
    // chunk of tokens and band by band of rows.
    void integer_linear(const Matrix& w, const B* x, B* out, int rows, int cols, int n) {
        using ops::gguf::GgmlType;
        const auto* weights          = static_cast<const std::byte*>(rounded_of(w, rows, cols));
        const std::int64_t row_bytes = cols / 32 * 34;
        const int columns            = int(options.prefill_chunk);
        for (int first = 0; first < n; first += columns) {
            const int m = std::min(columns, n - first);
            ops::gguf::quantize_matrix_activation(GgmlType::Q8_0, x + std::int64_t(first) * cols,
                                                  cols, m, nullptr, q8_input.p, stream);
            for (int row = 0; row < rows; row += q8_band) {
                ops::gguf::matrix_product_bf16(
                    GgmlType::Q8_0, weights + row * row_bytes, row_bytes,
                    std::min(q8_band, rows - row), cols, q8_input.p, m,
                    out + std::int64_t(first) * rows + row, rows,
                    static_cast<float*>(q8_plane.p), q8_fixup.p, stream);
            }
        }
    }

    // Build the persistent T2 copy on rank zero. Encoded heads are decoded a band at a time;
    // plain BF16 rows are copied without a temporary full-head materialization.
    void prepare_verify_head() {
        if (!options.fused_verify_head || !pipeline || rank != 0) { return; }
        // The fused gather understands plain BF16, C12 and MXFP8 rows, not GGUF blocks or a head
        // held by another rank. Keep the exact project_head() fallback for those layouts.
        if (!model.head.data || model.head.blocks || model.head.rank != 0 ||
            (model.head.coded && model.head.scales)) {
            verify_ready = false;
            return;
        }
        auto* codes   = static_cast<std::uint8_t*>(verify_codes.p);
        auto* scales  = static_cast<std::uint16_t*>(verify_scales.p);
        auto* band    = static_cast<B*>(verify_band.p);
        for (int first = 0; first < vocab; first += kernels::fused_verify_band_rows) {
            const int rows = std::min(kernels::fused_verify_band_rows, vocab - first);
            if (model.head.encoded()) {
                kernels::decode(model.head, first, rows, hidden, band, stream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    band, static_cast<const B*>(model.head.data) + std::int64_t(first) * hidden,
                    std::size_t(rows) * hidden * sizeof(B), cudaMemcpyDeviceToDevice, stream));
            }
            kernels::quantize_t2(
                band, rows, hidden, codes + std::int64_t(first) * (hidden / 4),
                scales + std::int64_t(first) * (hidden / 128), stream);
        }
        verify_ready = true;
    }

    // The tokens of one pass of a wide product over matrices of ggml blocks, whose FP32 sums of
    // `rows` rows then take at most kBlockSums.
    static constexpr std::int64_t kBlockSums = 64 << 20;

    static int block_tokens(int rows) {
        return int(std::clamp<std::int64_t>(kBlockSums / (std::int64_t(rows) * 4), 16, 1024));
    }

    // The largest workspace of block_products() of up to `tokens` tokens over any of `matrices`
    // with one input: for each of them as the widest of a call, which sets the tokens of a pass,
    // all that may join it. Of those that device `rank` holds.
    static std::size_t block_bytes(std::span<const Matrix* const> matrices, int tokens,
                                   int rank = 0) {
        std::size_t most = 0;
        for (const Matrix* w : matrices) {
            if (!w->blocks || w->rank != rank) { continue; }
            std::vector<ops::detail::GgufShape> shapes;
            for (const Matrix* other : matrices) {
                const ninfer::Weight* o = other->blocks;
                if (o && other->rank == rank && o->k == w->blocks->k && o->n <= w->blocks->n) {
                    shapes.push_back({o->qtype, o->n, o->k});
                }
            }
            most =
                std::max(most, ops::detail::gguf_project_workspace_bytes(
                                   shapes, 1, std::min(tokens, block_tokens(int(w->blocks->n)))));
        }
        return most;
    }

    std::size_t block_workspace(int tokens, int rank = 0) const {
        std::size_t most = block_bytes(std::array{&model.head}, tokens, rank);
        const auto layer = [&](const Layer& l) {
            most =
                std::max(most, block_bytes(std::array{&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta,
                                                      &l.gate, &l.idx_q, &l.idx_k, &l.idx_w, &l.up,
                                                      &l.down, &l.router, &l.compress, &l.expand},
                                           tokens, rank));
        };
        for (const Layer& l : model.layers) { layer(l); }
        if (model.mtp) {
            layer(model.mtp->layer);
            most = std::max(most, block_bytes(std::array{&model.mtp->linear}, tokens, rank));
        }
        return most;
    }

    // Products of matrices in ggml blocks over the same input rows, which are quantized once.
    void block_products(std::span<const kernels::Projection> parts, const B* x, int cols, int n) {
        int widest = 0;
        for (const auto& p : parts) { widest = std::max(widest, p.rows); }
        const int step = block_tokens(widest);
        for (int first = 0; first < n; first += step) {
            const int m = std::min(step, n - first);
            std::array<Tensor, kernels::projection_parts> outs;
            std::array<ops::detail::GgufProduct, kernels::projection_parts> products;
            for (std::size_t i = 0; i < parts.size(); ++i) {
                const auto& p  = parts[i];
                const auto row = std::int64_t(first) * p.rows;
                auto& product  = products[i];
                product.weight = p.weights.blocks;
                if (p.fp32) {
                    product.f32      = static_cast<float*>(p.out) + row;
                    product.f32_rows = p.rows;
                } else {
                    outs[i]     = Tensor(static_cast<B*>(p.out) + row, DType::BF16, {p.rows, m});
                    product.out = &outs[i];
                }
            }
            const Tensor in(const_cast<B*>(x) + std::int64_t(first) * cols, DType::BF16, {cols, m});
            ops::detail::gguf_project(in, std::span(products).first(parts.size()), *block_space,
                                      stream);
        }
    }

    void linear(const Matrix& w, const B* x, void* out, int rows, int cols, int n,
                bool fp32 = false) {
        if (w.blocks) {
            const kernels::Projection one{w, out, rows, fp32};
            block_products(std::span(&one, 1), x, cols, n);
            return;
        }
        if (n <= kernels::projection_tokens && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32};
            kernels::project(&one, 1, x, cols, n, stream);
            return;
        }
        if (integer_layers && !fp32 && rows % 128 == 0 && cols % 512 == 0) {
            integer_linear(w, x, static_cast<B*>(out), rows, cols, n);
            return;
        }
        const int band = &w == &model.head ? kHeadRows : rows;
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            Weight weights  = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            if (w.encoded()) { weights = words_of(w, first, count, cols); }
            wide_linear(weights, w.encoded(), x,
                        static_cast<std::byte*>(out) + first * (fp32 ? sizeof(float) : sizeof(B)),
                        rows, count, cols, n, fp32);
        }
    }

    // Token t's `rows` products start at value t * stride of `out`. `decoded_words`: w comes from
    // words_of(), in FP16 where fp16 holds.
    void wide_linear(Weight w, bool decoded_words, const B* x, void* out, int stride, int rows,
                     int cols, int n, bool fp32) {
        if (fp16) {
            kernels::linear_fp16(w, decoded_words, x, out, stride, rows, cols, n, fp32,
                                 products32.p, stream);
            return;
        }
        if (!tensor_cores) {
            kernels::linear_fp32(w, x, out, stride, rows, cols, n, fp32,
                                 static_cast<float*>(products32.p), blas.handle, stream);
            return;
        }
        const float alpha = 1.f, beta = 0.f;
        check_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, &alpha, w,
                                CUDA_R_16BF, cols, x, CUDA_R_16BF, cols, &beta, out,
                                fp32 ? CUDA_R_32F : CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }

    // Several matrices over one input: in one launch for a few tokens.
    void linears(std::span<const kernels::Projection> parts, const B* x, int cols, int n) {
        const auto in_blocks = [](const kernels::Projection& p) {
            return p.weights.blocks != nullptr;
        };
        if (std::ranges::any_of(parts, in_blocks)) {
            std::array<kernels::Projection, kernels::projection_parts> blocks, words;
            const auto of_blocks = std::ranges::copy_if(parts, blocks.begin(), in_blocks).out;
            const auto of_words  = std::ranges::remove_copy_if(parts, words.begin(), in_blocks).out;
            block_products({blocks.begin(), of_blocks}, x, cols, n);
            if (of_words != words.begin()) { linears({words.begin(), of_words}, x, cols, n); }
            return;
        }
        if (n <= kernels::projection_tokens) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, stream);
            return;
        }
        for (const auto& p : parts) { linear(p.weights, x, p.out, p.rows, cols, n, p.fp32); }
    }

    // The tower's attention: every patch of the image attends all n patches in 16 heads of 128,
    // in the dense flash Op, without a score matrix.
    void vision_attention(B* q, B* k, B* v, B* out, int n) {
        constexpr int d = 128, heads = 16;
        const auto heads_of = [&](B* p) { return Tensor(p, DType::BF16, {d, heads, n}); };
        const Tensor tq = heads_of(q), tk = heads_of(k), tv = heads_of(v);
        Tensor attended = heads_of(out);
        ops::packed_softmax_attention(tq, tk, tv, {d, heads, heads}, 1.f / std::sqrt(float(d)), n,
                                      attended, stream);
    }

    using Block = Model::Vision::Block;

    // A tower block's matrices, in their order in a window slot.
    static std::array<const Matrix*, 7> block_matrices(const Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }
    static std::array<Matrix*, 7> block_matrices(Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }

    // A block matrix's bytes in a window slot: 2048 x 2048, or 6144 x 2048 and 2048 x 6144 for the
    // MLP, rounded up to 256.
    static std::size_t slot_bytes(const Matrix& w) {
        return (std::size_t(w.values) / 2048 * (w.coded ? 400 * 8 : 2048 * sizeof(B)) + 255) / 256 *
               256;
    }

    // Block i's matrices in window slot `s`.
    Block staged(int i, int s) const {
        Block block  = model.vision->blocks[i];
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (Matrix* w : block_matrices(block)) {
            w->data = cursor;
            cursor += slot_bytes(*w);
        }
        return block;
    }

    // Copies block i to slot `s` once the slot's last block has run; the slot's next user waits
    // for `copied`.
    void upload(int i, int s) {
        CUDA_CHECK(ninfer::wait_for_stream_event(window->copy, window->used[s].event));
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (const Matrix* w : block_matrices(model.vision->blocks[i])) {
            CUDA_CHECK(cudaMemcpyAsync(
                cursor, w->data, std::size_t(kernels::matrix_bytes(*w, w->values / 2048, 2048)),
                cudaMemcpyHostToDevice, window->copy));
            cursor += slot_bytes(*w);
        }
        CUDA_CHECK(cudaEventRecord(window->copied[s].event, window->copy));
    }

    // The image's embeddings in seq.image: from the cache of encoded images when it holds them,
    // else encoded, and then kept there.
    void encode_image(Sequence& seq, const qwen3_5::VisionItem& item) {
        const int n          = item.grid.height * item.grid.width;
        const auto& payload  = *seq.payloads.at(seq.next_image);
        const auto& cache    = options.embeddings;
        const auto key       = cache.key(item, payload, 0, std::uint64_t(n / 4), hidden);
        const auto elements  = std::size_t(n / 4) * hidden;
        const bool keyed     = cache.cache && key.elements() == elements;
        if (keyed) {
            if (const auto hit = cache.cache->lookup(key); hit && hit.elements == elements) {
                CUDA_CHECK(cudaMemcpyAsync(seq.image.p, hit.span().data(), hit.span().size_bytes(),
                                           cudaMemcpyHostToDevice, stream));
                // The lease keeps the cached rows until the copy has read them.
                CUDA_CHECK(wait_stream(stream));
                return;
            }
        }
        encode_tower(seq, item);
        if (keyed) {
            (void)cache.cache->capture(key, [&](std::span<std::uint16_t> output) {
                CUDA_CHECK(cudaMemcpyAsync(output.data(), seq.image.p, output.size_bytes(),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(wait_stream(stream));
            });
        }
    }

    void encode_tower(Sequence& seq, const qwen3_5::VisionItem& item) {
        constexpr int h = 2048;
        int n           = item.grid.height * item.grid.width;
        const auto data = seq.payloads.at(seq.next_image)->span();
        if (!model.vision || !n || item.grid.height % 2 || item.grid.width % 2 ||
            data.size() != std::size_t(n) * 588 || std::size_t(n) > 4 * options.image_cells) {
            throw std::invalid_argument("Invalid Mistral 5 image grid");
        }
        auto& tower    = *model.vision;
        auto* residual = static_cast<B*>(pixels.p);
        B* x           = residual + n * h;
        B* a           = x + n * h;
        B* b           = a + 3 * n * h;
        CUDA_CHECK(
            cudaMemcpyAsync(x, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
        linear(tower.patch, x, residual, h, 588, n);
        kernels::vision_norm(residual, nullptr, tower.pre, residual, n, stream);
        B* update           = nullptr;
        const int count     = int(std::size(tower.blocks));
        const bool streamed = window != nullptr;
        if (streamed) { upload(0, 0); }
        for (int i = 0; i < count; ++i) {
            if (streamed) {
                // The next block goes to the other slot while this one computes.
                if (i + 1 < count) { upload(i + 1, 1 - i % 2); }
                CUDA_CHECK(ninfer::wait_for_stream_event(stream, window->copied[i % 2].event));
            }
            const Block block = streamed ? staged(i, i % 2) : tower.blocks[i];
            kernels::vision_norm(residual, update, block.attention_norm, x, n, stream);
            B* q = a;
            B* k = a + n * h;
            B* v = k + n * h;
            linear(block.q, x, q, h, h, n);
            linear(block.k, x, k, h, h, n);
            linear(block.v, x, v, h, h, n);
            kernels::vision_rope(q, k, n, item.grid.width, stream);
            vision_attention(q, k, v, b, n);
            linear(block.out, b, a, h, h, n);
            kernels::vision_norm(residual, a, block.ffn_norm, x, n, stream);
            linear(block.gate, x, a, 3 * h, h, n);
            linear(block.up, x, b, 3 * h, h, n);
            kernels::vision_activation(a, b, 3 * n * h, stream);
            linear(block.down, a, x, h, 3 * h, n);
            update = x;
            if (streamed) { CUDA_CHECK(cudaEventRecord(window->used[i % 2].event, stream)); }
        }
        kernels::vision_norm(residual, update, tower.norm, b, n, stream);
        kernels::vision_merge(b, x, n, item.grid.width, stream);
        linear(tower.merge, x, a, h, 4 * h, n / 4);
        linear(tower.input, a, b, hidden, h, n / 4);
        kernels::vision_activation(b, nullptr, hidden * (n / 4), stream);
        linear(tower.output, b, static_cast<B*>(seq.image.p), hidden, hidden, n / 4);
    }

    // Only the cells occupy image embeddings. Row separators and the image end
    // use their normal token vectors, even when a chunk ends in an image.
    bool inject(Sequence& seq, int n, float* residual) {
        const auto from = std::size_t(seq.position), until = from + n;
        bool injected = false;
        bool started  = false;
        while (seq.next_image < seq.items.size()) {
            const auto& item = seq.items[seq.next_image];
            if (item.token_spans.front().begin >= until) { break; }
            // An image wholly before the position the sequence resumes at is in its state.
            if (const auto last = item.token_spans.back();
                !seq.encoded && last.begin + last.count <= from) {
                seq.payloads[seq.next_image++].reset();
                continue;
            }
            if (!seq.encoded) {
                // One event pair per sequence. Read it at the prompt fence, or before
                // another chunk with a new image needs to use the same pair.
                if (!started) {
                    if (seq.timed) {
                        CUDA_CHECK(wait_stream(stream));
                        seq.prior_vision_ms += seq.vision_timer->elapsed_ms();
                    }
                    seq.vision_timer->start();
                    started = true;
                }
                encode_image(seq, item);
                seq.encoded = true;
            }
            std::size_t offset = 0;
            for (auto span : item.token_spans) {
                auto start = std::max(from, span.begin),
                     end   = std::min(until, span.begin + span.count);
                if (start < end) {
                    auto* embeddings =
                        static_cast<B*>(seq.image.p) + (offset + start - span.begin) * hidden;
                    kernels::overlay<G>(residual + (start - from) * 3 * hidden, embeddings,
                                     int(end - start), stream);
                    injected = true;
                }
                offset += span.count;
            }
            const auto last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            seq.payloads[seq.next_image++].reset();
            seq.encoded = false;
        }
        if (started) {
            seq.vision_timer->record_stop();
            seq.timed = true;
        }
        return injected;
    }

    // `at`: the device cell with the rows' first position, one a part; `limit`: the longest context
    // after them.
    void mixer(const Layer& l, Parts parts, const B* x, B* y, B* tmp, int n, const int* at,
               int limit) {
        // Each sequence's rows advance its own state. One sequence's are the call's n, which may be
        // a chunk of its part.
        const auto each = [&](auto&& advance) {
            if (parts.size() == 1) { return advance(parts.front(), 0, n, at); }
            for (std::size_t i = 0; i < parts.size(); ++i) {
                advance(parts[i], parts[i].first, parts[i].n, at + i);
            }
        };
        std::array<kernels::Projection, kernels::projection_parts> matrices;
        int count    = 0;
        auto project = [&](const Matrix& w, int dim) {
            B* out = tmp;
            tmp += (dim * n + 15) / 16 * 16; // the kernels load 16 bytes at once
            matrices[count++] = {w, out, dim, false};
            return out;
        };
        const auto run_projections = [&] {
            linears(std::span(std::as_const(matrices)).first(count), x, hidden, n);
        };
        if (l.kind == 'M') {
            kernels::Delta d{project(l.q, gdp_q),
                             project(l.k, gdp_k),
                             project(l.v, gdp_v),
                             project(l.beta, gdp_beta),
                             project(l.decay, heads),
                             project(l.gate, gdp_out),
                             tmp};
            run_projections();
            read_ahead({{l.out, hidden, gdp_out}, {l.up, width}, {l.down, hidden, width}});
            each([&](const Part& part, int row, int m, const int*) {
                auto* state = reinterpret_cast<float*>(
                    static_cast<std::byte*>(part.sequence->recurrence.p) + l.state * state_stride);
                auto* conv = reinterpret_cast<B*>(state + kernels::state_values<G>);
                kernels::Trail kept;
                if (part.trail.p) {
                    kept = {part.trail.p + l.state * state_stride, part.trail.stride};
                }
                const kernels::Delta rows{
                    d.q + row * gdp_q,     d.k + row * gdp_k,       d.v + row * gdp_v,
                    d.beta + row * gdp_beta, d.decay + row * heads, d.gate + row * gdp_out,
                    d.out + row * gdp_out};
                kernels::delta<G>(l, rows, conv, state, d.out + n * heads * value, m, kept, stream);
            });
            linear(l.out, d.out, y, hidden, gdp_out, n);
            return;
        }
        kernels::Attention a{};
        a.form             = form(l.state);
        a.round_kv         = !model.mtp || &l != &model.mtp->layer;
        const bool indexed = options.max_context > index_top,
                   selects = indexed && limit > index_top;
        a.q                = project(l.q, attention_width);
        a.k                = project(l.k, 256);
        a.v                = project(l.v, 256);
        if (indexed) { a.idx_k = project(l.idx_k, 128); }
        if (selects) { a.idx_weight = project(l.idx_w, G::index_heads); }
        run_projections();
        read_ahead({{l.out, hidden, attention_width}, {l.up, width}, {l.down, hidden, width}});
        if (indexed) {
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        if (selects) {
            kernels::norm(x, l.idx_norm, l.idx_bias, y, hidden, n, stream);
            a.idx_q = tmp;
            tmp += index_q * n;
            linear(l.idx_q, y, a.idx_q, index_q, hidden, n);
        }
        a.out    = tmp;
        a.scores = static_cast<unsigned*>(scores.p);
        a.top    = static_cast<int*>(top.p);
        tmp += attention_width * n;
        // The partial results of a few tokens; a wide call leaves none.
        auto* results =
            reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tmp) + 15) / 16 * 16);
        each([&](const Part& part, int row, int m, const int* at) {
            kernels::Attention rows = a;
            if (host_kv) { rows.host_cache = host_layer_cache(*part.sequence, l.state); }
            rows.q += row * attention_width, rows.k += row * 256, rows.v += row * 256,
            rows.out += row * attention_width;
            if (indexed) { rows.idx_k += row * 128; }
            if (selects) { rows.idx_weight += row * G::index_heads, rows.idx_q += row * index_q; }
            if (a.form == KvForm::Index) {
                const kernels::SealedLists lists{
                    static_cast<int*>(top.p), static_cast<unsigned char*>(masks.p),
                    static_cast<int*>(counts.p), static_cast<int*>(list_positions.p)};
                kernels::attend_sealed<G>(rows, layer_cache(*part.sequence, l.state),
                                          sealed_view(*part.sequence, l.state, m), at, limit,
                                          index_rows, lists, *sealed_space, m, stream);
            } else {
                kernels::attend<G>(rows, layer_cache(*part.sequence, l.state), at, limit,
                                   index_rows, results, m, stream);
            }
        });
        linear(l.out, a.out, y, hidden, attention_width, n);
    }

    // The formats of each bank's w1 and w2, where some layer's take the GGUF kernels.
    std::vector<CpuExperts::Formats> bank_formats() const {
        std::vector<CpuExperts::Formats> formats;
        if (!model.gguf_experts) { return formats; }
        formats.resize(std::size_t(model.routed));
        const auto add = [&](const Layer& l) {
            if (l.bank >= 0) { formats[std::size_t(l.bank)] = {l.up_format, l.down_format}; }
        };
        for (const Layer& l : model.layers) { add(l); }
        if (model.mtp) { add(model.mtp->layer); }
        return formats;
    }

    // The experts' workspace for n tokens (kernels::expert_products, kernels::gguf_experts).
    std::size_t grouping_bytes(int n, int per_token) const {
        return std::max({kernels::expert_workspace_bytes<G>(n, per_token),
                         model.gguf_experts ? kernels::gguf_workspace_bytes<G>(n, per_token)
                                            : std::size_t{0},
                         model.stq ? kernels::stq_workspace_bytes<G>(n, per_token)
                                   : std::size_t{0}});
    }

    [[nodiscard]] int held_experts(std::size_t r) const {
        return model.owners.empty() ? experts : int(model.ends[r + 1] - model.ends[r]);
    }

    // The GGUF kernels reach every expert through a table of addresses: w1's of a bank, two unused
    // lists, then w2's.
    void list_residents() {
        if (!model.gguf_experts || !model.banks.empty()) { return; }
        const std::size_t ranks = model.owners.empty() ? 1 : model.owners.front().size();
        resident_tables.resize(ranks);
        for (std::size_t r = 0; r < ranks; ++r) {
            const std::size_t count = std::size_t(held_experts(r));
            std::vector<const void*> table(std::size_t(model.routed) * 4 * count, nullptr);
            const auto list = [&](const Layer& l) {
                if (!l.gguf()) { return; }
                const auto stride = [](QType format, int rows, int k) {
                    const auto shape = gguf_block_shape(format);
                    return std::int64_t(rows) * (k / shape.elements) * shape.bytes;
                };
                const void* w1 = l.w1;
                const void* w2 = l.w2;
                if (!model.owners.empty()) {
                    const auto& piece = model.pieces[r][std::size_t(l.bank)];
                    w1 = piece.w1, w2 = piece.w2;
                }
                const auto up     = stride(l.up_format, width, latent),
                           down   = stride(l.down_format, latent, width);
                const void** bank = table.data() + std::size_t(l.bank) * 4 * count;
                for (std::size_t e = 0; e < count; ++e) {
                    bank[e] = static_cast<const std::byte*>(w1) + std::int64_t(e) * up;
                    bank[3 * count + e] =
                        static_cast<const std::byte*>(w2) + std::int64_t(e) * down;
                }
            };
            for (const Layer& l : model.layers) {
                if (l.bank >= 0) { list(l); }
            }
            if (model.mtp) { list(model.mtp->layer); }
            RankBinding bind(device, r);
            resident_tables[r] = DeviceBuffer(table.size() * sizeof(void*));
            resident_tables[r].copy_from_host(table.data(), resident_tables[r].bytes);
        }
    }

    // The table of a bank whose experts device rank r keeps whole; null for kernels::Layer's own
    // MXFP4 rows, which the kernels of experts.cu number from w1 and w2.
    const void* const* resident(const Layer& l, std::size_t r) const {
        if (!l.gguf()) { return nullptr; }
        return static_cast<const void* const*>(resident_tables[r].p) +
               std::size_t(l.bank) * 4 * std::size_t(held_experts(r));
    }

    // A call whose pairs run one by one, in two stages around the transfer of missing experts.
    bool narrow(int n) const { return n * routes < kernels::grouped_pairs; }

    // The most tokens of a call that leaves a share of its missing experts to the CPU.
    static constexpr int kSharedTokens = 64;

    // The longest prompt step that runs as two of them, the rest first. With 29% of the experts in
    // the cache of an RTX 3090 on PCIe 4.0 x16 a prompt of 128 tokens took 340 ms in two calls
    // against 716 in one; with 45% on an RTX PRO 4500 Blackwell on PCIe 5.0 x16 it took 243 against
    // 282, but one of 192 took 379 in three against 332.
    static constexpr std::size_t kSharedPrompt = 128;

    // A call in the two stages of a narrow one, a wider one narrow_tokens() tokens a launch: a
    // short prompt or the verifications of several requests then bring only the experts they route
    // to, less the CPU's share, instead of whole blocks.
    bool staged(int n) const { return narrow(n) || (n <= kSharedTokens && shares_misses()); }

    int narrow_tokens() const { return (kernels::grouped_pairs - 1) / routes; }

    // Whether CPU threads compute experts from host memory and a device's cache holds less than
    // half of those its delivery serves. With more of them cached, or with disk experts, whose
    // reads take the time, such calls were no faster after a cached history.
    bool shares_misses() const {
        if (!cpu_experts || model.expert_residency() != ExpertResidency::Host) { return false; }
        const auto lacks = [&](const ExpertDelivery& from, std::size_t held) {
            return 2 * std::size_t(from.memory().cache_slots) < held * model.banks.size();
        };
        if (peers.empty()) { return lacks(*delivery, std::size_t(experts)); }
        for (std::size_t r = 0; r < peers.size(); ++r) {
            const auto& from = r == 0 ? delivery : peers[r].delivery;
            if (from && lacks(*from, std::size_t(ranges[r].second - ranges[r].first))) {
                return true;
            }
        }
        return false;
    }

    void route(const Layer& l, const B* in, B* down, int n) {
        auto* ids  = static_cast<int*>(indices.p);
        auto* gate = static_cast<float*>(router.p);
        linears(std::array<kernels::Projection, 2>{{{l.router, gate, experts, true},
                                                    {l.compress, down, latent, false}}},
                in, hidden, n);
        const bool biased = delivery && options.expert_route_bias != 0.0F &&
                            (!prompting || options.expert_route_bias_prompts);
        kernels::route<G>(gate, l.bias, ids, static_cast<float*>(weights.p), n, routes, stream,
                       biased ? delivery->route_bias(std::size_t(l.bank), options.expert_route_bias)
                              : ExpertRouteBias{});
        if (place.p) {
            kernels::map_ids(ids, static_cast<const int*>(place.p) + std::size_t(l.bank) * experts,
                             n * routes, stream);
        }
        const int* held = ids;
        if (!ranges.empty()) {
            send_experts(l, down, ids, n);
            held = static_cast<int*>(local.p);
            ops::gguf::moe_local_experts(ids, n * routes, 0, int(ranges[0].second),
                                         static_cast<int*>(local.p), stream);
        }
        if (delivery) {
            const ExpertDelivery::Input input{down, CpuExperts::input_bytes(latent, n)};
            call = delivery->begin(l.bank, held, n * routes, stream,
                                   cpu_experts && staged(n)
                                       ? std::span(&input, 1)
                                       : std::span<const ExpertDelivery::Input>());
        }
    }

    // Before a graph launch (ExpertDelivery::settle).
    void settle_experts() {
        if (delivery) { delivery->settle(); }
        for (auto& peer : peers) {
            if (peer.delivery) { peer.delivery->settle(); }
        }
    }

    // The product rows of a call's pairs whose experts `from` holds (`count` of them, which `ids`
    // number): a staged call's in two stages around the transfer of the missing experts.
    void held_products(const Layer& l, ExpertDelivery& from, const ExpertDelivery::Call& c,
                              int count, const int* ids, const B* x, B* intermediate, B* products,
                              void* workspace, int n, cudaStream_t on) {
        const auto table = from.tables(l.bank);
        if (staged(n)) {
            const auto stage = [&](const int* which) {
                for (int first = 0; first < n; first += narrow_tokens()) {
                    const int tokens        = std::min(narrow_tokens(), n - first);
                    const std::int64_t pair = std::int64_t(first) * routes;
                    const auto run          = [&](auto&& experts_of, auto... space) {
                        experts_of(l, table, count, which + pair, x + std::int64_t(first) * latent,
                                   intermediate + pair * width, products + pair * latent, space...,
                                   tokens, routes, on);
                    };
                    if (l.gguf()) {
                        run(kernels::gguf_experts<G>, workspace);
                    } else {
                        run(kernels::narrow_experts<G>, workspace);
                    }
                }
            };
            stage(c.cached_ids);
            from.await(on);
            stage(c.missing_ids);
        } else {
            from.await(on);
            kernels::expert_products<G>(l, table, count, ids, x, intermediate, products, workspace,
                                        n, routes, on, fast_experts);
        }
    }

    // Rank 0's half of a call's exchange (routed_experts() collects it): the call's latent rows
    // and routes go to every other device, which computes the rows of its experts' pairs on its
    // own stream and replies with them.
    void send_experts(const Layer& l, const B* down, const int* ids, int n) {
        const std::size_t pairs = std::size_t(n) * routes, rows = n * latent * sizeof(B);
        auto* in                = static_cast<std::byte*>(pack.p);
        CUDA_CHECK(cudaMemcpyAsync(in, down, rows, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(in + rows, ids, pairs * sizeof(int), cudaMemcpyDeviceToDevice,
                                   stream));
        const std::size_t bytes = input_bytes(n);
        const std::size_t slot  = exchange->send(pack.p, bytes, stream);
        for (std::size_t r = 1; r < peers.size(); ++r) {
            RankBinding bind(device, r);
            Peer& peer  = peers[r];
            auto* input = static_cast<std::byte*>(exchange->receive(r, bytes, slot, peer.stream));
            auto* mine  = peer.ids();
            const auto [first, last] = ranges[r];
            ops::gguf::moe_local_experts(reinterpret_cast<const int*>(input + rows), int(pairs),
                                         int(first), int(last), mine, peer.stream);
            if (!peer.delivery) {
                // Its piece of the banks on its own device.
                Layer piece = l;
                piece.w1    = model.pieces[r][std::size_t(l.bank)].w1;
                piece.w2    = model.pieces[r][std::size_t(l.bank)].w2;
                kernels::expert_products<G>(piece, resident(l, r), int(last - first), mine,
                                            reinterpret_cast<const B*>(input), peer.products(),
                                            static_cast<B*>(exchange->part(r)), peer.grouping(), n,
                                            routes, peer.stream, fast_experts);
                exchange->reply(r, pairs * latent * sizeof(B), slot, peer.stream);
                continue;
            }
            // A narrow call's input reaches the CPU's share of its misses, whose rows join the
            // part before the reply (the other devices' pairs' rows there are not read).
            const ExpertDelivery::Input in{input, CpuExperts::input_bytes(latent, n)};
            const auto c = peer.delivery->begin(l.bank, mine, std::uint32_t(pairs), peer.stream,
                                                peer.cpu && staged(n)
                                                    ? std::span(&in, 1)
                                                    : std::span<const ExpertDelivery::Input>());
            held_products(l, *peer.delivery, c, int(last - first), mine,
                          reinterpret_cast<const B*>(input), peer.products(),
                          static_cast<B*>(exchange->part(r)), peer.grouping(), n, peer.stream);
            if (c.cpu) {
                kernels::take_rows<G>(c.products, static_cast<B*>(exchange->part(r)), c.cached_ids,
                                      c.missing_ids, c.cpu, n, routes, peer.stream);
            }
            exchange->reply(r, pairs * latent * sizeof(B), slot, peer.stream);
        }
    }

    void feed_forward(const Layer& l, const B* x, B* y, B* tmp, int n) {
        const int dim       = l.kind == '-' ? G::mlp : width;
        const auto multiply = [&](const B* in, B* middle, B* out) {
            linear(l.up, in, middle, dim, hidden, n);
            kernels::activate(middle, n * dim, stream);
            linear(l.down, middle, out, hidden, dim, n);
            return out;
        };
        if (l.up.rank) {
            on_holder(l.up.rank, x, y, n, hidden,
                      [&](B* rows, B* middle) { return multiply(rows, middle, rows); });
        } else {
            multiply(x, tmp, y);
        }
    }

    // The logits of n normed rows.
    void project_head(const B* x, B* out, int n) {
        if (model.head.rank) {
            on_holder(model.head.rank, x, out, n, vocab, [&](B* rows, B* middle) {
                linear(model.head, rows, middle, vocab, hidden, n);
                return middle;
            });
        } else {
            linear(model.head, x, out, vocab, hidden, n);
        }
    }

    // A product of n rows by matrices that device `rank` holds: the rows of `x` go there,
    // `multiply` runs with that device current and its Products in place of the first device's,
    // from the rows and a buffer to where it returns, and the result's rows of `values` come to
    // `out`. The words that the first device keeps for a span, and --fast-prefill's integer
    // products, stay out of it.
    template <class Multiply>
    void on_holder(int rank, const B* x, B* out, int n, int values, Multiply&& multiply) {
        Holder& holder         = holders.at(std::size_t(rank));
        const std::size_t slot = std::exchange(holder.slot, 1 - holder.slot);
        const std::size_t in   = std::size_t(n) * hidden * sizeof(B),
                          back = std::size_t(n) * values * sizeof(B);
        holder.down->send(x, in, slot, stream);
        {
            RankBinding bind(device, std::size_t(rank));

            struct Turn {
                Core& core;
                Holder& holder;
                const bool keeps, integers;

                Turn(Core& c, Holder& h)
                    : core(c), holder(h), keeps(std::exchange(c.keeps_decoded, false)),
                      integers(std::exchange(c.integer_layers, false)) {
                    std::swap(static_cast<Products&>(core), *holder.products);
                }

                ~Turn() {
                    std::swap(static_cast<Products&>(core), *holder.products);
                    core.keeps_decoded  = keeps;
                    core.integer_layers = integers;
                }
            } turn(*this, holder);

            auto* rows = static_cast<B*>(holder.rows.p);
            holder.down->recv(rows, in, slot, stream);
            const B* result = multiply(rows, static_cast<B*>(holder.middle.p));
            holder.up->send(result, back, slot, stream);
        }
        holder.up->recv(out, back, slot, stream);
    }

    // What each device needs for the matrices it holds, before the experts' caches take the rest.
    // Its products join the stream of its experts once that exists.
    void make_holders() {
        const std::size_t n = options.prefill_chunk;
        for (std::size_t r = 1; r < device.size(); ++r) {
            std::int64_t coded = 0;
            std::size_t middle = 0, back = 0;
            const auto count = [&](const Matrix& w, std::int64_t words) {
                if (w.encoded()) { coded = std::max(coded, words); }
            };
            const auto layer = [&](const Layer& l) {
                if (!l.up || l.up.rank != int(r)) { return; }
                count(l.up, l.up.values);
                count(l.down, l.down.values);
                middle = std::max(middle, n * std::size_t(l.kind == '-' ? G::mlp : width));
                back   = std::max(back, n * hidden);
            };
            for (const Layer& l : model.layers) { layer(l); }
            if (model.mtp) { layer(model.mtp->layer); }
            if (model.head.rank == int(r)) {
                count(model.head, std::int64_t(kHeadRows) * hidden);
                middle = std::max(middle, std::size_t(Executor::kMaxLogitRows) * vocab);
                back   = std::max(back, std::size_t(Executor::kMaxLogitRows) * vocab);
            }
            if (!middle) { continue; }
            holders.resize(device.size());
            Holder& holder       = holders[r];
            const std::size_t in = std::max<std::size_t>(n, Executor::kMaxLogitRows) * hidden;
            holder.down          = std::make_unique<StageLink>(
                device, 0, r, StageLinkOptions{.slot_bytes = in * sizeof(B)});
            holder.up = std::make_unique<StageLink>(
                device, r, 0, StageLinkOptions{.slot_bytes = back * sizeof(B)});
            RankBinding bind(device, r);
            Products& p        = holder.products.emplace(device.rank(r).stream, device.rank(r));
            p.handle_workspace = DeviceBuffer(8U << 20);
            if (!p.tensor_cores) {
                p.products32 = DeviceBuffer(kernels::product_space * sizeof(float));
            }
            if (coded) { p.words = DeviceBuffer(std::size_t(coded) * sizeof(B)); }
            if (const auto space = block_workspace(std::numeric_limits<int>::max(), int(r))) {
                p.block_space = std::make_unique<WorkspaceArena>(space);
            }
            holder.rows   = DeviceBuffer(in * sizeof(B));
            holder.middle = DeviceBuffer(middle * sizeof(B));
        }
    }

    // Device bytes of make_holders() on `rank`.
    std::size_t holder_bytes(std::size_t rank) const {
        if (rank >= holders.size() || !holders[rank].products) { return 0; }
        const Holder& h   = holders[rank];
        const Products& p = *h.products;
        return h.rows.bytes + h.middle.bytes + p.handle_workspace.bytes + p.products32.bytes +
               p.words.bytes + (p.block_space ? p.block_space->capacity() : 0);
    }

    // The routed experts after route(): `sum` takes their latent sum.
    void routed_experts(const Layer& l, const B* down, B* sum, B* routed, B* tmp, int n) {
        const auto* share = static_cast<const float*>(weights.p);
        const auto* ids   = static_cast<const int*>(indices.p);
        B* products       = tmp + n * routes * width;
        if (!delivery && ranges.empty()) {
            kernels::moe<G>(l, resident(l, 0), ids, share, down, tmp, products, sum, routing.p, n,
                            routes, stream, fast_experts);
        } else {
            if (!delivery) {
                // Rank 0's piece of the banks (the layer's own w1 and w2).
                kernels::expert_products<G>(l, resident(l, 0), int(ranges[0].second),
                                            static_cast<const int*>(local.p), down, tmp, products,
                                            routing.p, n, routes, stream, fast_experts);
            } else {
                // A narrow call's experts at hand run while the others arrive or the CPU computes
                // them.
                held_products(l, *delivery, call, ranges.empty() ? experts : int(ranges[0].second),
                              ranges.empty() ? ids : static_cast<const int*>(local.p), down, tmp,
                              products, routing.p, n, stream);
            }
            if (call.cpu && delivery) {
                kernels::take_rows<G>(call.products, products, call.cached_ids, call.missing_ids,
                                      call.cpu, n, routes, stream);
            }
            if (!ranges.empty()) {
                const auto parts = exchange->collect(stream);
                for (std::size_t r = 1; r < peers.size(); ++r) {
                    kernels::gather_rows<G>(static_cast<const B*>(parts[r - 1]), products, ids,
                                            int(ranges[r].first), int(ranges[r].second), n, routes,
                                            stream);
                }
            }
            kernels::combine<G>(l, products, share, sum, n, routes, stream);
        }
        linear(l.expand, sum, routed, hidden, latent, n);
    }

    // The routed branch of a narrow call, from its input `routed`: on the side stream, beside the
    // layer's mixer and shared MLP, until join(). Both read the layer's input and neither reads the
    // other. Its buffers lie at the end of `scratch`, past what the others take of a narrow call.
    void fork_experts(const Layer& l, B* routed, int n) {
        B* end  = static_cast<B*>(scratch.p) + scratch.bytes / sizeof(B) / 16 * 16;
        B* tmp  = end - n * routes * (width + latent);
        B* sum  = tmp - n * latent;
        B* down = sum - n * latent;
        CUDA_CHECK(cudaEventRecord(forked.event, stream));
        CUDA_CHECK(ninfer::wait_for_stream_event(side.stream, forked.event));
        std::swap(stream, side.stream);
        std::swap(block_space, side.block_space);
        route(l, routed, down, n);
        routed_experts(l, down, sum, routed, tmp, n);
        std::swap(block_space, side.block_space);
        std::swap(stream, side.stream);
    }

    void join_experts() {
        CUDA_CHECK(cudaEventRecord(joined.event, side.stream));
        CUDA_CHECK(ninfer::wait_for_stream_event(stream, joined.event));
    }

    // Their projections must not take cuBLAS, whose handle runs on one stream.
    bool forks(int n) const { return side.stream && n <= kernels::projection_tokens; }

    // Where the kernels read the embeddings of the tokens `ids`: the numbers and the table of their
    // rows, or, with a table in ggml blocks, no numbers and its n rows decoded into `rows`.
    std::pair<const int*, Weight> embedded(const int* ids, int n, B* rows) {
        if (!model.table) { return {ids, model.embedding}; }
        ops::detail::table_rows(*model.table, ids, n, rows, hidden, stream);
        return {nullptr, rows};
    }

    // Only the MTP block's keys, values and index keys survive a target pass.
    // The target token at p pairs with the previous hidden state in cell p-1.
    // Sequence i of `parts`, whose first position is in cell at[i], has its rows after sequence
    // i-1's.
    void advance_draft(Parts parts, const int* ids, const int* at, B* current, B* tmp, int n,
                       bool image) {
        auto& d = *model.mtp;
        auto& l = d.layer;
        kernels::Sequences sequences;
        sequences.count = int(parts.size());
        for (std::size_t i = 0; i < parts.size(); ++i) {
            sequences.cache[i]    = layer_cache(*parts[i].sequence, l.state);
            sequences.position[i] = at + i;
            sequences.prior[i]    = last_hidden(*parts[i].sequence);
            sequences.first[i]    = parts[i].first;
            sequences.host_cache[i] = host_kv ? host_layer_cache(*parts[i].sequence, l.state)
                                               : nullptr;
        }
        B* projected = tmp + 2 * n * hidden;
        const auto [at_row, rows] =
            image ? std::pair{static_cast<const int*>(nullptr), Weight(image_input.p)}
                  : embedded(ids, n, projected);
        kernels::draft_input<G>(at_row, rows, sequences, current, d.norm_e, d.norm_h, tmp, n,
                                stream);
        kernels::draft_prior<G>(sequences, current, n, stream);
        linear(d.linear, tmp, projected, hidden, 2 * hidden, n);
        kernels::residual_norm<G>(projected, nullptr, nullptr, l.mixer.norm, nullptr, tmp, n, stream);
        kernels::Attention a{};
        a.form     = KvForm::Bf16;
        a.round_kv = false;
        a.k        = projected;
        a.v      = a.k + n * 256;
        linear(l.k, tmp, a.k, 256, hidden, n);
        linear(l.v, tmp, a.v, 256, hidden, n);
        if (options.max_context > index_top) {
            a.idx_k = a.v + n * 256;
            linear(l.idx_k, tmp, a.idx_k, 128, hidden, n);
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        kernels::draft_cache<G>(a, sequences, n, stream);
    }

    // The sequences that draft together, a row each.
    std::uint32_t draft_rows() const {
        return std::min(options.sequences, std::uint32_t(kernels::projection_tokens));
    }

    // Draft step j of the sequences of `parts`, a row each, whose positions, tokens and
    // probabilities are in row j of their cells; `limit` is the longest context after it.
    void draft_step(Parts parts, int j, int limit) {
        const int n               = int(parts.size());
        const auto& d   = *model.mtp;
        const auto& l   = d.layer;
        B* x            = static_cast<B*>(scratch.p);
        B* y                      = x + n * hidden;
        B* routed                 = y + n * hidden;
        B* sum                    = routed + n * hidden;
        B* down                   = sum + n * hidden;
        B* tmp                    = down + n * latent;
        const int* at             = static_cast<int*>(position.p) + j * n;
        auto* ids                 = static_cast<int*>(draft_ids.p) + j * n;
        auto* state     = static_cast<B*>(draft_state.p);
        const auto [number, rows] = embedded(ids, n, sum);
        kernels::Sequences sequences;
        sequences.count = n;
        for (int i = 0; i < n; ++i) {
            sequences.first[i] = i;
            sequences.prior[i] = j ? state + i * hidden : last_hidden(*parts[i].sequence);
        }
        kernels::draft_input<G>(number, rows, sequences, nullptr, d.norm_e, d.norm_h, tmp, n,
                                stream);
        linear(d.linear, tmp, sum, hidden, 2 * hidden, n);
        const bool forked = forks(n);
        const auto routes = [&] {
            if (forked) {
                fork_experts(l, routed, n);
            } else {
                route(l, routed, down, n);
            }
        };
        // Nano's routed experts take the block's normed input (its shortcut), Flash's the FFN's.
        if constexpr (G::mtp_shortcut) {
            kernels::residual_norm<G>(sum, nullptr, nullptr, l.pre_norm, nullptr, routed, n,
                                      stream);
            routes();
        }
        kernels::residual_norm<G>(sum, nullptr, nullptr, l.mixer.norm, nullptr, x, n, stream);
        mixer(l, parts, x, y, tmp, n, at, limit);
        kernels::residual_norm<G>(sum, y, nullptr, l.ffn.norm, sum, x, n, stream);
        if constexpr (!G::mtp_shortcut) {
            CUDA_CHECK(cudaMemcpyAsync(routed, x, n * hidden * sizeof(B), cudaMemcpyDeviceToDevice,
                                       stream));
            routes();
        }
        feed_forward(l, x, y, tmp, n);
        if (forked) {
            join_experts();
        } else {
            routed_experts(l, down, x, routed, tmp, n);
        }
        kernels::residual_norm<G>(sum, y, routed, d.norm, nullptr, state, n, stream);
        Tensor head(logits.p, DType::BF16, {vocab, n});
        if (d.head) {
            auto scope = head_space->scope();
            ops::linear(Tensor(state, DType::BF16, {hidden, n}), *d.head, head,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
        } else {
            project_head(state, static_cast<B*>(logits.p), n);
        }
        Tensor token(ids + n, DType::I32, {n}),
            logprob(static_cast<float*>(draft_probs.p) + j * n, DType::FP32, {n});
        auto scope = head_space->scope();
        ops::argmax_logprobs(head, nullptr, vocab, token, logprob, *head_space, stream);
    }

    // Executor::draft() for up to draft_rows() sequences.
    void propose(Indices slots, Tokens anchors, int steps, int* result, float* confidence,
                 float floor, bool joint) {
        const int n = int(slots.size());
        std::array<Part, kernels::projection_tokens> parts;
        std::vector<int> at(std::size_t(steps) * n);
        int longest = 0;
        for (int i = 0; i < n; ++i) {
            auto& seq = sequences.at(slots[i]);
            back(seq, seq.position + std::uint32_t(steps));
            parts[i] = {&seq, i, 1, {}};
            longest  = std::max(longest, int(seq.position));
            for (int j = 0; j < steps; ++j) { at[j * n + i] = int(seq.position) - 1 + j; }
        }
        auto* ids = static_cast<int*>(draft_ids.p);
        CUDA_CHECK(cudaMemcpyAsync(ids, anchors.data(), n * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), at.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
        std::fill_n(result, at.size(), 0);
        std::fill_n(confidence, at.size(), 0.0F);
        auto* token = static_cast<int*>(drafted->data());
        auto* log   = static_cast<float*>(drafted->data()) + at.size();
        std::vector<float> chance(std::size_t(n), 1.0F);
        std::vector<bool> open(std::size_t(n), true);
        int read = 0; // steps whose drafts are on the host
        for (int j = 0; j < steps; ++j) {
            if (n == 1 && slots[0] < graphs.size() &&
                std::size_t(j) < graphs[slots[0]].draft.size()) {
                settle_experts();
                graphs[slots[0]].draft[j].launch(stream);
            } else {
                draft_step(Parts(parts).first(n), j, longest + j);
            }
            if (floor <= 0 && j + 1 < steps) { continue; }
            // A copy to pageable memory waits for the stream inside the driver, with the driver's
            // lock: the expert service, whose copies the graphs wait for, could then create no
            // event.
            const std::size_t first = std::size_t(read) * n, count = std::size_t(j + 1 - read) * n;
            CUDA_CHECK(cudaMemcpyAsync(token + first, ids + n + first, sizeof(int) * count,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(log + first, static_cast<float*>(draft_probs.p) + first,
                                       sizeof(float) * count, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(wait_stream(stream));
            for (; read <= j; ++read) {
                for (int i = 0; i < n; ++i) {
                    const float p                = std::exp(log[read * n + i]);
                    result[i * steps + read]     = token[read * n + i];
                    confidence[i * steps + read] = p;
                    chance[i]                    = joint ? chance[i] * p : p;
                    open[i]                      = open[i] && chance[i] > floor;
                }
            }
            if (floor > 0 && std::ranges::find(open, true) == open.end()) { break; }
        }
    }

    // The LoRA scales of a call whose rows come in chunks of up to `chunk` (Parts), each site's
    // directions to be set by run(): none when no sequence of the call runs a nonzero scale, so
    // that the call is the one without --lora. A call of several sequences (together()) holds
    // projection_tokens rows at most.
    std::optional<kernels::Directions> directions(Parts parts, int chunk) {
        if (!lora_edits || std::none_of(parts.begin(), parts.end(), [](const Part& p) {
                return p.sequence->steered;
            })) {
            return std::nullopt;
        }
        kernels::Directions d;
        d.unit     = static_cast<const float*>(lora_units.p);
        d.factor   = static_cast<const float*>(lora_factors.p);
        d.owner    = static_cast<const std::int32_t*>(lora_owners.p);
        d.scales   = static_cast<const float*>(lora_scales.p);
        d.adapters = int(lora_edits->adapters);
        if (parts.size() == 1) { // every row of a chunk is the sequence's
            d.rows = static_cast<const std::int32_t*>(lora_sequences.p) +
                     (parts.front().sequence - sequences.data());
            d.row_width = chunk;
            return d;
        }
        std::array<std::int32_t, kernels::projection_tokens> rows{};
        int n = 0;
        for (const Part& p : parts) {
            for (int i = 0; i < p.n; ++i) {
                rows.at(std::size_t(p.first + i)) = std::int32_t(p.sequence - sequences.data());
            }
            n = std::max(n, p.first + p.n);
        }
        CUDA_CHECK(cudaMemcpyAsync(lora_rows.p, rows.data(), n * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        d.rows = static_cast<const std::int32_t*>(lora_rows.p);
        return d;
    }

    // `n` tokens that end at position `limit`; the last `rows` of them leave logits from `first`.
    // Images arrive one chunk at a time (inject()).
    bool run(Parts parts, int n, int limit, int rows, int first,
             const float* input = nullptr, bool embed = true, bool head = true,
             bool layers = true, bool image_ready = false) {
        const int chunk = std::min(n, int(options.prefill_chunk));
        const float* selected = input ? input
                                      : (span_rows ? span_rows : static_cast<float*>(streams.p));
        auto* residual = const_cast<float*>(selected);
        auto* ids       = static_cast<int*>(tokens.p);
        auto* at        = static_cast<int*>(position.p);
        auto* x         = prompt_scratch ? prompt_scratch : static_cast<B*>(scratch.p);
        B* y            = x + chunk * hidden;
        B* routed       = y + chunk * hidden;
        B* down         = routed + chunk * hidden;
        B* tmp          = down + chunk * latent;
        if (embed) {
            for (int from = 0; from < n; from += model.table ? chunk : n) {
                const int count         = model.table ? std::min(chunk, n - from) : n;
                const auto [token, row] = embedded(ids + from, count, x);
                kernels::embed<G>(token, row, residual + std::int64_t(from) * 3 * hidden, count,
                                  stream);
            }
        }
        const bool image = embed
                               ? (model.vision && parts.size() == 1 && n == chunk &&
                                  inject(*parts.front().sequence, n, residual))
                               : image_ready;
        if (embed && image && model.mtp) {
            kernels::save_embeddings<G>(residual, static_cast<B*>(image_input.p), n, stream);
        }
        const bool forked   = forks(n);
        const auto steering = directions(parts, chunk);
        // The pending write's directions: its site's, where the call runs a nonzero scale.
        kernels::Directions edit;
        const auto edited = [&](const Layer& l, int write) -> const kernels::Directions* {
            if (!steering) { return nullptr; }
            const LoraSite& site =
                lora_edits->sites[std::size_t(&l - model.layers.data())][std::size_t(write)];
            if (site.count == 0) { return nullptr; }
            edit        = *steering;
            edit.unit   = steering->unit + std::size_t(site.first) * hidden;
            edit.factor = steering->factor + site.first;
            edit.owner  = steering->owner + site.first;
            edit.count  = int(site.count);
            edit.routed = site.routed;
            return &edit;
        };
        // Beside the forked experts a verification's kernels leave the memory nothing to read ahead
        // with: two drafts on an RTX PRO 6000 ran 202 tok/s with it and 206 without.
        reads_ahead      = ahead && n <= (forked ? 1 : ahead->columns());
        // A layer's last write waits for the next layer's reads and runs in their kernel, when the
        // call takes the layers in one chunk; a chunked call writes at each layer's end.
        const bool carries     = n == chunk;
        kernels::Write pending = {};
        const auto connect     = [&](float* residual, std::initializer_list<kernels::Read> reads,
                                 int n) {
            kernels::connect<G>(residual, pending, reads, n, stream);
            pending = {};
        };
        const auto layer = [&](const Layer& l, float* residual, const int* at, int n, int limit) {
            if (l.kind == 'M') {
                read_ahead({{l.q, gdp_q}, {l.k, gdp_k}, {l.v, gdp_v}, {l.gate, gdp_out}});
            } else if (l.kind != '-') {
                read_ahead({{l.q, attention_width}, {l.k, 256}, {l.v, 256}});
            }
            const kernels::Read mixer_input{l.mixer.read, l.mixer.norm, x},
                ffn_input{l.ffn.read, l.ffn.norm, x};
            if (l.bank >= 0) {
                // The experts' and the next block's readers see the same residual; neither the
                // routing nor the forked experts touch x. Overlap the expert transfer with the
                // mixer and the shared MLP.
                connect(residual, {{l.shortcut, l.pre_norm, routed}, l.kind != '-' ? mixer_input : ffn_input},
                        n);
                if (forked) {
                    fork_experts(l, routed, n);
                } else {
                    route(l, routed, down, n);
                }
            } else {
                connect(residual, {l.kind != '-' ? mixer_input : ffn_input}, n);
            }
            if (l.kind != '-') {
                mixer(l, parts, x, y, tmp, n, at, limit);
                pending = {&l.mixer, y, nullptr, edited(l, 0)};
                if (l.bank >= 0) { connect(residual, {ffn_input}, n); }
            }
            if (l.kind == '-' || l.bank >= 0) {
                feed_forward(l, x, y, tmp, n);
                if (l.bank >= 0) {
                    if (forked) {
                        join_experts();
                    } else {
                        routed_experts(l, down, x, routed, tmp, n);
                    }
                }
                pending = {&l.ffn, y, l.bank >= 0 ? routed : nullptr, edited(l, 1)};
            }
            if (!carries) { connect(residual, {}, n); }
        };
        keeps_decoded  = model.coded && n > chunk;
        integer_layers = options.fast_prefill && prompting && q8_weights.p;
        fast_experts   = options.fast_prefill && prompting;
        if (layers) {
            for (std::size_t layer_index = stage_begin; layer_index < stage_end; ++layer_index) {
                const Layer& l = model.layers[layer_index];
                decoded.clear();
                decoded_end = 0;
                rounded.clear();
                rounded_end = 0;
                for (int row = 0; row < n; row += chunk) {
                    const int m = std::min(chunk, n - row);
                    layer(l, residual + std::int64_t(row) * 3 * hidden, at + row / chunk, m,
                          limit - n + row + m);
                }
            }
        }
        keeps_decoded  = false;
        integer_layers = false;
        fast_experts   = false;
        if (head) {
            for (int row = 0; row < n; row += chunk) {
                const int m = std::min(chunk, n - row), kept = row + m == n ? rows : 0;
                const int outputs = model.mtp ? m : kept;
                if (!outputs) { continue; }
                const kernels::Read readout{model.readout, model.norm, x};
                if (pending.connection && outputs < n) { connect(residual, {}, n); }
                connect(residual + std::int64_t(row + m - outputs) * 3 * hidden, {readout}, outputs);
                if (model.mtp) {
                    for (const Part& part : parts) {
                        const int count = parts.size() == 1 ? m : part.n;
                        if (part.trail.p && count > 1) {
                            CUDA_CHECK(cudaMemcpy2DAsync(part.trail.p + model.recurrent * state_stride,
                                                         part.trail.stride, x + part.first * hidden,
                                                         hidden * sizeof(B), hidden * sizeof(B),
                                                         count - 1, cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                    advance_draft(parts, ids + row, at + row / chunk, x, tmp, m, image);
                }
                if (kept) {
                    if (fused_verify_active && verify_ready) {
                        const kernels::FusedVerifyWorkspace work{
                            .codes = static_cast<const std::uint8_t*>(verify_codes.p),
                            .scales = static_cast<const std::uint16_t*>(verify_scales.p),
                            .exact_rows = static_cast<B*>(verify_rows.p),
                            .candidate_ids = static_cast<std::int32_t*>(verify_candidates.p),
                            .candidate_scores = static_cast<B*>(verify_scores.p),
                            .capacity = verify_columns,
                        };
                        kernels::fused_verify(
                            model.head, vocab, hidden, x + (outputs - kept) * hidden, kept, work,
                            static_cast<B*>(logits.p) + std::int64_t(first) * vocab, stream);
                    } else {
                        project_head(x + (outputs - kept) * hidden,
                                     static_cast<B*>(logits.p) + first * vocab, kept);
                    }
                }
            }
        }
        if (pending.connection) { connect(residual, {}, n); }
        if (reads_ahead) { ahead->join(stream); }
        reads_ahead = false;
        return image;
    }

    // Rebase a rank-zero verification trail into rank one's recurrent-state layout. The number of
    // rollback rows is the same on both ranks, but their recurrent_bytes() values need not be.
    kernels::Trail pipeline_trail(const Part& part) {
        if (!part.trail.p) { return {}; }
        if (!next || !verification_trail.p || !next->verification_trail.p) {
            throw std::logic_error("Mistral 5 pipeline trail has no rank-local storage");
        }
        const auto offset = part.trail.p - static_cast<std::byte*>(verification_trail.p);
        if (offset < 0) { throw std::logic_error("Mistral 5 pipeline trail is out of range"); }
        const auto layout = pipeline_trail_layout(
            static_cast<std::size_t>(offset), recurrent_bytes(), verification_trail.bytes,
            next->recurrent_bytes(), next->verification_trail.bytes,
            part.n > 0 ? static_cast<std::size_t>(part.n - 1) : 0);
        return next->trail_at(layout.offset);
    }

    PipelineCall make_pipeline_call(Parts parts) {
        if (!next) { throw std::logic_error("Mistral 5 pipeline called without a second rank"); }
        if (parts.empty() || parts.size() > kernels::projection_tokens) {
            throw std::invalid_argument("Mistral 5 pipeline part count is outside the rank state");
        }
        PipelineCall call;
        call.child.reserve(parts.size());
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const Part& part = parts[i];
            if (!part.sequence) {
                throw std::invalid_argument("Mistral 5 pipeline part has no sequence");
            }
            const auto slot = static_cast<std::uint32_t>(part.sequence - sequences.data());
            if (slot >= next->sequences.size() || part.n <= 0 || part.first < 0) {
                throw std::invalid_argument("Mistral 5 pipeline part is outside the rank state");
            }
            call.at[i] = int(part.sequence->position);
            call.child.push_back(
                Part{&next->sequences.at(slot), part.first, part.n, pipeline_trail(part)});
        }
        return call;
    }

    // Back the rank-one caches and upload the positions before any graph is launched. These are
    // host-side preparations, never operations inside a capture.
    void prepare_pipeline_call(const PipelineCall& call) {
        RankBinding child(device, next->rank);
        for (const Part& part : call.child) {
            auto& sequence = *part.sequence;
            next->back(sequence, sequence.position + std::uint32_t(part.n));
        }
        CUDA_CHECK(cudaMemcpyAsync(next->position.p, call.at.data(),
                                   call.child.size() * sizeof(int), cudaMemcpyHostToDevice,
                                   next->stream));
    }

    void finish_pipeline_call(const PipelineCall& call, Parts parts) {
        CUDA_CHECK(wait_stream(stream));
        {
            RankBinding child(device, next->rank);
            CUDA_CHECK(next->wait_stream(next->stream));
            for (const Part& part : call.child) {
                // Rank one executes the same wide calls as rank zero. Advance its sealed-page
                // frontier as well, or a later narrow call would reseal pages from a stale ring.
                next->sealed_by(*part.sequence, part.sequence->position,
                                std::uint32_t(part.n));
                part.sequence->position += std::uint32_t(part.n);
            }
        }
        for (const Part& part : parts) {
            sealed_by(*part.sequence, part.sequence->position, std::uint32_t(part.n));
        }
    }

    // Only the actual PP2 call arms cancellation-aware waits. Other Mistral waits keep their
    // original behavior, and a cancellation at a later sampling boundary does not fail the Engine.
    struct PipelineCallScope {
        explicit PipelineCallScope(Core& owner) : owner(owner) {
            owner_previous             = owner.pipeline_call_active;
            owner.pipeline_call_active = owner.pipeline;
            if (owner.next) {
                child_previous                   = owner.next->pipeline_call_active;
                owner.next->pipeline_call_active = owner.next->pipeline;
            }
        }
        ~PipelineCallScope() {
            owner.pipeline_call_active = owner_previous;
            if (owner.next) { owner.next->pipeline_call_active = child_previous; }
        }
        PipelineCallScope(const PipelineCallScope&)            = delete;
        PipelineCallScope& operator=(const PipelineCallScope&) = delete;

        Core& owner;
        bool owner_previous = false, child_previous = false;
    };

    // Run the two rank-local layer ranges and return the residual to rank zero for the head.
    // The caller has already backed and uploaded the rank-zero parts. Rank one gets the same
    // positions, but no token ids: only rank zero owns Vision and MTP, so its input is the residual.
    void run_pipeline(Parts parts, int n, int limit, int rows, int first) {
        if (!next) { throw std::logic_error("Mistral 5 pipeline called without a second rank"); }
        PipelineCallScope pipeline_scope(*this);
        // The child selects its own dense and expert kernels from the same prompt mode.
        ScopedPipelinePrompt child_prompt(next->prompting, prompting);
        auto call = make_pipeline_call(parts);
        RankBinding bind(device, rank);
        const bool image = run(parts, n, limit, 0, 0, nullptr, true, false, true);
        const std::size_t bytes = std::size_t(n) * span_row;
        forward_link->send(streams.p, bytes, 0, stream);

        prepare_pipeline_call(call);
        {
            RankBinding child(device, next->rank);
            forward_link->recv(next->stage_input.p, bytes, 0, next->stream);
            next->run(Parts(call.child), n, limit, 0, 0,
                      static_cast<float*>(next->stage_input.p), false, false, true);
            backward_link->send(next->stage_input.p, bytes, 0, next->stream);
        }
        backward_link->recv(stage_input.p, bytes, 0, stream);
        run(parts, n, limit, rows, first, static_cast<float*>(stage_input.p), false, true, false,
            image);
        finish_pipeline_call(call, parts);
    }

    // Capture one pass as rank-zero forward, rank-one middle and rank-zero head graphs. StageLink
    // payload halves are capture-safe; its events are not touched here and are used by the replay
    // launcher between graph launches.
    PipelineGraph capture_pipeline(Parts parts, int n, int limit, int rows, int first) {
        if (!next) { throw std::logic_error("Mistral 5 pipeline called without a second rank"); }
        PipelineCallScope pipeline_scope(*this);
        PipelineGraph out;
        out.device      = &device;
        out.owner_rank  = rank;
        out.middle_rank = next->rank;
        RankBinding bind(device, rank);
        auto call = make_pipeline_call(parts);
        prepare_pipeline_call(call);
        CUDA_CHECK(wait_stream(stream));
        {
            RankBinding child(device, next->rank);
            CUDA_CHECK(next->wait_stream(next->stream));
        }
        const std::size_t bytes = std::size_t(n) * span_row;

        // Keep each definition's destruction on its instantiation device, including error paths.
        const auto record = [](Core& owner, auto&& body) {
            RankBinding bind(owner.device, owner.rank);
            DecodeGraphDefinition definition;
            definition.capture(owner.stream, body);
            DecodeGraphExecutable out;
            out.instantiate(definition);
            out.upload(owner.stream);
            return out;
        };
        out.forward = record(*this, [&] {
            run(parts, n, limit, 0, 0, nullptr, true, false, true);
            forward_link->send_payload(streams.p, bytes, 0, stream);
        });
        // Capture the child's route with the same rank-local prompt state as eager execution.
        ScopedPipelinePrompt child_prompt(next->prompting, prompting);
        out.middle = record(*next, [&] {
            forward_link->recv_payload(next->stage_input.p, bytes, 0, next->stream);
            next->run(Parts(call.child), n, limit, 0, 0,
                      static_cast<float*>(next->stage_input.p), false, false, true);
            backward_link->send_payload(next->stage_input.p, bytes, 0, next->stream);
        });
        out.head = record(*this, [&] {
            backward_link->recv_payload(stage_input.p, bytes, 0, stream);
            run(parts, n, limit, rows, first, static_cast<float*>(stage_input.p), false, true, false,
                false);
        });
        return out;
    }

    void run_pipeline_graph(PipelineGraph& graph, Parts parts, int n, int limit, int rows,
                            int first) {
        if (!next || !graph.ready()) {
            throw std::logic_error("Mistral 5 pipeline graph is not prepared");
        }
        PipelineCallScope pipeline_scope(*this);
        RankBinding bind(device, rank);
        auto call = make_pipeline_call(parts);
        prepare_pipeline_call(call);
        settle_experts();
        if (next) {
            RankBinding child(device, next->rank);
            next->settle_experts();
        }
        launch_pipeline_graphs(
            *forward_link, *backward_link, stream, next->stream, 0,
            [&] {
                RankBinding bind(device, rank);
                graph.forward.launch(stream);
            },
            [&] {
                RankBinding child(device, next->rank);
                graph.middle.launch(next->stream);
            },
            [&] {
                RankBinding bind(device, rank);
                graph.head.launch(stream);
            });
        finish_pipeline_call(call, parts);
    }

    // A first prompt would load the prompt's kernels, cuBLAS's among them, as it reaches them:
    // about 0.15 s. With host or disk experts only the products run here, not the experts'
    // transfer.
    void load_prompt_kernels() {
        const int n = int(std::min(options.prefill_chunk, options.max_context - 1));
        if (!delivery) {
            const int from = std::min(int(options.max_context) - n, 2 * index_top);
            // Warmup starts past position zero, before any request has been granted KV pages.
            if (pages) { back(sequences.front(), std::uint32_t(from + n)); }
            CUDA_CHECK(cudaMemsetAsync(tokens.p, 0, n * sizeof(int), stream));
            CUDA_CHECK(
                cudaMemcpyAsync(position.p, &from, sizeof(int), cudaMemcpyHostToDevice, stream));
            const auto warm = std::array{Part{&sequences.front(), 0, n, {}}};
            if (next) {
                const auto saved = sequences.front().position;
                sequences.front().position = std::uint32_t(from);
                try {
                    run_pipeline(warm, n, from + n, 1, 0);
                } catch (...) {
                    sequences.front().position = saved;
                    throw;
                }
                sequences.front().position = saved;
            } else {
                run(warm, n, from + n, 1, 0);
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, n * hidden * sizeof(B), stream));
            auto* x = static_cast<B*>(scratch.p);
            // The first rows of a dense matrix. One in ggml blocks runs whole, so there it is a
            // matrix of that many rows, as where another device holds the first one.
            const Matrix* one = model.layers.front().up ? &model.layers.front().up : &model.head;
            if (one->blocks || one->rank) {
                one = &std::ranges::find_if(model.layers, [](const Layer& l) {
                           return bool(l.compress);
                       })->compress;
            }
            linear(*one, x, x + n * hidden, latent, hidden, n);
            // And on the devices that multiply for this one (on_holder()).
            for (std::size_t r = 1; r < holders.size(); ++r) {
                const auto held = std::ranges::find_if(
                    model.layers, [&](const Layer& l) { return l.up.rank == int(r); });
                if (held != model.layers.end()) {
                    feed_forward(*held, x, x + n * hidden, nullptr, n);
                }
            }
        }
    }

    // A captured call binds the same intermediate rows that verify() assigns at replay.
    kernels::Trail trail_at(std::size_t offset) {
        return {static_cast<std::byte*>(verification_trail.p) + offset, recurrent_bytes()};
    }

    // The trail a verification of `slot` writes.
    kernels::Trail trail(std::uint32_t slot) {
        auto& s = sequences.at(slot);
        if (!verification_trail.p || s.proposed == 1) { return {}; }
        return trail_at(s.trail_offset);
    }

    void prepare_verification(Indices slots, Indices widths) {
        if (slots.size() != widths.size()) {
            throw std::logic_error("Mistral 5 verification slot and width counts differ");
        }
        std::size_t rows = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& sequence = sequences.at(slots[i]);
            if (!widths[i] || rows > options.trail_rows ||
                widths[i] - 1 > options.trail_rows - rows) {
                throw std::logic_error("Mistral 5 verification exceeds the round capacity");
            }
            sequence.proposed     = widths[i];
            sequence.trail_offset = rows * sequence.recurrence.bytes;
            rows += widths[i] - 1;
        }
    }

    // A prompt step: where its calls share their misses, one of more than kSharedTokens and up to
    // kSharedPrompt tokens as two calls.
    void prompt(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t first = 0) {
        const auto& seq = sequences.at(slot);
        const auto call = std::size_t(kSharedTokens);
        if (input.size() > call && input.size() <= kSharedPrompt && rows <= call &&
            seq.next_image == seq.items.size() && shares_misses()) {
            step(slot, input.first(input.size() - call), 0);
            input = input.last(call);
        }
        step(slot, input, rows, first);
    }

    // The tokens a prompt step may take: a span on one card, chunks whose stages overlap on two.
    [[nodiscard]] std::uint32_t prompt_tokens() const {
        return next ? span_tokens * kSpanChunks : span_tokens;
    }

    // Several chunks of a prompt on two cards: rank zero runs chunk c + 1 while rank one runs chunk
    // c. Rank zero's last part of a chunk, the MTP block's rows and the last chunk's logits, comes
    // after its layers of the next one.
    void run_overlapped(std::uint32_t slot, Tokens input, std::uint32_t rows) {
        auto& seq   = sequences.at(slot);
        auto& child = next->sequences.at(slot);
        PipelineCallScope pipeline_scope(*this);
        ScopedPipelinePrompt child_prompt(next->prompting, prompting);
        const std::uint32_t chunk = options.prefill_chunk, from = seq.position;
        const std::uint32_t total  = std::uint32_t(input.size());
        const std::uint32_t chunks = (total + chunk - 1) / chunk;
        back(seq, from + total);
        {
            RankBinding bind(device, next->rank);
            next->back(child, from + total);
        }
        RankBinding bind(device, rank);
        // Rank zero's inputs of chunk c, which its layers and its last part both read.
        const auto place = [&](std::uint32_t c) {
            const std::uint32_t n = std::min(chunk, total - c * chunk);
            const int at          = int(from + c * chunk);
            seq.position          = std::uint32_t(at);
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data() + c * chunk, n * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(
                cudaMemcpyAsync(position.p, &at, sizeof(at), cudaMemcpyHostToDevice, stream));
            return int(n);
        };
        const auto finish = [&](std::uint32_t c) {
            const int n = place(c);
            const std::array part{Part{&seq, 0, n, {}}};
            backward_link->recv(stage_input.p, std::size_t(n) * span_row, c % 2, stream);
            run(Parts(part), n, int(seq.position) + n, c + 1 == chunks ? int(rows) : 0, 0,
                static_cast<float*>(stage_input.p), false, true, false, false);
        };
        for (std::uint32_t c = 0; c < chunks; ++c) {
            const int n = place(c), at = int(seq.position);
            const std::array part{Part{&seq, 0, n, {}}};
            const std::size_t bytes = std::size_t(n) * span_row;
            run(Parts(part), n, at + n, 0, 0, nullptr, true, false, true);
            forward_link->send(streams.p, bytes, c % 2, stream);
            {
                RankBinding other(device, next->rank);
                child.position = std::uint32_t(at);
                CUDA_CHECK(cudaMemcpyAsync(next->position.p, &at, sizeof(at),
                                           cudaMemcpyHostToDevice, next->stream));
                const std::array half{Part{&child, 0, n, {}}};
                forward_link->recv(next->stage_input.p, bytes, c % 2, next->stream);
                next->run(Parts(half), n, at + n, 0, 0, static_cast<float*>(next->stage_input.p),
                          false, false, true);
                backward_link->send(next->stage_input.p, bytes, c % 2, next->stream);
            }
            if (c != 0) { finish(c - 1); }
        }
        finish(chunks - 1);
        CUDA_CHECK(wait_stream(stream));
        {
            RankBinding other(device, next->rank);
            CUDA_CHECK(next->wait_stream(next->stream));
        }
        seq.position = child.position = from + total;
    }

    void step(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t first = 0,
              bool verifies = false) {
        auto& seq = sequences.at(slot);
        // An image's rows arrive a chunk at a time, and the pages a chunk seals follow it.
        if (input.size() > options.prefill_chunk && input.size() <= prompt_tokens() &&
            (seq.next_image < seq.items.size() || (next && sealed_kv))) {
            for (; input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        if (input.empty() || input.size() > prompt_tokens() ||
            rows > (input.size() - 1) % options.prefill_chunk + 1 ||
            first + rows > Executor::kMaxLogitRows ||
            input.size() > options.max_context - seq.position ||
            std::any_of(input.begin(), input.end(), [](int id) { return id < 0 || id >= vocab; })) {
            throw std::invalid_argument("Invalid Mistral 5 token, context or logit range");
        }
        if (next && input.size() > options.prefill_chunk) {
            if (first || verifies) {
                throw std::logic_error(
                    "Mistral 5: a call of several chunks on two cards is a prompt");
            }
            return run_overlapped(slot, input, rows);
        }
        back(seq, seq.position + std::uint32_t(input.size()));
        GrowableRegion borrowed;
        Loan loan{*this, borrowed};
        if (borrows && input.size() > kept_tokens) {
            borrowed = borrow_span(*delivery, borrowed_bytes(std::uint32_t(input.size())),
                                   launch_reserve());
            if (borrowed && !lend_peers(std::uint32_t(input.size()))) {
                give_back(borrowed);
                throw DeviceMemoryExhausted("Mistral 5: no device memory left on another device "
                                            "for the experts of a prompt chunk; lower "
                                            "--prefill-chunk");
            }
            if (!borrowed && input.size() > options.prefill_chunk) {
                // The cache cannot lend a span's rows now: its halves (whole chunks) as spans whose
                // rows it may lend, down to chunk by chunk, which compute the same bits.
                const std::size_t half = half_span(input.size(), options.prefill_chunk);
                step(slot, input.first(half), 0);
                step(slot, input.subspan(half), rows, first, verifies);
                return;
            }
            if (!borrowed && kept_tokens < options.prefill_chunk) {
                throw DeviceMemoryExhausted("Mistral 5: no device memory left for the workspace "
                                            "of a prompt chunk; lower --prefill-chunk");
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data(), input.size_bytes(),
                                   cudaMemcpyHostToDevice, stream));
        std::array<int, kSpanChunks> at{};
        for (std::uint32_t i = 0; i < kSpanChunks; ++i) {
            at[i] = int(seq.position + i * options.prefill_chunk);
        }
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        const int n = int(input.size());
        const auto call =
            std::array{Part{&seq, 0, n, verifies ? trail(slot) : kernels::Trail{}}};
        bool graphed = false;
        if (!fused_verify_active && slot < graphs.size() && !first && rows == input.size() &&
            (n == 1 || (verifies && !seq.trail_offset)) &&
            seq.next_image == seq.items.size()) {
            if (next) {
                auto& family = seq.steered ? graphs[slot].pipeline_steered
                                           : graphs[slot].pipeline_plain;
                if (std::size_t(n) <= family.size() && family[n - 1].ready()) {
                    run_pipeline_graph(family[n - 1], Parts(call), n, int(seq.position) + n,
                                       int(rows), int(first));
                    graphed = true;
                }
            } else {
                auto& family = seq.steered ? graphs[slot].steered : graphs[slot].plain;
                if (std::size_t(n) <= family.size() && family[n - 1].ready()) {
                    settle_experts();
                    family[n - 1].launch(stream);
                    graphed = true;
                }
            }
        }
        if (!graphed) {
            span_rows = static_cast<float*>(borrowed.data());
            if (borrowed && std::min(n, int(options.prefill_chunk)) > int(kept_tokens)) {
                prompt_scratch = reinterpret_cast<B*>(static_cast<std::byte*>(borrowed.data()) +
                                                      std::size_t(n) * span_row);
            }
            if (next) {
                run_pipeline(call, n, int(seq.position) + n, int(rows), int(first));
            } else {
                run(call, n, int(seq.position) + n, int(rows), int(first));
            }
            span_rows      = nullptr;
            prompt_scratch = nullptr;
        }
        give_back(borrowed);
        if (!next) { sealed_by(seq, seq.position, std::uint32_t(n)); }
        seq.position += std::uint32_t(input.size());
    }

    // A few tokens of each of several sequences, all with their logits, in calls of up to
    // projection_tokens: the calls read the fixed weights once for their sequences.
    void together(Indices slots, Tokens input, Indices widths, bool verifies) {
        std::array<Part, kernels::projection_tokens> parts;
        std::array<int, kernels::projection_tokens> at{};
        static_assert(kernels::projection_tokens >= int(Executor::kMaxSharedRows));
        for (std::size_t i = 0, row = 0; i < slots.size();) {
            int n = 0, count = 0, limit = 0;
            const std::size_t first = i;
            for (; i < slots.size() && n + int(widths[i]) <= kernels::projection_tokens; ++i) {
                auto& s = sequences.at(slots[i]);
                if (s.next_image != s.items.size() ||
                    widths[i] > options.max_context - s.position) {
                    break;
                }
                at[count]      = int(s.position);
                parts[count++] = {&s, n, int(widths[i]),
                                  verifies ? trail(slots[i]) : kernels::Trail{}};
                n += int(widths[i]);
                limit = std::max(limit, int(s.position + widths[i]));
            }
            if (count < 2) { // the sequence alone, with its checks and graphs
                i = first + 1;
                step(slots[first], input.subspan(row, widths[first]), widths[first],
                     std::uint32_t(row), verifies);
                row += widths[first];
                continue;
            }
            for (int j = 0; j < count; ++j) {
                back(*parts[j].sequence, parts[j].sequence->position + std::uint32_t(parts[j].n));
            }
            const Tokens ids = input.subspan(row, n);
            if (row + n > Executor::kMaxLogitRows ||
                std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= vocab; })) {
                throw std::invalid_argument("Invalid Mistral 5 token or logit range");
            }
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data(), ids.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), count * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            // Only the first group starts at both logit row zero and trail row zero.
            // A mixed width, another slot or a call with adapter scales runs as usual.
            DecodeGraphExecutable* pair  = nullptr;
            PipelineGraph* pipeline_pair = nullptr;
            if (!fused_verify_active && count == 2 && !row && slots[0] < graphs.size() &&
                slots[1] == (slots[0] ^ 1U) &&
                !parts[0].sequence->steered && !parts[1].sequence->steered) {
                auto& g = graphs[slots[0]];
                if (!verifies) {
                    if (next) {
                        pipeline_pair = &g.pipeline_pair_decode;
                    } else {
                        pair = &g.pair_decode;
                    }
                } else if (widths[0] == 2 && widths[1] == 2) {
                    if (next) {
                        pipeline_pair = &g.pipeline_pair_verify;
                    } else {
                        pair = &g.pair_verify;
                    }
                }
            }
            if (pipeline_pair && pipeline_pair->ready()) {
                run_pipeline_graph(*pipeline_pair, Parts(parts).first(count), n, limit, n, int(row));
            } else if (pair && pair->ready()) {
                settle_experts();
                pair->launch(stream);
            } else {
                if (next) {
                    run_pipeline(Parts(parts).first(count), n, limit, n, int(row));
                } else {
                    run(Parts(parts).first(count), n, limit, n, int(row));
                }
            }
            for (int j = 0; j < count; ++j) {
                if (!next) {
                    sealed_by(*parts[j].sequence, parts[j].sequence->position,
                              std::uint32_t(parts[j].n));
                }
                parts[j].sequence->position += std::uint32_t(parts[j].n);
            }
            row += std::size_t(n);
        }
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst) { copy(src, dst, src.bytes); }

    // Banned words: the sequence's state now is where its hold began, with a sealed cache's edge
    // store, which holds the rows of the hold's page before it.
    void keep(Sequence& s) {
        copy(s.recurrence, s.held);
        if (sealed_kv) { copy(s.edges, s.held_edges); }
        s.held_at = s.position;
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst, std::size_t bytes, std::size_t from = 0) {
        if (bytes == 0) { return; }
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    void commit_sequence(std::uint32_t slot, std::uint32_t kept) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        const auto width = sequence.proposed;
        const std::uint32_t base = sequence.position - width, end = base + kept;
        const auto at = std::exchange(sequence.hold_wanted, std::nullopt);
        const bool inside = at && *at > base && *at <= end;
        const bool midround = inside && *at < end;
        if (midround) {
            copy(verification_trail, sequence.held, sequence.held.bytes,
                 sequence.trail_offset + (*at - base - 1) * sequence.recurrence.bytes);
            if (sealed_kv) { copy(sequence.edges, sequence.held_edges); }
            sequence.held_at = *at;
        }
        if (kept < width) {
            if (!kept) { throw std::logic_error("A Mistral 5 round keeps its first token"); }
            sequence.position = end;
            copy(verification_trail, sequence.recurrence, sequence.recurrence.bytes,
                 sequence.trail_offset + (kept - 1) * sequence.recurrence.bytes);
        }
        if (inside && !midround) { keep(sequence); }
        sequence.proposed = 0;
        if (next) { next->commit_sequence(slot, kept); }
    }

    void hold_sequence(std::uint32_t slot, std::uint32_t at) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        sequence.held_at.reset();
        sequence.hold_wanted.reset();
        if (sequence.held.p) {
            if (!sequence.proposed) {
                if (at == sequence.position) { keep(sequence); }
            } else if (at > sequence.position - sequence.proposed && at <= sequence.position) {
                sequence.hold_wanted = at;
            }
        }
        if (next) { next->hold_sequence(slot, at); }
    }

    bool rewind_sequence(std::uint32_t slot, std::uint32_t n) {
        if (n == 0) { return true; }
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        if (!sequence.held_at || n > sequence.position ||
            sequence.position - n != *sequence.held_at) {
            return false;
        }
        copy(sequence.held, sequence.recurrence);
        if (sealed_kv) {
            copy(sequence.held_edges, sequence.edges);
            sequence.sealed = std::min(sequence.sealed,
                                       *sequence.held_at / std::uint32_t(kPagedKVPageSize));
        }
        sequence.position = *sequence.held_at;
        sequence.proposed = 0;
        return !next || next->rewind_sequence(slot, n);
    }

    void snapshot_state(std::uint32_t slot) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        copy(sequence.recurrence, sequence.checkpoint);
        if (sealed_kv) {
            // The checkpoint's edge ring must describe every completed page below its position,
            // not merely the pages sealed by the last wide call.
            seal(sequence);
            copy(sequence.edges, sequence.checkpoint_edges);
            sequence.checkpoint_sealed = sequence.sealed;
        }
        if (next) { next->snapshot_state(slot); }
    }

    void restore_state(std::uint32_t slot, const Snapshot& at) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        copy(sequence.checkpoint, sequence.recurrence);
        if (sealed_kv) {
            copy(sequence.checkpoint_edges, sequence.edges);
            sequence.sealed = std::max(
                sequence.checkpoint_sealed,
                std::min(sequence.sealed, at.position / std::uint32_t(kPagedKVPageSize)));
        }
        sequence.position = at.position;
        sequence.lora = at.lora;
        image_floors.lower(slot, at.position);
        if (next) { next->restore_state(slot, at); }
    }

    // Prepare the live or checkpoint state of every rank before an image is copied. Each rank
    // seals its own pages with its own edge ring before the shared cross-rank copy.
    void prepare_image(std::uint32_t slot, std::uint32_t position, bool saved) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        if (!saved) {
            seal(sequence);
        } else if (sealed_kv) {
            seal(sequence, std::max(sequence.sealed, sequence.checkpoint_sealed), position,
                 sequence.checkpoint_edges);
            sequence.checkpoint_sealed =
                std::max(sequence.checkpoint_sealed, position / std::uint32_t(kPagedKVPageSize));
        }
        if (next) { next->prepare_image(slot, position, saved); }
    }

    void back_sequence(std::uint32_t slot, std::uint32_t end) {
        // Snapshot and image restore may need to grow a rank's pages after a trim. Preflight every
        // rank before the first map, just as admission does; otherwise rank zero can retain a grant
        // when rank one rejects the same restore. PP2 configures either both pools or neither.
        if (pages || (next && next->pages)) {
            if (!pages || (next && !next->pages)) {
                throw std::logic_error("Mistral 5 PP2 requires a page pool on every rank");
            }
            const std::array<bool, 2> grants{{
                pages->can_reserve(slot, end),
                next ? next->pages->can_reserve(slot, end) : true,
            }};
            if (!pipeline_page_grants_fit(
                    std::span<const bool>(grants).first(next ? 2 : 1))) {
                throw DeviceMemoryExhausted(
                    "Mistral 5: the KV page pool has no pages left for " + std::to_string(end) +
                    " positions of sequence " + std::to_string(slot) +
                    " on every rank; raise --kv-page-budget");
            }
        }
        RankBinding bind(device, rank);
        back(sequences.at(slot), end);
        if (next) { next->back_sequence(slot, end); }
    }

    void finish_load(std::uint32_t slot, const Snapshot& at) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        sequence.position = at.position;
        sequence.sealed   = at.position / std::uint32_t(kPagedKVPageSize);
        sequence.lora     = at.lora;
        image_floors.loaded(slot);
        sequence.held_at.reset();
        sequence.hold_wanted.reset();
        if (next) { next->finish_load(slot, at); }
    }

    std::uint32_t take_image_floor(std::uint32_t slot) {
        std::array<ImageFloors*, 2> ranks{{&image_floors, next ? &next->image_floors : nullptr}};
        return take_pipeline_image_floor(std::span<ImageFloors*>(ranks).first(next ? 2 : 1), slot);
    }

    void branch_save(std::uint32_t slot) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        copy(sequence.recurrence, branch);
        if (sealed_kv) {
            seal(sequence);
            copy(sequence.edges, branch_edges, sequence.edges.bytes);
        }
        if (next) { next->branch_save(slot); }
    }

    void branch_restore(std::uint32_t slot, std::uint32_t at, std::uint32_t sealed) {
        RankBinding bind(device, rank);
        auto& sequence = sequences.at(slot);
        copy(branch, sequence.recurrence);
        if (sealed_kv) { copy(branch_edges, sequence.edges, sequence.edges.bytes); }
        sequence.position = at;
        sequence.sealed = sealed;
        if (next) { next->branch_restore(slot, at, sealed); }
    }

    void image_copy(void* destination, const void* source, std::size_t bytes,
                    cudaMemcpyKind kind) const {
        queue_host_copy(stream, [&] {
            return cudaMemcpyAsync(destination, source, bytes, kind, stream);
        });
    }

    // Pack one split row into the canonical combined row used by persistent context images. All
    // copies are queued on the rank stream, so reusing image_row for the next row is ordered.
    void pack_image_row(const Sequence& seq, int state, std::uint32_t position,
                        void* staging) const {
        const KvForm current = form(state);
        const RowLayout original = row_layout(current);
        const SplitKvRowLayout split = split_kv_row_layout(current);
        const auto* host = static_cast<const std::byte*>(host_layer_cache(seq, state)) +
                           std::size_t(position) * split.host.bytes;
        const auto* device = static_cast<const std::byte*>(layer_cache(seq, state)) +
                             std::size_t(position) * split.index.bytes;
        auto* out = static_cast<std::byte*>(staging);
        if (current == KvForm::Bf16) {
            image_copy(out, host, split.host.bytes, cudaMemcpyHostToDevice);
            image_copy(out + original.index, device, split.index.bytes, cudaMemcpyDeviceToDevice);
            return;
        }
        image_copy(out, host, code_bytes(key_coding(current)), cudaMemcpyHostToDevice);
        image_copy(out + original.values, host + split.host.values,
                   code_bytes(value_coding(current)), cudaMemcpyHostToDevice);
        image_copy(out + original.index, device, 128, cudaMemcpyDeviceToDevice);
        image_copy(out + original.key_scales, host + split.host.key_scales,
                   scale_bytes(key_coding(current)), cudaMemcpyHostToDevice);
        image_copy(out + original.value_scales, host + split.host.value_scales,
                   scale_bytes(value_coding(current)), cudaMemcpyHostToDevice);
        // The compact index row has its own 16-byte alignment. Copy only the canonical tail;
        // its padding bytes are the same zero bytes written by store_kernel.
        image_copy(out + original.index_scale, device + split.index.scale,
                   original.bytes - original.index_scale, cudaMemcpyDeviceToDevice);
    }

    void unpack_image_row(Sequence& seq, int state, std::uint32_t position,
                          const void* staging) const {
        const KvForm current = form(state);
        const RowLayout original = row_layout(current);
        const SplitKvRowLayout split = split_kv_row_layout(current);
        auto* host = static_cast<std::byte*>(host_layer_cache(seq, state)) +
                     std::size_t(position) * split.host.bytes;
        auto* device = static_cast<std::byte*>(layer_cache(seq, state)) +
                       std::size_t(position) * split.index.bytes;
        const auto* in = static_cast<const std::byte*>(staging);
        if (current == KvForm::Bf16) {
            image_copy(host, in, split.host.bytes, cudaMemcpyDeviceToHost);
            image_copy(device, in + original.index, split.index.bytes, cudaMemcpyDeviceToDevice);
            return;
        }
        image_copy(host, in, code_bytes(key_coding(current)), cudaMemcpyDeviceToHost);
        image_copy(host + split.host.values, in + original.values,
                   code_bytes(value_coding(current)), cudaMemcpyDeviceToHost);
        image_copy(device, in + original.index, 128, cudaMemcpyDeviceToDevice);
        image_copy(host + split.host.key_scales, in + original.key_scales,
                   scale_bytes(key_coding(current)), cudaMemcpyDeviceToHost);
        image_copy(host + split.host.value_scales, in + original.value_scales,
                   scale_bytes(value_coding(current)), cudaMemcpyDeviceToHost);
        image_copy(device + split.index.scale, in + original.index_scale,
                   original.bytes - original.index_scale, cudaMemcpyDeviceToDevice);
    }

    // Copy one part of a sequence's image. `off` is the byte offset in the shared host image;
    // a block copies only that block's rows, while `std::nullopt` copies the rank's remaining rows,
    // edge stores and recurrent state. The caller supplies pages from `first_page` onward.
    void image_part(Sequence& seq, std::uint32_t at, bool saved,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool load,
                    std::size_t first_page, std::size_t& off,
                    std::optional<std::uint32_t> block) {
        // A split row is packed and unpacked as a whole. The first-page shortcut can skip only a
        // prefix, which would leave the staging row stale; use the complete row in this mode.
        if (host_kv) { first_page = 0; }
        auto transfer = [&](void* p, std::size_t bytes) {
            auto* data = static_cast<std::byte*>(p);
            while (bytes) {
                if (!page_bytes || off / page_bytes >= pages.size()) {
                    throw std::invalid_argument("Truncated Mistral 5 context image");
                }
                std::byte* host = pages[off / page_bytes] + off % page_bytes;
                const auto n    = std::min(bytes, page_bytes - off % page_bytes);
                if (off / page_bytes < first_page) {
                    // held already
                } else {
                    copy_image_run(data, host, n, !load, stream);
                }
                off += n;
                data += n;
                bytes -= n;
            }
        };
        const auto rows = [&](std::size_t begin, std::size_t count) {
            if (host_kv) {
                for (int i = 0; i < model.attention; ++i) {
                    const std::size_t bytes = row_bytes(i);
                    for (std::size_t p = begin; p < begin + count; ++p) {
                        if (!load) { pack_image_row(seq, i, std::uint32_t(p), image_row.p); }
                        transfer(image_row.p, bytes);
                        if (load) { unpack_image_row(seq, i, std::uint32_t(p), image_row.p); }
                    }
                }
                return;
            }
            for (int i = 0; i < model.attention; ++i) {
                auto* base = static_cast<std::byte*>(layer_cache(seq, i));
                each_plane(i, [&](std::size_t plane, std::size_t row) {
                    transfer(base + plane + begin * row, count * row);
                });
            }
        };
        if (block) {
            if (*block >= image_blocks(at)) {
                throw std::invalid_argument("Mistral 5 context image block is out of range");
            }
            rows(std::size_t(*block) * kImageBlockTokens, kImageBlockTokens);
            return;
        }
        // The caches' rows past the whole blocks, a sealed cache's edge stores and the recurrent
        // state. A sealed layer's rows are those of each of its planes.
        const std::size_t whole = std::size_t(image_blocks(at)) * kImageBlockTokens;
        rows(whole, at - whole);
        if (sealed_kv) {
            auto* edges = static_cast<std::byte*>((saved ? seq.checkpoint_edges : seq.edges).p);
            for (int i = 0; i < model.attention; ++i) {
                if (form(i) == KvForm::Index) { transfer(edges + edge_slot * i, edge_slot); }
            }
        }
        transfer(saved ? seq.checkpoint.p : seq.recurrence.p, seq.recurrence.bytes);
    }
};

template <class G>
Core<G>& state_core(Core<G>& first, std::size_t rank) {
    if (rank == 0) { return first; }
    if (first.next && rank == 1) { return *first.next; }
    throw std::out_of_range("Mistral 5 rank out of range");
}

template <class G>
const Core<G>& state_core(const Core<G>& first, std::size_t rank) {
    if (rank == 0) { return first; }
    if (first.next && rank == 1) { return *first.next; }
    throw std::out_of_range("Mistral 5 rank out of range");
}

template <class G>
std::uint32_t shared_positions_of(const Core<G>& core) {
    if (core.shared == 0) { return 0; }
    const std::size_t position_bytes = core.position_bytes();
    if (position_bytes == 0) { return 0; }
    const std::uint64_t whole = std::uint64_t(core.options.max_context) * core.options.sequences;
    const std::uint64_t held  = core.shared / position_bytes / 256 * 256;
    return static_cast<std::uint32_t>(std::min(whole, held));
}

void check_image_pages(std::uint64_t bytes, std::span<std::byte* const> pages,
                       std::size_t page_bytes) {
    if (bytes == 0) { return; }
    if (page_bytes == 0) { throw std::invalid_argument("Truncated Mistral 5 context image"); }
    const std::uint64_t needed = bytes / page_bytes + (bytes % page_bytes != 0);
    if (needed > pages.size()) { throw std::invalid_argument("Truncated Mistral 5 context image"); }
}

// Copy one shared image through every rank. Whole blocks are emitted rank by rank first, then each
// rank's rest, so the stable prefix and the first-page optimization have the same layout on save
// and load. PP2 waits for both streams before returning: the store may immediately reuse or write
// the pinned pages, and rank 0's stream alone cannot order rank 1's copies.
template <class G>
void copy_image(Core<G>& first, std::uint32_t slot, std::uint32_t position, bool saved,
                std::span<std::byte* const> pages, std::size_t page_bytes, bool load,
                std::size_t first_page = 0) {
    check_image_pages(first.image_layout(position).bytes, pages, page_bytes);
    if (first_page > pages.size()) { throw std::invalid_argument("Truncated Mistral 5 context image"); }
    const std::size_t ranks = first.next ? 2 : 1;
    std::size_t off         = 0;
    const auto wait         = [&] {
        if (!first.next) { return; }
        {
            RankBinding bind(first.next->device, first.next->rank);
            CUDA_CHECK(first.next->wait_stream(first.next->stream));
        }
        RankBinding bind(first.device, first.rank);
        CUDA_CHECK(first.wait_stream(first.stream));
    };
    try {
        for_each_pipeline_image_part(
            ranks, position, first.options.image_blocks,
            [&](std::size_t rank, std::optional<std::uint32_t> block) {
                Core<G>& core = rank == 0 ? first : *first.next;
                RankBinding bind(core.device, core.rank);
                core.image_part(core.sequences.at(slot), position, saved, pages, page_bytes, load,
                                first_page, off, block);
            });
        wait();
    } catch (...) {
        if (first.next) {
            try {
                wait();
            } catch (...) {
                // Preserve the copy error; CUDA's own error path remains the fatal one.
            }
        }
        throw;
    }
}

} // namespace

std::uint64_t recurrent_state_bytes(const artifact::Reader& reader, bool mtp) {
    const auto& config       = reader.directory().component("text").config;
    const std::string layout = config.at("hybrid_layer_pattern");
    const auto bytes         = [&]<class G>(const G&) {
        return std::uint64_t(std::ranges::count(layout, 'M')) * stride_of<G> +
               (mtp ? G::hidden * sizeof(B) : 0);
    };
    return config.at("dim") == Flash::hidden ? bytes(Flash{}) : bytes(Nano{});
}

// The executor of the artifact's geometry.
struct Executor::Impl {
    std::variant<std::unique_ptr<Core<Nano>>, std::unique_ptr<Core<Flash>>> core;

    // Calls `f` with the geometry's executor.
    template <class F>
    decltype(auto) operator()(F&& f) const {
        return std::visit(
            [&](const auto& p) -> decltype(auto) {
                return p->pipeline_calls.run([&]() -> decltype(auto) {
                    RankBinding bind(p->device, p->rank);
                    return f(*p);
                });
            },
            core);
    }
};

Executor::Executor(const Model& m, DeviceContext& device, Options options)
    : impl_(std::make_unique<Impl>()) {
    const bool pipeline = m.stages.stages() > 1;
    if (pipeline &&
        (device.size() != 2 || m.stages.layer_count() != m.layers.size() ||
         options.expert_parallel)) {
        throw std::invalid_argument("Mistral 5 PP2 does not support expert parallelism");
    }
    RankBinding bind(device, 0);
    if (m.flash) {
        impl_->core = std::make_unique<Core<Flash>>(m, device, std::move(options), 0, pipeline);
    } else {
        impl_->core = std::make_unique<Core<Nano>>(m, device, std::move(options), 0, pipeline);
    }
}

Executor::~Executor() = default;

void Executor::bind_cancellation(std::function<bool()> cancelled) {
    std::visit(
        [&](const auto& p) { p->bind_cancellation(std::move(cancelled)); }, impl_->core);
}

void Executor::clear_cancellation() noexcept {
    std::visit([](const auto& p) { p->clear_cancellation(); }, impl_->core);
}

const Options& Executor::options() const {
    return (*impl_)([](auto& p) -> const Options& { return p.options; });
}

std::uint32_t Executor::prompt_step() const {
    return (*impl_)([](auto& p) { return p.prompt_tokens(); });
}

std::size_t Executor::state_rank_count() const noexcept {
    return (*impl_)([](auto& p) { return p.next ? std::size_t(2) : std::size_t(1); });
}

std::uint64_t Executor::shared_bytes() const {
    return (*impl_)([](auto& p) {
        if (!p.next) { return p.shared; }
        // As with shared_positions(), zero means that this rank has no shared-room limit.
        if (p.shared == 0) { return p.next->shared; }
        if (p.next->shared == 0) { return p.shared; }
        return std::min(p.shared, p.next->shared);
    });
}

std::uint64_t Executor::shared_bytes(std::size_t rank) const {
    return (*impl_)([rank](auto& p) { return state_core(p, rank).shared; });
}

std::uint32_t Executor::shared_positions() const {
    return (*impl_)([](auto& p) {
        const auto first = shared_positions_of(p);
        if (!p.next) { return first; }
        const auto second = shared_positions_of(*p.next);
        // Zero means that rank has no shared-room limit, not that the other rank is unlimited.
        if (first == 0) { return second; }
        if (second == 0) { return first; }
        return std::min(first, second);
    });
}

std::uint32_t Executor::shared_positions(std::size_t rank) const {
    return (*impl_)([rank](auto& p) { return shared_positions_of(state_core(p, rank)); });
}

std::uint64_t Executor::context_bytes(std::uint32_t positions) const {
    return (*impl_)([&](auto& p) {
        const auto first = p.context_bytes(positions);
        return p.next ? std::max(first, p.next->context_bytes(positions)) : first;
    });
}

std::uint64_t Executor::context_bytes(std::size_t rank, std::uint32_t positions) const {
    return (*impl_)([&](auto& p) { return state_core(p, rank).context_bytes(positions); });
}

std::uint32_t Executor::backed_positions(std::uint32_t sequence) const {
    return (*impl_)([&](auto& p) {
        const auto first = p.sequences.at(sequence).kv.backed;
        return p.next ? std::min(first, p.next->sequences.at(sequence).kv.backed) : first;
    });
}

std::uint32_t Executor::backed_positions(std::size_t rank, std::uint32_t sequence) const {
    return (*impl_)([&](auto& p) {
        return state_core(p, rank).sequences.at(sequence).kv.backed;
    });
}

Memory Executor::rank_memory(std::size_t rank) const {
    return (*impl_)([rank](auto& p) {
        if (p.next) {
            if (rank > 1) { throw std::out_of_range("Mistral 5 PP2 rank out of range"); }
            const auto& selected = rank == 0 ? p : *p.next;
            RankBinding bind(p.device, selected.rank);
            Memory out = selected.memory;
            out.kv_backed_bytes = selected.kv_backed.load(std::memory_order_relaxed);
            if (selected.delivery) { out.experts = selected.delivery->memory(); }
            if (selected.exchange) { out.workspace_bytes += selected.exchange->device_bytes(rank); }
            return out;
        }
        Memory out;
        if (rank == 0) {
            out = p.memory;
            out.kv_backed_bytes = p.kv_backed.load(std::memory_order_relaxed);
            if (p.delivery) { out.experts = p.delivery->memory(); }
        } else {
            const auto& peer = p.peers.at(rank);
            out.workspace_bytes = peer.local.bytes + peer.intermediate.bytes +
                                  peer.workspace.bytes + p.holder_bytes(rank);
            if (peer.delivery) { out.experts = peer.delivery->memory(); }
        }
        if (p.exchange) { out.workspace_bytes += p.exchange->device_bytes(rank); }
        return out;
    });
}

Memory Executor::memory() const {
    return (*impl_)([this](auto& p) {
        auto out = rank_memory(0);
        const auto add_experts = [&](const Memory& peer) {
            const auto& m = peer.experts;
            out.experts.cache_bytes += m.cache_bytes;
            out.experts.bank_bytes += m.bank_bytes;
            out.experts.metadata_bytes += m.metadata_bytes;
            out.experts.pinned_bytes += m.pinned_bytes;
            out.experts.cache_slots += m.cache_slots;
            out.experts.experts += m.experts;
            out.experts.banks += m.banks;
            out.experts.lent_slots += m.lent_slots;
        };
        if (p.next) {
            const auto peer = rank_memory(1);
            out.kv_bytes            += peer.kv_bytes;
            out.kv_backed_bytes     += peer.kv_backed_bytes;
            out.host_kv_bytes       += peer.host_kv_bytes;
            out.workspace_bytes     += peer.workspace_bytes;
            out.drafter_bytes       += peer.drafter_bytes;
            out.trail_bytes         += peer.trail_bytes;
            out.vision_encode_bytes += peer.vision_encode_bytes;
            out.vision_window_bytes += peer.vision_window_bytes;
            out.vision_pinned_bytes += peer.vision_pinned_bytes;
            out.kv_pages         += peer.kv_pages;
            out.kv_page_bytes     = std::max(out.kv_page_bytes, peer.kv_page_bytes);
            out.kv_page_positions = out.kv_page_positions
                                        ? std::min(out.kv_page_positions, peer.kv_page_positions)
                                        : peer.kv_page_positions;
            out.kv_grows         = out.kv_grows || peer.kv_grows;
            add_experts(peer);
            return out;
        }
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            const auto peer = rank_memory(r);
            out.workspace_bytes += peer.workspace_bytes;
            add_experts(peer);
        }
        return out;
    });
}

cudaStream_t Executor::head_stream() const {
    return (*impl_)([](auto& p) { return p.stream; });
}

void Executor::check_experts() const {
    (*impl_)([](auto& p) {
        const auto check = [](const auto& self, const auto& core) -> void {
            if (core.delivery) { core.delivery->check(); }
            if (core.next) { self(self, *core.next); }
            for (std::size_t r = 1; r < core.peers.size(); ++r) {
                if (core.peers[r].delivery) { core.peers[r].delivery->check(); }
            }
        };
        check(check, p);
    });
}

ExpertDeliveryStats Executor::expert_stats() const {
    return (*impl_)([](auto& p) {
        ExpertDeliveryStats out;
        const auto add = [&](const auto& self, const auto& core) -> void {
            if (core.delivery) { out = out + core.delivery->stats(); }
            if (core.next) { self(self, *core.next); }
            for (std::size_t r = 1; r < core.peers.size(); ++r) {
                if (core.peers[r].delivery) { out = out + core.peers[r].delivery->stats(); }
            }
        };
        add(add, p);
        return out;
    });
}

ExpertRouteCounts Executor::expert_totals() const {
    return (*impl_)([](auto& p) {
        if (p.next) {
            ExpertRouteCounts out(p.global_model.banks.size());
            std::vector<unsigned char> seen(out.size(), 0);
            for (std::size_t i = 0; i < out.size(); ++i) {
                out[i].assign(p.global_model.banks[i].delivery.experts.size(), 0);
            }
            const auto merge = [&](const auto& core) {
                if (!core.delivery) { return; }
                if (core.model.bank_sources.size() != core.model.banks.size()) {
                    throw std::logic_error("Mistral 5 pipeline stage has no expert bank map");
                }
                const auto counts = core.delivery->totals();
                if (counts.size() != core.model.banks.size()) {
                    throw std::logic_error("Mistral 5 pipeline delivery returned the wrong layers");
                }
                merge_pipeline_expert_totals(out, core.model.bank_sources, counts, seen);
            };
            merge(p);
            merge(*p.next);
            return out;
        }
        if (!p.delivery) { return ExpertRouteCounts{}; }
        auto out = p.delivery->totals();
        // Under expert parallelism every device's counts at its experts' places.
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            if (!p.peers[r].delivery) { continue; }
            const auto first  = p.ranges[r].first;
            const auto counts = p.peers[r].delivery->totals();
            for (std::size_t layer = 0; layer < counts.size(); ++layer) {
                out[layer].resize(
                    std::max<std::size_t>(out[layer].size(), first + counts[layer].size()));
                for (std::size_t e = 0; e < counts[layer].size(); ++e) {
                    out[layer][first + e] += counts[layer][e];
                }
            }
        }
        return out;
    });
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> Executor::expert_ranges() const {
    return (*impl_)([](auto& p) { return p.ranges; });
}

std::string Executor::expert_cpu_description() const {
    return (*impl_)([](auto& p) {
        if (p.next) {
            std::string out;
            const auto add = [&](const auto& core) {
                if (!core.delivery) { return; }
                const auto description = core.delivery->cpu_description();
                if (description.empty()) { return; }
                if (!out.empty()) { out += "; "; }
                out += "rank " + std::to_string(core.rank) + ": " + description;
            };
            add(p);
            add(*p.next);
            return out;
        }
        return p.delivery ? p.delivery->cpu_description() : std::string{};
    });
}

void Executor::warm_up() {
    (*impl_)([&](auto& p) {
        using Run = std::remove_reference_t<decltype(p)>;
        p.load_prompt_kernels();
        for (std::uint32_t i = 0; i < options().sequences; ++i) { reset(i); }
        if (options().cuda_graphs) {
            CUDA_CHECK(p.wait_stream(p.stream));
            if (p.next) {
                RankBinding child(p.device, p.next->rank);
                CUDA_CHECK(p.next->wait_stream(p.next->stream));
            }
            const auto record = [&](auto&& body) {
                DecodeGraphDefinition definition;
                definition.capture(p.stream, body);
                DecodeGraphExecutable out;
                out.instantiate(definition);
                out.upload(p.stream);
                return out;
            };
            const int limit          = int(options().max_context);
            const auto drafts = std::max(
                {options().lookup_tokens, options().mtp_tokens, options().ngram_tokens});
            const std::uint32_t most = std::min(drafts + 1, Run::kGraphTokens);
            const auto slots = std::min(p.sequences.size(), p.graphs.size());
            for (std::size_t i = 0; i < slots; ++i) {
                auto& seq = p.sequences[i];
                auto& g   = p.graphs[i];
                // A steered graph reads the scales that set_lora() writes for this slot.
                for (const bool steered : {false, true}) {
                    if (steered && !options().lora) { break; }
                    p.set_steered(i, steered);
                    for (std::uint32_t n = 1; n <= most; ++n) {
                        const typename Run::Part part{&seq, 0, int(n),
                                                      n == 1 ? kernels::Trail{} : p.trail_at(0)};
                        if (p.next) {
                            (steered ? g.pipeline_steered : g.pipeline_plain).push_back(
                                p.capture_pipeline(typename Run::Parts(&part, 1), int(n), limit, int(n),
                                                   0));
                        } else {
                            (steered ? g.steered : g.plain).push_back(record([&] {
                                p.run(typename Run::Parts(&part, 1), int(n), limit, int(n), 0);
                            }));
                        }
                    }
                }
                p.set_steered(i, false);
                for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
                    const typename Run::Part alone{&seq, 0, 1, {}};
                    g.draft.push_back(record(
                        [&] { p.draft_step(typename Run::Parts(&alone, 1), int(j), limit); }));
                }
                if (slots < 2) { continue; }
                auto& peer = p.sequences[i ^ 1U];
                for (const int width : {1, 2}) {
                    const bool verify = width == 2;
                    if (verify && options().trail_rows < 2) { continue; }
                    // One rejected draft per sequence needs two distinct rollback rows.
                    const std::array<typename Run::Part, 2> parts{{
                        {&seq, 0, width, verify ? p.trail_at(0) : kernels::Trail{}},
                        {&peer, width, width, verify ? p.trail_at(seq.recurrence.bytes)
                                                    : kernels::Trail{}},
                    }};
                    if (p.next) {
                        (verify ? g.pipeline_pair_verify : g.pipeline_pair_decode) =
                            p.capture_pipeline(parts, 2 * width, limit, 2 * width, 0);
                    } else {
                        (verify ? g.pair_verify : g.pair_decode) = record([&] {
                            p.run(parts, 2 * width, limit, 2 * width, 0);
                        });
                    }
                }
            }
            CUDA_CHECK(p.wait_stream(p.stream));
            if (p.next) {
                RankBinding child(p.device, p.next->rank);
                CUDA_CHECK(p.next->wait_stream(p.next->stream));
            }
        }
        if (p.next) {
            p.prime_stage_delivery();
            p.next->prime_stage_delivery();
            return;
        }
        if (!p.delivery) { return; }
        const auto& profile = options().profile;
        if (p.ranges.empty()) {
            p.delivery->prime(profile ? &*profile : nullptr);
            return;
        }
        // Each device's slice of the routing profile.
        for (std::size_t r = 0; r < p.ranges.size(); ++r) {
            std::optional<ExpertRouteCounts> slice;
            if (profile) {
                slice.emplace();
                for (const auto& layer : *profile) {
                    slice->emplace_back(layer.begin() + p.ranges[r].first,
                                        layer.begin() + p.ranges[r].second);
                }
            }
            RankBinding bind(p.device, r);
            (r ? *p.peers[r].delivery : *p.delivery).prime(slice ? &*slice : nullptr);
        }
    });
}

bool Executor::paged_kv() const noexcept {
    return (*impl_)([](auto& p) {
        return p.pages != nullptr || (p.next && p.next->pages != nullptr);
    });
}

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return (*impl_)([](auto& p) {
        const auto first = p.pages ? p.pages->pages() : 0U;
        return p.next ? first + (p.next->pages ? p.next->pages->pages() : 0U) : first;
    });
}

std::uint32_t Executor::kv_pool_pages(std::size_t rank) const {
    return (*impl_)([rank](auto& p) {
        const auto& core = state_core(p, rank);
        return core.pages ? core.pages->pages() : 0U;
    });
}

std::uint32_t Executor::pages_for(std::uint32_t slot, std::uint32_t tokens) const {
    return (*impl_)([&](auto& p) {
        const auto first = p.pages ? p.pages->pages_for(slot, tokens) : 0U;
        return p.next ? std::max(first, p.next->pages ? p.next->pages->pages_for(slot, tokens) : 0U)
                      : first;
    });
}

std::uint32_t Executor::pages_for(std::size_t rank, std::uint32_t slot,
                                  std::uint32_t tokens) const {
    return (*impl_)([&](auto& p) {
        const auto& core = state_core(p, rank);
        return core.pages ? core.pages->pages_for(slot, tokens) : 0U;
    });
}

std::uint32_t Executor::held_pages(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) {
        const auto first = p.pages ? p.pages->held(slot) : 0U;
        return p.next ? first + (p.next->pages ? p.next->pages->held(slot) : 0U) : first;
    });
}

std::uint32_t Executor::held_pages(std::size_t rank, std::uint32_t slot) const {
    return (*impl_)([&](auto& p) {
        const auto& core = state_core(p, rank);
        return core.pages ? core.pages->held(slot) : 0U;
    });
}

bool Executor::reserve_pages(std::uint32_t slot, std::uint32_t tokens) {
    return (*impl_)([&](auto& p) {
        if (!p.pages || (p.next && !p.next->pages)) { return false; }
        // Preflight every rank before the first map. After this point the engine thread owns the
        // grants, so a false result would be an invariant violation rather than an admission
        // retry that could leave rank zero ahead of rank one.
        if (!p.pages->can_reserve(slot, tokens) ||
            (p.next && !p.next->pages->can_reserve(slot, tokens))) {
            return false;
        }
        RankBinding bind(p.device, p.rank);
        if (!p.pages->reserve(slot, tokens, p.stream)) {
            throw std::logic_error("Mistral 5: KV page preflight changed before reservation");
        }
        if (p.next) {
            RankBinding child(p.device, p.next->rank);
            if (!p.next->pages->reserve(slot, tokens, p.next->stream)) {
                throw std::logic_error("Mistral 5: KV page preflight changed before reservation");
            }
        }
        return true;
    });
}

void Executor::trim_pages(std::uint32_t slot, std::uint32_t tokens) {
    (*impl_)([&](auto& p) { p.trim_pages_all(slot, tokens); });
}

void Executor::set_media(std::uint32_t slot, const qwen3_5::PreparedPromptData& prompt) {
    (*impl_)([&](auto& p) {
        auto& seq           = p.sequences.at(slot);
        seq.items           = prompt.vision_items;
        seq.payloads        = prompt.media_payloads;
        seq.next_image      = 0;
        seq.encoded         = false;
        seq.timed           = false;
        seq.prior_vision_ms = 0;
    });
}

double Executor::vision_seconds(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) {
        const auto& seq = p.sequences.at(slot);
        return seq.timed ? (seq.prior_vision_ms + seq.vision_timer->elapsed_ms()) / 1000.0 : 0.0;
    });
}

void Executor::reset(std::uint32_t slot, bool keep_pages) {
    (*impl_)([&](auto& p) { p.reset_sequence(slot, keep_pages); });
}

std::uint32_t Executor::position(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) { return p.sequences.at(slot).position; });
}

void Executor::set_lora(std::uint32_t slot, std::span<const float> scales,
                        const std::array<std::uint64_t, 2>& key) {
    (*impl_)([&](auto& p) {
        const auto& lora           = p.options.lora;
        const std::size_t adapters = lora ? lora->adapters : 0;
        const auto nonzero         = [](float scale) { return scale != 0.f; };
        const bool steers          = std::any_of(scales.begin(), scales.end(), nonzero);
        if (scales.size() > adapters &&
            std::any_of(scales.begin() + std::ptrdiff_t(adapters), scales.end(), nonzero)) {
            throw std::invalid_argument("Mistral 5 was started without these LoRA adapters");
        }
        // The copy from pageable memory is staged on each rank's own stream before its next call.
        p.set_lora_scales(slot, scales, key, steers);
    });
}

std::array<std::uint64_t, 2> Executor::lora_key(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) { return p.sequences.at(slot).lora; });
}

void Executor::forward(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t) {
    (*impl_)([&](auto& p) {
        ScopedPipelinePrompt prompt_scope(p.prompting, true);
        p.prompt(slot, input, rows);
    });
}

void Executor::score(std::uint32_t slot, Tokens input, std::size_t first, const LogitRows& take) {
    // forward() and logits() nest inside this operation; the recursive gate keeps PP2's complete
    // scoring call serialized with generation calls.
    (*impl_)([&](auto&) {
        score_chunks(input, std::min(kMaxLogitRows, options().prefill_chunk), {&take, first},
                     [&](Tokens part, std::uint32_t rows) {
                         forward(slot, part, rows);
                         return rows ? logits(rows) : Tensor{};
                     });
    });
}

void Executor::forward_branches(std::uint32_t slot, Tokens input, Indices lengths) {
    (*impl_)([&](auto& p) {
        const auto at = p.sequences.at(slot).position;
        p.branch_save(slot);
        const auto sealed = p.sequences.at(slot).sealed;
        std::uint32_t row = 0;
        for (auto n : lengths) {
            p.prompt(slot, input.first(n), 1, row++);
            p.branch_restore(slot, at, sealed);
            input = input.subspan(n);
        }
    });
}

void Executor::forward_prompt_branches(std::uint32_t slot, Tokens prompt, Tokens input,
                                       Indices lengths) {
    (*impl_)([&](auto&) {
        forward(slot, prompt, 0);
        forward_branches(slot, input, lengths);
    });
}

void Executor::forward_pieces(std::span<const Piece> pieces) {
    (*impl_)([&](auto& p) {
        std::uint32_t row = 0;
        ScopedPipelinePrompt prompt_scope(p.prompting, true);
        for (const auto& piece : pieces) {
            p.prompt(piece.sequence, piece.tokens, piece.logits ? 1 : 0, row);
            row += piece.logits;
        }
    });
}

void Executor::decode(Indices slots, Tokens input) {
    (*impl_)([&](auto& p) {
        p.together(slots, input, std::vector<std::uint32_t>(slots.size(), 1), false);
    });
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (!rows || rows > kMaxLogitRows) {
        throw std::invalid_argument("Invalid Mistral 5 logit rows");
    }
    return (*impl_)(
        [&](auto& p) { return Tensor(p.logits.p, DType::BF16, {vocab, int(rows)}); });
}

void Executor::draft(Indices slots, Tokens anchors, std::uint32_t steps, std::span<int> drafts,
                     std::span<float> confidence, float floor, bool joint) {
    (*impl_)([&](auto& p) {
        const std::size_t most = p.draft_rows();
        for (std::size_t i = 0; i < slots.size(); i += most) {
            const std::size_t n = std::min(most, slots.size() - i);
            p.propose(slots.subspan(i, n), anchors.subspan(i, n), int(steps),
                      drafts.data() + i * steps, confidence.data() + i * steps, floor, joint);
        }
    });
}

void Executor::verify(Indices slots, Tokens input, Indices widths,
                      std::span<const ops::SamplingConfig> sampling) {
    (*impl_)([&](auto& p) {
        p.prepare_verification(slots, widths);
        if (p.next) { p.next->prepare_verification(slots, widths); }
        const bool fused = p.next && !slots.empty() && p.options.fused_verify_head &&
                           p.verify_ready && sampling.size() == slots.size() &&
                           std::all_of(sampling.begin(), sampling.end(),
                                       [](const ops::SamplingConfig& config) {
                                           return kernels::fused_verify_sampling(config.temperature,
                                                                                 config.top_k);
                                       });
        p.fused_verify_active = fused;
        try {
            p.together(slots, input, widths, true);
        } catch (...) {
            p.fused_verify_active = false;
            throw;
        }
        p.fused_verify_active = false;
    });
}

void Executor::commit(Indices slots, Indices kept) {
    (*impl_)([&](auto& p) {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            p.commit_sequence(slots[i], kept[i]);
        }
    });
}

void Executor::hold(std::uint32_t slot, std::uint32_t at) {
    (*impl_)([&](auto& p) { p.hold_sequence(slot, at); });
}

bool Executor::rewind(std::uint32_t slot, std::uint32_t n) {
    if (n == 0) { return true; }
    return (*impl_)([&](auto& p) { return p.rewind_sequence(slot, n); });
}

std::uint32_t Executor::rewind_reach(std::uint32_t slot, std::uint32_t position) const {
    return (*impl_)([&](auto& p) -> std::uint32_t {
        const auto& s = p.sequences.at(slot);
        // hold() keeps the state wherever the sequence stands when a hold begins, so a hold may
        // begin at its position or later; an earlier one only where hold() kept it.
        const bool keeps = s.held.p != nullptr && (position >= s.position || s.held_at == position ||
                                                   s.hold_wanted == position);
        return keeps ? p.options.max_context : 0;
    });
}


void Executor::snapshot(std::uint32_t slot, Snapshot& at) {
    (*impl_)([&](auto& p) {
        const auto& sequence = p.sequences.at(slot);
        at.position = sequence.position;
        at.lora = sequence.lora;
        // Both ranks back and seal the state before copying its edge rings and recurrence.
        p.back_sequence(slot, at.position);
        p.snapshot_state(slot);
    });
}

void Executor::restore(std::uint32_t slot, const Snapshot& at) {
    (*impl_)([&](auto& p) {
        if (at.position > p.options.max_context) {
            throw std::invalid_argument("Mistral 5 snapshot position is out of range");
        }
        // A restore may follow a trim or a reset that kept pages; back both ranks before the
        // checkpoint's sealed pages and edge ring become live again.
        p.back_sequence(slot, at.position);
        p.restore_state(slot, at);
    });
}

std::uint64_t Executor::image_bytes(std::uint32_t at) const {
    return (*impl_)([&](auto& p) -> std::uint64_t { return p.image_layout(at).bytes; });
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return (*impl_)([&](auto& p) -> std::uint64_t {
        return p.image_layout(position).stable_bytes;
    });
}

std::uint32_t Executor::take_image_floor(std::uint32_t slot) {
    return (*impl_)([&](auto& p) { return p.take_image_floor(slot); });
}

Snapshot Executor::save_image(std::uint32_t slot, const Snapshot* at,
                              std::span<std::byte* const> pages, std::size_t page_bytes,
                              std::size_t first) {
    return (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        const auto n = at ? at->position : s.position;
        if (n > p.options.max_context) {
            throw std::invalid_argument("Mistral 5 context image position is out of range");
        }
        // The image reads KV rows on both ranks. Back them before sealing or copying, including
        // when `at` is an older snapshot and n is below the live position.
        p.back_sequence(slot, n);
        p.prepare_image(slot, n, at != nullptr);
        copy_image(p, slot, n, at != nullptr, pages, page_bytes, false, first);
        return Snapshot{n, at ? at->lora : s.lora};
    });
}

void Executor::load_image(std::uint32_t slot, const Snapshot& at, std::span<std::byte* const> pages,
                          std::size_t page_bytes) {
    (*impl_)([&](auto& p) {
        if (at.position > p.options.max_context) {
            throw std::invalid_argument("Mistral 5 context image position is out of range");
        }
        p.back_sequence(slot, at.position);
        copy_image(p, slot, at.position, false, pages, page_bytes, true);
        p.finish_load(slot, at);
    });
}

} // namespace ninfer::models::mistral5

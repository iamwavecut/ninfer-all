#include "models/hy4_flash/executor.h"

#include "core/cpu_spin_pool.h"
#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/host_copy.h"
#include "core/image_blocks.h"
#include "core/pinned_memory.h"
#include "core/prompt_span.h"
#include "core/qtype.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/hy4_flash/cpu_experts.h"
#include "models/hy4_flash/kernels.h"
#include "models/hy4_flash/vision.h"
#include "models/expert_bank_formats.h"
#include "models/kv_page_pool.h"
#include "models/score_rows.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/ngram_rows.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/linear/stq/orbit_rows.h"
#include "ops/moe_experts/dense_rows.h"
#include "ops/moe_experts/stq_products.h"
#include "ops/moe_experts/stq_rows.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::hy4_flash {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign = 256;
constexpr int kMaxDecodeGraphT = 8;
// The widest call whose attention splits each head's keys over several blocks.
constexpr int kSplitTokens = 8;
// The most prompt chunks a span runs block by block (Executor::prompt_step).
constexpr std::uint32_t kSpanChunks = 8;

constexpr int attention_splits(bool sliding) { return sliding ? 8 : 16; }

std::size_t round_up(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

const float* fp32_ptr(const Model& model, WeightId id, std::int64_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {std::int32_t(count)});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

struct LinearMatrix {
    bool is_bf16 = false;
    bool is_stq  = false;
    Weight w;
    const __nv_bfloat16* bf16 = nullptr;
    int rows = 0, k = 0;
    std::int64_t row_bytes = 0;
    gguf::GgmlType ggml{};
};

LinearMatrix bind_linear(const Model& model, WeightId id, bool has_use = true) {
    LinearMatrix m;
    const auto& bw = model.weight(id);
    m.w = has_use ? ops::prepare_linear_weight(model.input(id)).weight : native_weight(bw.view);
    m.rows = m.w.n;
    m.k    = m.w.k;
    if (m.w.qtype == QType::BF16) {
        m.is_bf16   = true;
        m.row_bytes = std::int64_t(m.k) * 2;
        m.bf16    = reinterpret_cast<const __nv_bfloat16*>(m.w.qdata);
    } else if (is_gguf(m.w.qtype)) {
        m.ggml      = ops::detail::gguf_type(m.w.qtype);
        const auto b = gguf_block_shape(m.w.qtype);
        m.row_bytes = std::int64_t(m.k / b.elements) * b.bytes;
    } else if (is_stq(m.w.qtype)) {
        m.is_stq = true;
    } else {
        throw std::invalid_argument(bw.name +
                                    ": Hy4-Flash supports GGUF block, STQ or BF16 matrices");
    }
    return m;
}

// The fused key and value rows of a draft layer, STQ or BF16, over latents in `basis`.
LinearMatrix bind_latent_rows(const Model& model, WeightId id,
                              const std::optional<qwen3_5::RpbhUse>& basis) {
    LinearMatrix m = bind_linear(model, id, false);
    if (!m.is_bf16 && !m.is_stq) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as STQ or BF16 rows");
    }
    if (basis) { m.w.rpbh = model.input_basis(*basis, 0); }
    return m;
}

// A matrix that is read by rows, whose STQ rows lie in `basis`.
LinearMatrix bind_rows(const Model& model, WeightId id,
                       const std::optional<qwen3_5::RpbhUse>& basis) {
    LinearMatrix m = bind_linear(model, id, false);
    if (m.is_stq != basis.has_value()) {
        throw std::invalid_argument(
            model.weight(id).name +
            ": STQ rows, and no others, need the RPBH tables of their basis");
    }
    if (basis) { m.w.rpbh = model.input_basis(*basis, 0); }
    return m;
}

// A buffer, or a part of one that holds it.
struct Region {
    void* p           = nullptr;
    std::size_t bytes = 0;

    Region() = default;

    Region(const DeviceBuffer& whole) : p(whole.p), bytes(whole.bytes) {}
};

// Regions of one allocation. Each lives from step `first` to step `last` of a block, and those
// whose steps meet share no bytes.
class RegionPlan {
public:
    void add(Region& region, std::size_t bytes, int first, int last) {
        region.bytes = round_up(std::max<std::size_t>(bytes, 256), kAlign);
        items_.push_back({&region, first, last, 0});
    }

    // Gives every region its offset, the largest first, and returns the bytes they need.
    [[nodiscard]] std::size_t pack() {
        std::ranges::stable_sort(items_, std::ranges::greater{},
                                 [](const Item& item) { return item.region->bytes; });
        std::size_t total = 0;
        for (std::size_t i = 0; i < items_.size(); ++i) {
            Item& item = items_[i];
            for (bool moved = true; moved;) {
                moved = false;
                for (std::size_t j = 0; j < i; ++j) {
                    const Item& other = items_[j];
                    if (other.first <= item.last && item.first <= other.last &&
                        other.offset < item.offset + item.region->bytes &&
                        item.offset < other.offset + other.region->bytes) {
                        item.offset = other.offset + other.region->bytes;
                        moved       = true;
                    }
                }
            }
            total = std::max(total, item.offset + item.region->bytes);
        }
        return total;
    }

    void bind(void* base) const {
        for (const Item& item : items_) {
            item.region->p = static_cast<std::byte*>(base) + item.offset;
        }
    }

private:
    struct Item {
        Region* region;
        int first, last;
        std::size_t offset;
    };

    std::vector<Item> items_;
};

std::vector<float> rope_freq(int dim, float base) {
    std::vector<float> f(std::size_t(dim) / 2);
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = 1.0F / std::pow(base, float(2 * i) / float(dim));
    }
    return f;
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash executor: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

struct PreparedIhc {
    const float* fn    = nullptr;
    const float* base  = nullptr;
    const float* scale = nullptr;
};

struct PreparedLayer {
    bool is_swa    = false;
    bool is_dense  = false;
    int heads      = 0;
    int sparse_idx = -1;
    int swa_idx    = -1;
    int engram_idx = -1;
    int moe_idx    = -1;

    PreparedIhc hc_attn, hc_ffn;
    const float* input_norm          = nullptr;
    const float* post_attention_norm = nullptr;
    const float* ffn_norm            = nullptr;
    const float* post_ffw_norm       = nullptr;

    LinearMatrix q_a, q_b, kv_a_mqa, gate, output;
    LinearMatrix k_b, v_b; // or, in STQ rows, a head's keys and values in kv_b
    LinearMatrix kv_b;
    const float* q_a_norm  = nullptr;
    const float* kv_a_norm = nullptr;
    const float* sinks     = nullptr;

    // Sparse indexer
    LinearMatrix idx_q_b, idx_k;
    const float* idx_k_norm     = nullptr;
    const float* idx_proj       = nullptr;
    const float* idx_comp_value = nullptr;
    const float* idx_comp_gate  = nullptr;
    const float* idx_comp_ape   = nullptr;
    const float* idx_comp_norm  = nullptr;

    // Engram
    LinearMatrix eng_kv;
    const float* eng_kv_b        = nullptr;
    const float* eng_gate        = nullptr;
    const float* eng_lookup_norm = nullptr;
    const float* eng_pre_gamma   = nullptr;
    const float* eng_hc_scale    = nullptr;

    // Dense MLP
    LinearMatrix mlp_gate, mlp_up, mlp_down;

    // Latent MoE
    const float* router      = nullptr;
    const float* router_bias = nullptr;
    LinearMatrix routed_down, routed_up;
    LinearMatrix shared_gate, shared_up, shared_down;
    models::ExpertBankFormats exp;
    // STQ experts, by device rank: the input bases and the widths of the [gate; up] and the down
    // rows.
    struct StqWidths {
        ops::StqExpertWidths gate_up, down;
    };
    std::vector<RpbhInput> gate_up_basis, down_basis;
    std::vector<StqWidths> stq_widths;
    DeviceBuffer exp_tables; // device-resident single GPU: [4 * E] (gate, up, gate_up, down)
    // Expert-parallel per rank tables and held masks
    std::vector<DeviceBuffer> rank_tables;
    std::vector<DeviceBuffer> rank_held;
};

// A sparse layer's context-sized cache of every sequence: owned whole, or the shared KV page pool's
// granules as far as each sequence's grant reaches.
struct KvPlane {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;

    KvPlane() = default;
    KvPlane(std::size_t bytes, const KvPagePool* pool) {
        if (pool != nullptr) {
            region = GrowableRegion(bytes, pool->region_options());
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            p     = owned.p;
        }
    }
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    TextConfig cfg;
    cudaStream_t stream = nullptr;

    LinearMatrix token_embedding, output_head;
    const float* final_norm    = nullptr;
    const float* hc_head_fn    = nullptr;
    const float* hc_head_base  = nullptr;
    const float* hc_head_scale = nullptr;
    std::vector<PreparedLayer> layers;

    DeviceBuffer freq_sparse, freq_swa;

    // Per-layer KV & Indexer caches (across all sequences)
    int swa_ring   = 0;
    int tail_ring  = 0;
    int max_pools  = 0;
    int lat_dim    = 0;
    std::vector<DeviceBuffer> swa_caches;       // [swa_layers] of [S][swa_ring][lat_dim] F16
    std::vector<DeviceBuffer> swa_checkpoints;  // [swa_layers] of [S][swa_ring][lat_dim] F16
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes) behind the sparse layers'
    // caches, which give their granules back to it before it goes.
    std::unique_ptr<KvPagePool> pages;
    std::vector<KvPlane> sparse_caches;         // [sparse_layers] of [S][max_ctx][lat_dim] F16
    std::vector<KvPlane> pool_caches;           // [sparse_layers] of [S][max_pools][idx_dim] F16
    std::vector<DeviceBuffer> tail_iv, tail_ig; // [sparse_layers] of [S][tail_ring][idx_dim] F32
    std::vector<DeviceBuffer> cp_tail_iv, cp_tail_ig;
    // One sequence's tails at the prompt's end while the branches of a read run from there, so its
    // checkpoint stays what snapshot() left: every sparse layer's iv, then its ig.
    DeviceBuffer branch_tails;

    // Sequence states
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> rewind_floors;
    ImageFloors image_floors;
    std::vector<EngramHasher::History> histories;
    std::vector<EngramHasher::Ledger> ledgers;
    std::vector<std::uint32_t> verify_widths;
    std::vector<std::uint32_t> verify_seqs;
    std::vector<std::int32_t> verify_tokens;
    std::vector<EngramHasher::History> verify_histories;

    // Engram
    std::unique_ptr<EngramHasher> hasher;
    std::unique_ptr<qwen4_exp::NgramTableReader> engram_reader;
    std::uint32_t engram_row_bytes = 0;
    std::unique_ptr<PinnedHostBuffer> h_engram_raw;
    std::unique_ptr<PinnedHostBuffer> h_engram_valid;
    DeviceBuffer d_engram_raw;
    DeviceBuffer d_engram_tables; // ops::ngram_step_table of each Engram block, for unequal rows
    DeviceBuffer d_engram_valid;
    std::vector<std::uint64_t> h_engram_ids;

    // Host/Disk ExpertDelivery + CPU experts
    std::unique_ptr<CpuExperts> cpu_experts;
    std::unique_ptr<ExpertDelivery> delivery;
    DeviceBuffer d_cpu_input_buf;
    // Prompt spans (forward_span): the most tokens the staging takes for one (0: spans off), the
    // planned span (0: off), and its rows' memory, borrowed from an elastic expert cache for each
    // span or else kept in span_rows.
    std::uint32_t span_capacity = 0, span_tokens = 0;
    bool span_borrow = false;
    DeviceBuffer span_rows;

    // Workspace buffers (sized for max_T = prefill_chunk)
    int max_t = 0;
    DeviceBuffer d_tokens, d_positions, d_sequences, d_slots;
    DeviceBuffer d_h;           // [max_t][hc][H] F32
    // --interleave-prompts: the paused prompt's residual streams and Engram rows (and valid
    // flags) live outside the shared buffers that nested work rewrites.
    DeviceBuffer pause_h, pause_engram_raw, pause_engram_valid;
    DeviceBuffer d_hc_scratch;  // ihc_mix_scratch
    DeviceBuffer d_pre, d_post; // [max_t][hc] F32
    DeviceBuffer d_norm_bf16;   // [max_t][H] BF16
    DeviceBuffer d_norm_f32;    // [max_t][H] F32
    DeviceBuffer d_guard_bf16;  // [max_t][max_k] BF16 (scratch for f16-sum guarded inputs)
    DeviceBuffer d_guard_scale; // [max_t] F32
    DeviceBuffer d_ones;        // [max_t] F32 filled with 1.0f once for unguarded CPU experts
    DeviceBuffer d_mat_act;     // GGUF vector/matrix activation scratch
    DeviceBuffer d_mat_fixup;   // GGUF MMQ stream-k fixup
    DeviceBuffer d_dequant;     // BF16 dequant scratch (also used for k_b / v_b)
    // The regions below lie in d_regions, where those that a block never needs at once overlap. A
    // block leaves nothing in them.
    DeviceBuffer d_regions;
    // Attention buffers
    DeviceBuffer d_q_a;         // [max_t][q_lora] F32
    DeviceBuffer d_q_a_bf16;    // [max_t][q_lora] BF16
    Region d_q_b;               // [max_t][max_nh * qk_dim] F32
    Region d_q_nope_bf16;       // [max_t][max_nh * qk_nope] BF16
    Region d_q_pe;              // [max_t][max_nh * qk_rope] F32
    Region d_q_abs;             // [max_t][max_nh * kv_lora] F32
    Region d_q_packed;          // [max_t][max_nh * lat_dim] F16
    DeviceBuffer d_kv_pe;       // [max_t][lat_dim] F32
    Region d_attn_lat;          // [max_t][max_nh * kv_lora] BF16
    DeviceBuffer d_attn_partial;
    Region d_attn_v;            // [max_t][max_nh * v_dim] F32
    Region d_attn_gate;         // [max_t][max_nh * v_dim] F32
    Region d_attn_gated;        // [max_t][max_nh * v_dim] BF16
    DeviceBuffer d_sub_out;     // [max_t][H] F32
    // Indexer buffers
    Region d_idx_q;             // [max_t][idx_heads * idx_dim] F32
    DeviceBuffer d_idx_k;       // [max_t][idx_dim] F32
    DeviceBuffer d_idx_iv;      // [max_t][idx_dim] F32
    DeviceBuffer d_idx_ig;      // [max_t][idx_dim] F32
    DeviceBuffer d_idx_w;       // [max_t][idx_heads] F32
    Region d_idx_scores;        // [max_t][max_pools] F32
    Region d_vis_pos;           // [max_t][top_k] I32
    DeviceBuffer d_vis_count;   // [max_t] I32
    // Engram buffers
    Region d_eng_rows; // [max_t][n_cols * head_dim] BF16
    Region d_eng_kv;   // [max_t][(hc+1) * H] F32
    // FFN / MoE buffers
    Region d_dense_gate, d_dense_up;   // [max_t][intermediate] F32
    Region d_dense_mid;                // [max_t][intermediate] BF16
    Region d_shared_gate, d_shared_up; // [max_t][shared] F32
    Region d_shared_mid;               // [max_t][shared] BF16
    DeviceBuffer d_router_lg;   // [max_t][num_experts] F32
    DeviceBuffer d_exp_ids;     // [max_t][top_k] I32
    DeviceBuffer d_exp_wt;      // [max_t][top_k] F32
    DeviceBuffer d_routed_in;   // [max_t][exp_lat] F32
    DeviceBuffer d_routed_bf16; // [max_t][exp_lat] BF16
    DeviceBuffer d_moe_route;   // moe_sort_routes workspace
    Region d_moe_gu_out;        // [max_t * top_k][2 * moe_inter] F32
    Region d_moe_mid_bf16;      // [max_t * top_k][moe_inter] BF16
    Region d_moe_dn_out;        // [max_t * top_k][exp_lat] F32
    Region d_moe_fixed;         // [max_t][exp_lat] U64
    DeviceBuffer d_moe_lat_f32; // [max_t][exp_lat] F32
    DeviceBuffer d_moe_lat_bf16;// [max_t][exp_lat] BF16
    Region d_moe_up_f32;        // [max_t][H] F32
    Region d_shared_f32;        // [max_t][H] F32
    // Expert parallelism: the exchange, rank 0's packed input of a call and its filtered ids, and
    // every other rank's scratch.
    std::unique_ptr<ExpertParallelExchange> expert_exchange;

    // Offsets behind the latent rows [T][exp_lat] BF16: the routes, their weights and the guard's
    // factors.
    struct ExpertInput {
        std::size_t ids = 0, weights = 0, guard = 0, bytes = 0;
    };

    [[nodiscard]] ExpertInput expert_input(int t) const {
        const std::size_t pairs = std::size_t(t) * cfg.top_k_experts * 4;
        ExpertInput out;
        out.ids     = round_up(std::size_t(t) * cfg.expert_latent_size * 2, kAlign);
        out.weights = out.ids + round_up(pairs, kAlign);
        out.guard   = out.weights + round_up(pairs, kAlign);
        out.bytes   = out.guard + std::size_t(t) * 4;
        return out;
    }

    DeviceBuffer expert_pack, own_ids;
    std::vector<DeviceBuffer> rank_act, rank_route, rank_gu, rank_mid, rank_dn;

    // The buffers a rank's part of a MoE call runs in.
    struct ExpertScratch {
        Region route, act, gate_up, middle, down;
    };

    // Experts in host memory or files over several devices: every rank serves the experts
    // [first, second) of each block through a delivery of its own, whose tables hold those alone.
    // Rank 0's is `delivery`. Empty on one device.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> expert_ranges;

    struct ExpertPeer {
        std::unique_ptr<CpuExperts> cpu; // outlives the delivery, whose service calls it
        std::unique_ptr<ExpertDelivery> delivery;
        DeviceBuffer cpu_input;
    };

    std::vector<ExpertPeer> expert_peers; // by rank; rank 0's is unused
    // Output logits
    static constexpr int kLogitTmpChunk = 32;
    DeviceBuffer d_head_in;     // [kMaxLogitRows][H] BF16
    DeviceBuffer d_logits_bf16; // [kMaxLogitRows][vocab] BF16
    DeviceBuffer d_logits_tmp;  // [kLogitTmpChunk][vocab] F32 (only for wide non-BF16 output_head)
    // Pinned host staging for async token/position/sequence copies (3 * max_t * i32)
    std::unique_ptr<PinnedHostBuffer> h_meta;
    // Recorded after a call's copies out of h_meta and the Engram buffers: the next call rewrites
    // them only once those copies have run (a prompt chunk that keeps no logits is not
    // synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;

    // CUDA graphs of decode and verification calls, keyed by their rows (1..kMaxDecodeGraphT).
    struct GraphEntry {
        bool eager = false;
        DecodeGraphDefinition def;
        DecodeGraphExecutable exec;
        bool warmed = false; // the calls ran once without it
    };
    std::map<int, GraphEntry> decode_graphs;

    // A graph launched since the stream was last waited for may wait on the device for the experts'
    // host service.
    bool graph_waits = false;

    ExpertDeliveryStats startup_stats; // what the warm-up delivered

    struct DraftLayer {
        const float* input_norm          = nullptr;
        const float* post_attention_norm = nullptr;
        const float* ffn_norm            = nullptr;
        const float* q_a_norm            = nullptr;
        const float* kv_a_norm           = nullptr;
        const float* sinks               = nullptr;
        LinearMatrix q_a, q_b, kv_a_mqa, gate, output, kv_b;
        LinearMatrix mlp_gate, mlp_up, mlp_down;
        int target = 0; // the sparse layer whose cache it reads (PreparedLayer::sparse_idx)
        int place  = 0; // of that layer's choice in a selection
    };

    // The draft model (Model::dfly2()) and what the target leaves it. A selection holds, for each
    // target layer that a draft layer reads, the count and the positions its indexer chose for one
    // token (d_vis_count, d_vis_pos).
    struct Drafter {
        static constexpr std::uint32_t kNowhere = ~0U;

        Dfly2Config cfg;
        const float *embedding_norm = nullptr, *hidden_norm = nullptr, *gates = nullptr;
        const float *final_norm = nullptr, *pair_hidden_norm = nullptr, *pair_embedding_norm = nullptr;
        const float *slot_scale = nullptr, *confidence_weight = nullptr, *confidence_bias = nullptr;
        LinearMatrix projection, correction_gate, correction_up, correction_down, correction_output;
        std::vector<DraftLayer> layers;
        std::vector<int> place_of; // of each target block in a selection, or -1
        int domain          = 0;   // the tokens it may draft
        int sequences       = 0;   // of one call, at most
        int choice          = 0;   // I32 values of one layer's choice, 1 + index_topk
        std::int64_t select = 0;   // I32 values of one selection
        int call_rows       = 0;
        DeviceBuffer call_selections; // [call_rows][select]: those of the target's last call
        DeviceBuffer selections;      // [sequences of the executor][select]
        DeviceBuffer hidden;          // [sequences of the executor][H] BF16, the head's inputs
        std::vector<std::uint32_t> at; // the position both belong to, kNowhere without them
        // I32 [5][rows]: tokens, positions, the last one read, sequences, row numbers; then the
        // sequence of each block.
        DeviceBuffer d_inputs;
        DeviceBuffer d_ids;            // I32 [1 + drafts][sequences]
        DeviceBuffer d_confidence;     // FP32 [drafts][sequences]
        std::unique_ptr<PinnedHostBuffer> h_inputs, h_outputs;
        std::unique_ptr<CudaCompletionEvent> copied;
        // With sampled_drafts: a SamplingConfig a row, then the rows' first keys (I32).
        DeviceBuffer d_samplers;
        std::unique_ptr<PinnedHostBuffer> h_samplers;
        std::unique_ptr<WorkspaceArena> sampling;
        std::map<int, GraphEntry> graphs; // by the sequences of a call, negative where it samples
    };

    std::unique_ptr<Drafter> drafter;

    // The vision tower, which encodes in d_regions between the target's calls, an image's patches
    // or rows on the device, and the images of the prompt call under way.
    std::unique_ptr<VisionTower> tower;
    DeviceBuffer d_media;
    std::span<const ImageRows> step_images;
    // With image_cells: where each sequence's prompt holds images, and a call's rotary positions
    // (kernels::RopeAxes; the draft model's apart).
    std::vector<ImagePositions> image_positions;
    DeviceBuffer d_axes, d_draft_axes;
    std::unique_ptr<PinnedHostBuffer> h_axes, h_draft_axes;

    std::uint64_t kv_bytes_total        = 0;
    std::uint64_t workspace_bytes_total = 0;
    std::uint64_t drafter_bytes         = 0;

    // The most drafts a verification takes per sequence.
    [[nodiscard]] std::uint32_t verify_drafts() const noexcept {
        return std::max(options.draft_tokens, options.lookup_tokens);
    }

    Impl(const Model& m, DeviceContext& dev, ExecutorOptions opts)
        : model(m), device(dev), options(std::move(opts)), cfg(m.config()) {
        device.activate_rank(0);
        stream = device.rank(0).stream;
        if (options.sequences == 0 || options.sequences > ops::kMaximumDecodeRows) {
            throw std::invalid_argument("Hy4-Flash sequences must be in 1..64");
        }
        if (options.max_context == 0 || options.prefill_chunk == 0) {
            throw std::invalid_argument("Hy4-Flash max_context and prefill_chunk must be positive");
        }
        max_t     = static_cast<int>(std::max<std::uint32_t>(options.prefill_chunk,
                                                             options.sequences));
        if (options.interleave_prompts) {
            if (device.size() != 1) {
                throw std::invalid_argument(
                    "Hy4-Flash: --interleave-prompts pauses prompt steps on one device");
            }
            if (model.expert_residency() == ExpertResidency::Device) {
                throw std::invalid_argument(
                    "Hy4-Flash: --interleave-prompts requires --expert-residency host or disk");
            }
            if (options.expert_cache_bytes) {
                throw std::invalid_argument(
                    "Hy4-Flash: --interleave-prompts needs an elastic expert cache, not "
                    "--expert-cache-mib");
            }
            if (options.kv_page_budget_bytes != 0) {
                throw std::invalid_argument(
                    "Hy4-Flash: --interleave-prompts cannot use --kv-page-budget");
            }
            if (options.dfly2) {
                throw std::invalid_argument(
                    "Hy4-Flash: --interleave-prompts supports --spec none or context lookup, not "
                    "the DFly2 drafter");
            }
            if (options.sequences < 2) {
                throw std::invalid_argument(
                    "Hy4-Flash: --interleave-prompts requires --max-concurrency at least 2");
            }
            if (options.prefill_chunk < Executor::kLendTokens) {
                throw std::invalid_argument(
                    "Hy4-Flash: --interleave-prompts needs a prompt chunk of at least 512 tokens");
            }
        }
        if (!options.interleave_prompts &&
            model.expert_residency() != ExpertResidency::Device && options.prefill_chunk > 64) {
            span_capacity = std::uint32_t(std::min<std::uint64_t>(
                options.max_context, std::uint64_t(kSpanChunks) * options.prefill_chunk));
            if (span_capacity <= options.prefill_chunk) { span_capacity = 0; }
        }
        lat_dim   = static_cast<int>(cfg.kv_latent_dim());
        swa_ring =
            static_cast<int>(cfg.sliding_window +
                             std::max<std::uint32_t>(options.prefill_chunk, verify_drafts() + 16));
        if (cfg.num_experts > std::uint32_t(kernels::kMaxRoutedExperts) ||
            cfg.top_k_experts > std::uint32_t(kernels::kMaxExpertsPerToken)) {
            throw std::invalid_argument("Hy4-Flash routes among at most 1024 experts, 32 a token");
        }
        tail_ring = static_cast<int>(std::max<std::uint32_t>(32, cfg.index_kpool * 4));
        max_pools = static_cast<int>((options.max_context + cfg.index_kpool - 1) / cfg.index_kpool);

        // Bind global weights
        token_embedding =
            bind_rows(model, model.weights().token_embedding, model.weights().token_basis);
        if (token_embedding.is_stq) { ops::detail::require_orbit_table(token_embedding.w); }
        output_head     = bind_linear(model, model.weights().output_head, true);
        final_norm      = fp32_ptr(model, model.weights().final_norm, cfg.hidden_size);
        hc_head_fn      = fp32_ptr(model, model.weights().hc_head_fn,
                                   std::int64_t(cfg.hc_mult) * cfg.hc_mult * cfg.hidden_size);
        hc_head_base    = fp32_ptr(model, model.weights().hc_head_base, cfg.hc_mult);
        hc_head_scale   = fp32_ptr(model, model.weights().hc_head_scale, 1);

        // RoPE frequency tables
        auto fs = rope_freq(int(cfg.qk_rope_head_dim), cfg.rope_theta);
        auto fw = rope_freq(int(cfg.qk_rope_head_dim), cfg.rope_theta_swa);
        freq_sparse = DeviceBuffer(fs.size() * 4);
        freq_swa    = DeviceBuffer(fw.size() * 4);
        freq_sparse.copy_from_host(fs.data(), fs.size() * 4);
        freq_swa.copy_from_host(fw.data(), fw.size() * 4);

        // Bind per-layer weights
        layers.resize(cfg.num_hidden_layers);
        int swa_count = 0, sparse_count = 0, moe_count = 0;
        const bool offload = model.expert_residency() != ExpertResidency::Device;
        for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const auto& lw = model.weights().layers[i];
            auto& pl       = layers[i];
            pl.is_swa      = cfg.is_swa(i);
            pl.is_dense    = cfg.is_dense(i);
            pl.heads       = int(cfg.heads(i));
            pl.swa_idx     = pl.is_swa ? swa_count++ : -1;
            pl.sparse_idx  = !pl.is_swa ? sparse_count++ : -1;
            pl.engram_idx  = cfg.engram.index(i);
            pl.moe_idx     = pl.is_dense ? -1 : moe_count++;

            const std::int64_t hc_k = std::int64_t(cfg.hc_mult) * cfg.hidden_size;
            pl.hc_attn = {fp32_ptr(model, lw.hc_attn.fn, 2 * cfg.hc_mult * hc_k),
                          fp32_ptr(model, lw.hc_attn.base, 2 * cfg.hc_mult),
                          fp32_ptr(model, lw.hc_attn.scale, 2)};
            pl.hc_ffn  = {fp32_ptr(model, lw.hc_ffn.fn, 2 * cfg.hc_mult * hc_k),
                          fp32_ptr(model, lw.hc_ffn.base, 2 * cfg.hc_mult),
                          fp32_ptr(model, lw.hc_ffn.scale, 2)};
            pl.input_norm          = fp32_ptr(model, lw.input_norm, cfg.hidden_size);
            pl.post_attention_norm = fp32_ptr(model, lw.post_attention_norm, cfg.hidden_size);
            pl.ffn_norm            = fp32_ptr(model, lw.ffn_norm, cfg.hidden_size);
            pl.post_ffw_norm       = fp32_ptr(model, lw.post_ffw_norm, cfg.hidden_size);

            pl.q_a       = bind_linear(model, lw.attention.q_a);
            pl.q_a_norm  = fp32_ptr(model, lw.attention.q_a_norm, cfg.q_lora_rank);
            pl.q_b       = bind_linear(model, lw.attention.q_b);
            pl.kv_a_mqa  = bind_linear(model, lw.attention.kv_a_mqa);
            pl.kv_a_norm = fp32_ptr(model, lw.attention.kv_a_norm, cfg.kv_lora_rank);
            if (lw.attention.kv_b) {
                pl.kv_b = bind_rows(model, *lw.attention.kv_b, lw.attention.kv_basis);
            } else {
                pl.k_b = bind_linear(model, *lw.attention.k_b, false);
                pl.v_b = bind_linear(model, *lw.attention.v_b, false);
            }
            pl.gate      = bind_linear(model, lw.attention.gate);
            pl.output    = bind_linear(model, lw.attention.output);
            pl.sinks     = fp32_ptr(model, lw.attention.sinks, pl.heads);

            if (lw.indexer) {
                pl.idx_q_b        = bind_linear(model, lw.indexer->q_b);
                pl.idx_k          = bind_linear(model, lw.indexer->k);
                pl.idx_k_norm     = fp32_ptr(model, lw.indexer->k_norm, cfg.index_dim);
                pl.idx_proj       = fp32_ptr(model, lw.indexer->proj,
                                             std::int64_t(cfg.index_heads) * cfg.hidden_size);
                pl.idx_comp_value = fp32_ptr(model, lw.indexer->comp_value,
                                             std::int64_t(cfg.index_dim) * cfg.index_dim);
                pl.idx_comp_gate  = fp32_ptr(model, lw.indexer->comp_gate,
                                             std::int64_t(cfg.index_dim) * cfg.index_dim);
                pl.idx_comp_ape   = fp32_ptr(model, lw.indexer->comp_ape,
                                             std::int64_t(cfg.index_kpool) * cfg.index_dim);
                pl.idx_comp_norm  = fp32_ptr(model, lw.indexer->comp_norm, cfg.index_dim);
            }
            if (lw.engram) {
                pl.eng_kv          = bind_linear(model, lw.engram->kv);
                pl.eng_kv_b        = fp32_ptr(model, lw.engram->kv_b,
                                              std::int64_t(cfg.hc_mult + 1) * cfg.hidden_size);
                pl.eng_gate        = fp32_ptr(model, lw.engram->gate,
                                              std::int64_t(cfg.hc_mult) * cfg.hidden_size);
                pl.eng_lookup_norm = fp32_ptr(model, lw.engram->lookup_norm,
                                              std::int64_t(cfg.engram.columns()) * cfg.engram.head_dim);
                pl.eng_pre_gamma   = fp32_ptr(model, lw.engram->pre_gamma, cfg.hidden_size);
                pl.eng_hc_scale    = fp32_ptr(model, lw.engram->hc_scale,
                                              std::int64_t(cfg.hc_mult) * cfg.hidden_size);
            }
            if (pl.is_dense) {
                pl.mlp_gate = bind_linear(model, *lw.mlp_gate);
                pl.mlp_up   = bind_linear(model, *lw.mlp_up);
                pl.mlp_down = bind_linear(model, *lw.mlp_down);
            } else {
                const auto& mw  = *lw.moe;
                pl.router       = fp32_ptr(model, mw.router,
                                           std::int64_t(cfg.num_experts) * cfg.hidden_size);
                if (mw.router_bias) {
                    pl.router_bias = fp32_ptr(model, *mw.router_bias, cfg.num_experts);
                }
                pl.routed_down = bind_linear(model, mw.routed_down);
                pl.routed_up   = bind_linear(model, mw.routed_up);
                pl.shared_gate = bind_linear(model, mw.shared_gate);
                pl.shared_up   = bind_linear(model, mw.shared_up);
                pl.shared_down = bind_linear(model, mw.shared_down);
                if (mw.gate_up_basis && mw.down_basis) {
                    for (std::size_t r = 0; r < device.size(); ++r) {
                        pl.gate_up_basis.push_back(model.input_basis(*mw.gate_up_basis, r));
                        pl.down_basis.push_back(model.input_basis(*mw.down_basis, r));
                    }
                }
                const auto keep_widths = [&] { keep_stq_widths(pl, 0, cfg.num_experts); };
                // The pointer table of the experts `held`, in that order in the banks.
                const auto bank_table = [&](WeightId gate_up, std::optional<WeightId> up,
                                            WeightId down, std::span<const std::uint32_t> held) {
                    const int e = int(cfg.num_experts), w = int(cfg.moe_intermediate),
                              lat = int(cfg.expert_latent_size);
                    std::vector<const void*> ptrs;
                    if (const auto& bank = model.weight(gate_up).view; models::is_stq_bank(bank)) {
                        ptrs = models::stq_expert_table(pl.exp, bank, model.weight(down).view, e, w,
                                                        lat, held);
                        pl.exp.split = up.has_value();
                        keep_widths();
                    } else {
                        const Weight gu = bind_linear(model, gate_up).w,
                                     dn = bind_linear(model, down).w;
                        const auto apart =
                            up ? std::optional(bind_linear(model, *up).w) : std::nullopt;
                        pl.exp.set_banks(gu, apart ? &*apart : nullptr, dn);
                        ptrs = models::expert_table(pl.exp, gu.qdata, apart ? apart->qdata : nullptr,
                                                    dn.qdata, e, w, lat, held);
                    }
                    DeviceBuffer table(ptrs.size() * sizeof(void*));
                    table.copy_from_host(ptrs.data(), ptrs.size() * sizeof(void*));
                    return table;
                };
                if (offload) {
                    const auto& bank = model.expert_banks()[std::size_t(pl.moe_idx)];
                    pl.exp.set_banks(bank);
                } else if (model.expert_parallel()) {
                    const std::size_t nr = device.size();
                    pl.rank_tables.resize(nr);
                    pl.rank_held.resize(nr);
                    for (std::size_t r = 0; r < nr; ++r) {
                        device.activate_rank(r);
                        const auto held = model.experts_held(std::size_t(pl.moe_idx), r);
                        std::vector<std::int32_t> mask(cfg.num_experts, 0);
                        for (const std::uint32_t e : held) { mask[e] = 1; }
                        pl.rank_tables[r] = bank_table(
                            mw.gate_up_shares[r],
                            mw.up_shares.empty() ? std::nullopt : std::optional(mw.up_shares[r]),
                            mw.down_shares[r], held);
                        pl.rank_held[r] = DeviceBuffer(mask.size() * sizeof(std::int32_t));
                        pl.rank_held[r].copy_from_host(mask.data(), mask.size() * sizeof(std::int32_t));
                    }
                    device.activate_rank(0);
                } else {
                    std::vector<std::uint32_t> all(cfg.num_experts, 0U);
                    std::iota(all.begin(), all.end(), 0U);
                    pl.exp_tables = bank_table(*mw.gate_up, mw.up, *mw.down, all);
                }
            }
        }

        // Allocate KV & Indexer caches
        const std::size_t S = options.sequences;
        swa_caches.resize(std::size_t(swa_count));
        if (options.checkpoints) { swa_checkpoints.resize(std::size_t(swa_count)); }
        for (int i = 0; i < swa_count; ++i) {
            const std::size_t bytes = S * std::size_t(swa_ring) * lat_dim * sizeof(__half);
            swa_caches[i]           = DeviceBuffer(bytes);
            kv_bytes_total += bytes;
            if (options.checkpoints) {
                swa_checkpoints[i] = DeviceBuffer(bytes);
                kv_bytes_total += bytes;
            }
        }
        if (options.kv_page_budget_bytes != 0) {
            pages = std::make_unique<KvPagePool>(options.kv_page_budget_bytes, device.rank(0).device,
                                                 options.sequences, 256);
        }
        sparse_caches.resize(std::size_t(sparse_count));
        pool_caches.resize(std::size_t(sparse_count));
        tail_iv.resize(std::size_t(sparse_count));
        tail_ig.resize(std::size_t(sparse_count));
        if (options.checkpoints) {
            cp_tail_iv.resize(std::size_t(sparse_count));
            cp_tail_ig.resize(std::size_t(sparse_count));
        }
        for (int i = 0; i < sparse_count; ++i) {
            const std::size_t kv_b   = S * std::size_t(options.max_context) * lat_dim * sizeof(__half);
            const std::size_t pool_b = S * std::size_t(max_pools) * cfg.index_dim * sizeof(__half);
            const std::size_t tail_b = S * std::size_t(tail_ring) * cfg.index_dim * sizeof(float);
            sparse_caches[i]         = KvPlane(kv_b, pages.get());
            pool_caches[i]           = KvPlane(pool_b, pages.get());
            tail_iv[i]               = DeviceBuffer(tail_b);
            tail_ig[i]               = DeviceBuffer(tail_b);
            kv_bytes_total += (pages ? 0 : kv_b + pool_b) + 2 * tail_b;
            if (options.checkpoints) {
                cp_tail_iv[i] = DeviceBuffer(tail_b);
                cp_tail_ig[i] = DeviceBuffer(tail_b);
                kv_bytes_total += 2 * tail_b;
            }
        }

        branch_tails = DeviceBuffer(2 * std::size_t(sparse_count) * std::size_t(tail_ring) *
                                    cfg.index_dim * sizeof(float));
        kv_bytes_total += branch_tails.bytes;

        if (pages) {
            // Each sequence's latent row and pool row of every sparse layer.
            const std::size_t row_b  = std::size_t(lat_dim) * sizeof(__half);
            const std::size_t pool_b = std::size_t(cfg.index_dim) * sizeof(__half);
            for (int i = 0; i < sparse_count; ++i) {
                for (std::uint32_t o = 0; o < options.sequences; ++o) {
                    pages->add(o, sparse_caches[i].region,
                               std::size_t(o) * options.max_context * row_b, 1, 0, row_b,
                               options.max_context);
                    pages->add_compressed(o, pool_caches[i].region,
                                          std::size_t(o) * std::size_t(max_pools) * pool_b, pool_b,
                                          cfg.index_kpool, std::size_t(max_pools) * pool_b);
                }
            }
            pages->require_sequence("Hy4-Flash");
            kv_bytes_total += std::uint64_t(pages->pages()) * pages->page_bytes();
        }
        positions.assign(S, 0);
        rewind_floors.assign(S, 0);
        image_floors.assign(S);
        histories.resize(S);
        ledgers.resize(S);

        // Engram reader
        if (cfg.engram.enabled() && options.engram_table) {
            const bool images = options.image_cells != 0 && model.vision_config();
            hasher            = std::make_unique<EngramHasher>(
                cfg.engram, model.engram_token_map(),
                images ? model.vision_config()->image_token_id : std::int32_t(-1));
            engram_reader =
                std::make_unique<qwen4_exp::NgramTableReader>(*options.engram_table, options.engram_read);
            engram_row_bytes = options.engram_table->row_bytes;
            const std::size_t max_rows = std::size_t(max_t) * hasher->rows_per_token();
            const std::size_t staged   = std::size_t(staging_tokens()) * hasher->rows_per_token();
            h_engram_ids.resize(staged);
            h_engram_raw   = std::make_unique<PinnedHostBuffer>(staged * engram_row_bytes);
            h_engram_valid = std::make_unique<PinnedHostBuffer>(std::size_t(staging_tokens()));
            d_engram_raw   = DeviceBuffer(max_rows * engram_row_bytes);
            d_engram_valid = DeviceBuffer(std::size_t(max_t));
            const auto& tables = options.engram_step_tables;
            if (options.engram_table->index.has_value() == tables.empty()) {
                throw std::invalid_argument(
                    "Hy4-Flash Engram rows of unequal length need the code tables of their blocks");
            }
            if (!tables.empty()) {
                d_engram_tables = DeviceBuffer(tables.size() * sizeof(std::uint32_t));
                d_engram_tables.copy_from_host(tables.data(),
                                               tables.size() * sizeof(std::uint32_t));
            }
        }

        // Workspace allocation
        auto alloc = [&](std::size_t bytes) {
            const std::size_t aligned = round_up(std::max<std::size_t>(bytes, 256), kAlign);
            workspace_bytes_total += aligned;
            return DeviceBuffer(aligned);
        };
        const int H      = int(cfg.hidden_size);
        const int max_nh = int(cfg.max_attention_heads());
        const int qk_dim = int(cfg.qk_head_dim());
        const int v_dim  = int(cfg.v_head_dim);
        const int kv_l   = int(cfg.kv_lora_rank);
        const int qk_r   = int(cfg.qk_rope_head_dim);
        const int qk_n   = int(cfg.qk_nope_head_dim);
        const int max_ff = int(std::max(cfg.intermediate_size, cfg.shared_intermediate()));
        const int max_pairs = max_t * int(cfg.top_k_experts);

        d_tokens      = alloc(std::size_t(max_t) * 4);
        d_positions   = alloc(std::size_t(max_t) * 4);
        d_sequences   = alloc(std::size_t(max_t) * 4);
        d_slots       = alloc(std::size_t(max_t) * 4);
        d_h           = alloc(std::size_t(max_t) * cfg.hc_mult * H * 4);
        if (options.interleave_prompts) {
            pause_h = alloc(std::size_t(max_t) * cfg.hc_mult * H * 4);
            if (engram_reader && hasher) {
                const std::size_t rows = std::size_t(max_t) * hasher->rows_per_token();
                pause_engram_raw   = alloc(rows * engram_row_bytes);
                pause_engram_valid = alloc(std::size_t(max_t));
            }
        }
        d_hc_scratch  = alloc(kernels::ihc_mix_scratch_floats(max_t, int(cfg.hc_mult)) * 4);
        d_pre         = alloc(std::size_t(max_t) * cfg.hc_mult * 4);
        d_post        = alloc(std::size_t(max_t) * cfg.hc_mult * 4);
        d_norm_bf16   = alloc(std::size_t(max_t) * H * 2);
        d_norm_f32    = alloc(std::size_t(max_t) * H * 4);
        d_guard_scale = alloc(std::size_t(max_t) * 4);
        d_ones        = alloc(std::size_t(max_t) * 4);
        {
            std::vector<float> ones(std::size_t(max_t), 1.0F);
            d_ones.copy_from_host(ones.data(), ones.size() * sizeof(float));
        }

        if (options.dfly2) { bind_drafter(alloc); }
        if (options.image_cells != 0) { plan_vision(); }
        const int max_k = std::max({H, max_nh * v_dim, max_ff, int(cfg.expert_latent_size),
                                    int(cfg.moe_intermediate)});
        d_guard_bf16 = alloc(std::size_t(max_t) * max_k * 2);
        const std::size_t act_b = std::max({
            gguf::matrix_activation_bytes(gguf::matrix_padded_k(max_k), max_t),
            gguf::moe_matrix_activation_bytes(
                int(std::max(cfg.expert_latent_size, cfg.moe_intermediate)), max_pairs),
            gguf::vector_activation_bytes(max_k, max_t),
            stq_activation_bytes(),
            orbit_bytes(),
        });
        d_mat_act = alloc(act_b);
        d_mat_fixup = alloc(gguf::matrix_fixup_capacity_bytes());
        const std::size_t max_head_w =
            std::size_t(max_nh) * std::max<std::size_t>(std::size_t(kv_l) * qk_n, std::size_t(v_dim) * kv_l) * 2;
        d_dequant = alloc(std::max<std::size_t>(max_head_w, std::size_t(16) << 20));

        d_q_a          = alloc(std::size_t(max_t) * cfg.q_lora_rank * 4);
        d_q_a_bf16     = alloc(std::size_t(max_t) * cfg.q_lora_rank * 2);
        // Steps of a block: 0-1 its Engram rows, 10-19 the attention, 20-22 a dense MLP, 30-38 the
        // routed and shared experts.
        RegionPlan regions;

        // Attention
        regions.add(d_q_b, std::size_t(max_t) * max_nh * qk_dim * 4, 11, 12);
        regions.add(d_q_nope_bf16, std::size_t(max_t) * max_nh * qk_n * 2, 12, 13);
        regions.add(d_q_pe, std::size_t(max_t) * max_nh * qk_r * 4, 12, 14);
        regions.add(d_q_abs, std::size_t(max_t) * max_nh * kv_l * 4, 13, 14);
        regions.add(d_q_packed, std::size_t(max_t) * max_nh * lat_dim * 2, 14, 16);
        d_kv_pe        = alloc(std::size_t(max_t) * lat_dim * 4);
        regions.add(d_attn_lat, std::size_t(max_t) * max_nh * kv_l * 2, 16, 17);
        d_attn_partial = alloc(4 * std::max(kernels::mla_attention_workspace_floats(
                                                kSplitTokens, int(cfg.swa_num_attention_heads),
                                                kv_l, attention_splits(true)),
                                            kernels::mla_attention_workspace_floats(
                                                kSplitTokens, int(cfg.num_attention_heads), kv_l,
                                                attention_splits(false))));
        // A prompt's indexer scores and attention run in the memory of the values the attention is
        // projected to afterwards.
        regions.add(
            d_attn_v,
            std::max(
                {std::size_t(max_t) * max_nh * v_dim * 4,
                 kernels::mla_prompt_attention_bytes(int(cfg.swa_num_attention_heads), kv_l, qk_r,
                                                     int(cfg.sliding_window)),
                 kernels::mla_prompt_attention_bytes(int(cfg.num_attention_heads), kv_l, qk_r,
                                                     std::max(int(cfg.index_topk), dense_below())),
                 kernels::indexer_prompt_scores_bytes(int(cfg.index_heads), int(cfg.index_dim))}),
            15, 18);
        regions.add(d_attn_gate, std::size_t(max_t) * max_nh * v_dim * 4, 10, 18);
        regions.add(d_attn_gated, std::size_t(max_t) * max_nh * v_dim * 2, 18, 19);
        d_sub_out      = alloc(std::size_t(max_t) * H * 4);

        regions.add(d_idx_q, std::size_t(max_t) * cfg.index_heads * cfg.index_dim * 4, 15, 15);
        d_idx_k      = alloc(std::size_t(max_t) * cfg.index_dim * 4);
        d_idx_iv     = alloc(std::size_t(max_t) * cfg.index_dim * 4);
        d_idx_ig     = alloc(std::size_t(max_t) * cfg.index_dim * 4);
        d_idx_w      = alloc(std::size_t(max_t) * cfg.index_heads * 4);
        regions.add(d_idx_scores, std::size_t(max_t) * std::max(max_pools, 1) * 4, 15, 15);
        regions.add(d_vis_pos, std::size_t(max_t) * cfg.index_topk * 4, 15, 16);
        d_vis_count  = alloc(std::size_t(max_t) * 4);

        if (cfg.engram.enabled()) {
            regions.add(d_eng_rows,
                        std::size_t(max_t) * cfg.engram.columns() * cfg.engram.head_dim * 2, 0, 1);
            regions.add(d_eng_kv,
                        std::size_t(max_t) *
                            std::max(std::size_t(cfg.hc_mult + 1) * H,
                                     std::size_t(cfg.engram.columns()) * cfg.engram.head_dim) *
                            4,
                        0, 1);
        }

        const std::size_t dense = cfg.intermediate_size, shared = cfg.shared_intermediate();
        regions.add(d_dense_gate, max_t * dense * 4, 20, 21);
        regions.add(d_dense_up, max_t * dense * 4, 20, 21);
        regions.add(d_dense_mid, max_t * dense * 2, 21, 22);
        regions.add(d_shared_gate, max_t * shared * 4, 30, 36);
        regions.add(d_shared_up, max_t * shared * 4, 30, 36);
        regions.add(d_shared_mid, max_t * shared * 2, 36, 37);
        d_router_lg    = alloc(std::size_t(max_t) * cfg.num_experts * 4);
        d_exp_ids      = alloc(std::size_t(max_pairs) * 4);
        d_exp_wt       = alloc(std::size_t(max_pairs) * 4);
        d_routed_in    = alloc(std::size_t(max_t) * cfg.expert_latent_size * 4);
        d_routed_bf16  = alloc(std::size_t(max_t) * cfg.expert_latent_size * 2);
        d_moe_route    = alloc(gguf::moe_routing_bytes(int(cfg.num_experts), max_pairs));
        regions.add(d_moe_gu_out, std::size_t(max_pairs) * 2 * cfg.moe_intermediate * 4, 31, 34);
        regions.add(d_moe_mid_bf16, std::size_t(max_pairs) * cfg.moe_intermediate * 2, 31, 34);
        regions.add(d_moe_dn_out, std::size_t(max_pairs) * cfg.expert_latent_size * 4, 31, 34);
        regions.add(d_moe_fixed, std::size_t(max_t) * cfg.expert_latent_size * 8, 31, 34);
        d_moe_lat_f32  = alloc(std::size_t(max_t) * cfg.expert_latent_size * 4);
        d_moe_lat_bf16 = alloc(std::size_t(max_t) * cfg.expert_latent_size * 2);
        regions.add(d_moe_up_f32, std::size_t(max_t) * H * 4, 35, 38);
        regions.add(d_shared_f32, std::size_t(max_t) * H * 4, 37, 38);

        // A draft pass and an image's encode run between the target's calls, in the same memory.
        d_regions = alloc(std::max({regions.pack(),
                                    drafter ? draft_rows(nullptr, drafter->sequences).bytes : 0,
                                    tower ? tower->workspace_bytes() : 0}));
        regions.bind(d_regions.p);

        d_head_in     = alloc(std::size_t(kMaxLogitRows) * H * 2);
        d_logits_bf16 = alloc(std::size_t(kMaxLogitRows) * cfg.vocab_size * 2);
        if (!output_head.is_bf16 && !output_head.is_stq) {
            d_logits_tmp = alloc(std::size_t(kLogitTmpChunk) * cfg.vocab_size * 4);
        }
        h_meta = std::make_unique<PinnedHostBuffer>(std::size_t(staging_tokens()) * 3 *
                                                    sizeof(std::int32_t));
        staged = std::make_unique<CudaCompletionEvent>(device);

        // Expert-parallel per-rank scratch (zero dynamic allocations during execution)
        if (device.size() > 1) {
            const std::size_t nr = device.size();
            expert_pack          = alloc(expert_input(max_t).bytes);
            own_ids              = alloc(std::size_t(max_pairs) * 4);
            const bool waits_in_graph =
                options.cuda_graphs && model.expert_residency() != ExpertResidency::Device;
            expert_exchange = std::make_unique<ExpertParallelExchange>(
                device, expert_input(max_t).bytes, std::size_t(max_t) * cfg.expert_latent_size * 8,
                false, waits_in_graph);
            workspace_bytes_total += expert_exchange->device_bytes(0);
            rank_act.resize(nr);
            rank_route.resize(nr);
            rank_gu.resize(nr);
            rank_mid.resize(nr);
            rank_dn.resize(nr);
            for (std::size_t r = 1; r < nr; ++r) {
                device.activate_rank(r);
                rank_act[r]   = DeviceBuffer(act_b);
                rank_route[r] = DeviceBuffer(gguf::moe_routing_bytes(int(cfg.num_experts), max_pairs));
                rank_gu[r]    = DeviceBuffer(std::size_t(max_pairs) * 2 * cfg.moe_intermediate * 4);
                rank_mid[r]   = DeviceBuffer(std::size_t(max_pairs) * cfg.moe_intermediate * 2);
                rank_dn[r]    = DeviceBuffer(std::size_t(max_pairs) * cfg.expert_latent_size * 4);
            }
            device.activate_rank(0);
        }
        if (!offload) { require_launch_reserve(); }

        if (offload) {
            try {
                plan_delivery();
            } catch (...) {
                release_expert_peers();
                throw;
            }
        }
        // Last, when the host experts have their memory. Disk experts keep the page cache.
        if (engram_reader && model.expert_residency() != ExpertResidency::Disk) {
            (void)engram_reader->warm(qwen4_exp::NgramTableReader::kWarmReserve);
        }
    }

    ~Impl() {
        // A graph of rank 0's stream also has work on the peers' devices, which their services
        // must outlive.
        if (!expert_peers.empty()) { (void)ninfer::wait_for_stream(stream); }
        release_expert_peers();
    }

    // The other ranks' deliveries end on their own devices, after the calls they serve.
    void release_expert_peers() noexcept {
        for (std::size_t r = 1; r < expert_peers.size(); ++r) {
            RankBinding bind(device, r);
            (void)cudaStreamSynchronize(device.rank(r).stream);
            expert_peers[r].delivery.reset();
            expert_peers[r].cpu.reset();
            expert_peers[r].cpu_input = DeviceBuffer();
        }
        expert_peers.clear();
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // The widths of the STQ experts [first, last) of a block, on the current device.
    static void keep_stq_widths(PreparedLayer& pl, std::uint32_t first, std::uint32_t last) {
        if (!pl.exp.stq_experts()) { return; }
        if (pl.exp.split || pl.gate_up_basis.empty()) {
            throw std::invalid_argument(
                "Hy4-Flash STQ experts need joined gate and up rows and the RPBH tables "
                "of both banks' inputs");
        }
        const auto of = [&](const std::vector<QType>& formats) {
            return ops::StqExpertWidths(std::span(formats).subspan(first, last - first));
        };
        pl.stq_widths.push_back({of(pl.exp.stq_gate_up), of(pl.exp.stq_down)});
    }

    // The banks' experts [first, last) of every block: one rank's delivery sources.
    [[nodiscard]] std::vector<ExpertDeliveryLayer> delivery_sources(std::uint32_t first,
                                                                    std::uint32_t last) const {
        std::vector<ExpertDeliveryLayer> sources;
        for (const auto& bank : model.expert_banks()) {
            const auto& all = bank.delivery.experts;
            sources.push_back({{all.begin() + first, all.begin() + last}, bank.delivery.aliases});
        }
        return sources;
    }

    // Device bytes of the cache slots of every expert in `blocks`.
    [[nodiscard]] static std::uint64_t slot_bytes(std::span<const ExpertDeliveryLayer> blocks) {
        std::uint64_t bytes = 0;
        for (const auto& block : blocks) {
            for (const auto& expert : block.experts) {
                for (const auto& blob : expert) {
                    bytes += round_up(std::size_t(blob.bytes + blob.zero_tail), kAlign);
                }
            }
        }
        return bytes;
    }

    // Experts in host memory or files over several devices: --tensor-split, or each rank's share by
    // the memory its cache gets beside what the rank holds now and by its bus speed, so that every
    // rank's misses take the same time (rank_delivery_shares). The first rank serves one expert at
    // least.
    void size_expert_ranges() {
        std::vector<double> shares = options.expert_split;
        if (shares.empty()) {
            std::vector<double> room;
            for (const std::uint64_t free : rank_free_bytes(device)) {
                room.push_back(options.expert_cache_bytes ? double(*options.expert_cache_bytes)
                               : free > kKeepFree         ? double(free - kKeepFree)
                                                          : 0.0);
            }
            shares = rank_delivery_shares(device, room,
                                          double(slot_bytes(delivery_sources(0, cfg.num_experts))));
        }
        if (shares.size() != device.size()) {
            throw std::invalid_argument("expert parallelism needs one share per device rank");
        }
        auto ends = split_experts(cfg.num_experts, shares);
        // The devices after a first one without a share keep at least one expert each too.
        for (std::size_t r = 1; r < device.size(); ++r) {
            ends[r] = std::max<std::uint64_t>(ends[r], r);
        }
        for (std::size_t r = 0; r < device.size(); ++r) {
            expert_ranges.emplace_back(std::uint32_t(ends[r]), std::uint32_t(ends[r + 1]));
        }
    }

    // The deliveries of experts in host memory or files and the CPU's share of their misses, which
    // take what memory the devices have left.
    void plan_delivery() {
        std::vector<CpuExpertLayer> cpu_layers;
        // The layers of one input basis share its tables in host memory.
        std::vector<std::pair<RpbhInput, std::shared_ptr<const ops::StqCpuBasis>>> cpu_bases;
        const int lat = int(cfg.expert_latent_size), width = int(cfg.moe_intermediate);
        for (const auto& bank : model.expert_banks()) {
            cpu_layers.push_back({bank.gate_up_type, bank.down_type,
                                  std::int64_t(bank.gate_up_row_bytes),
                                  std::int64_t(bank.down_row_bytes), bank.split, bank.up_type,
                                  std::int64_t(bank.up_row_bytes)});
            if (!is_stq(bank.gate_up_type)) { continue; }
            const PreparedLayer& pl = layers[cfg.dense_layers + cpu_layers.size() - 1];
            const RpbhInput& basis  = pl.down_basis.front();
            if (!ops::stq_cpu_supported(bank.down_type, width, basis)) { continue; }
            auto found = std::ranges::find(cpu_bases, basis, [](const auto& b) { return b.first; });
            if (found == cpu_bases.end()) {
                cpu_bases.emplace_back(basis, std::make_shared<ops::StqCpuBasis>(basis, width));
                found = cpu_bases.end() - 1;
            }
            CpuExpertLayer& cpu = cpu_layers.back();
            cpu.down_basis      = found->second;
            for (std::size_t e = 0; e < bank.down_formats.size(); ++e) {
                const QType up = bank.gate_up_formats[e], down = bank.down_formats[e];
                cpu.stq_gate_up.push_back(
                    {up, ops::stq_expert_factor(up, lat, pl.gate_up_basis.front())});
                cpu.stq_down.push_back({down, ops::stq_expert_factor(down, width, basis)});
            }
        }
        const std::size_t ranks = device.size();
        if (ranks > 1) { size_expert_ranges(); }
        for (std::size_t r = 0; r < ranks; ++r) {
            RankBinding bind(device, r);
            const auto [first, last] = expert_range(r);
            for (PreparedLayer& pl : layers) {
                if (!pl.is_dense) { keep_stq_widths(pl, first, last); }
            }
        }
        const bool cpu_share = (!options.expert_dma_share || *options.expert_dma_share < 1.0F) &&
                               std::ranges::any_of(cpu_layers, [&](const CpuExpertLayer& layer) {
                                   return CpuExperts::computes(layer, lat, width);
                               });
        // Every rank's delivery has a CPU pool of its own on cores of its own. A rank past the
        // threads copies all its misses.
        const std::vector<std::uint32_t> threads =
            ranks > 1 ? shared_pool_threads(std::uint32_t(ranks), options.expert_cpu_threads)
                      : std::vector<std::uint32_t>{options.expert_cpu_threads};
        const auto give_cpu = [&](std::size_t r, ExpertCpuOptions& to,
                                  std::unique_ptr<CpuExperts>& cpu, DeviceBuffer& input) {
            if (!cpu_share || (ranks > 1 && threads[r] == 0)) { return; }
            const auto [first, last]        = expert_range(r);
            std::vector<CpuExpertLayer> own = cpu_layers;
            for (CpuExpertLayer& layer : own) {
                for (auto* rows : {&layer.stq_gate_up, &layer.stq_down}) {
                    if (rows->empty()) { continue; }
                    *rows = {rows->begin() + first, rows->begin() + last};
                }
            }
            cpu = std::make_unique<CpuExperts>(std::move(own), lat, width, int(cfg.top_k_experts),
                                               cfg.swiglu_limit);
            to.products      = cpu.get();
            to.input_bytes   = cpu->input_bytes();
            to.product_bytes = cpu->product_bytes();
            to.threads       = threads[r];
            to.first_core =
                std::accumulate(threads.begin(), threads.begin() + std::ptrdiff_t(r), 0U);
            to.balance = !options.expert_dma_share;
            if (options.expert_dma_share) { to.share = 1.0 - double(*options.expert_dma_share); }
            input = DeviceBuffer(round_up(cpu->input_bytes(), kAlign));
            if (r == 0) { workspace_bytes_total += input.bytes; }
        };
        ExpertDeliveryOptions common;
        common.pair_capacity   = std::uint32_t(max_t) * cfg.top_k_experts;
        common.top_k           = cfg.top_k_experts;
        common.cache_bytes     = options.expert_cache_bytes;
        common.disk            = options.expert_disk;
        common.map             = options.expert_map;
        common.keep_free_bytes = kKeepFree;
        common.device_waits    = options.cuda_graphs;
        for (std::size_t r = 1; r < ranks; ++r) {
            RankBinding bind(device, r);
            if (expert_peers.empty()) { expert_peers.resize(ranks); }
            ExpertPeer& peer          = expert_peers[r];
            ExpertDeliveryOptions own = common;
            const auto [first, last]  = expert_range(r);
            give_cpu(r, own.cpu, peer.cpu, peer.cpu_input);
            own.residents = expert_residents(model.storage_stats().device_bytes(r));
            peer.delivery = std::make_unique<ExpertDelivery>(device.rank(r), model.expert_files(),
                                                             delivery_sources(first, last), own);
        }
        const auto [first, last] = expert_range(0);
        auto sources             = delivery_sources(first, last);
        // A prompt span borrows its rows from the automatic cache.
        common.elastic = span_capacity != 0 && !options.expert_cache_bytes &&
                         vmm::granularity(device.rank(0).device) != 0;
        give_cpu(0, common.cpu, cpu_experts, d_cpu_input_buf);
        common.residents = expert_residents(model.storage_stats().device_bytes(0));
        span_tokens      = plan_span(common.elastic, sources);
        span_borrow      = common.elastic && span_tokens != 0;
        if (span_tokens != 0 && !span_borrow) {
            span_rows = DeviceBuffer(round_up(span_layout(span_tokens).bytes, kAlign));
            workspace_bytes_total += span_rows.bytes;
        }
        delivery = std::make_unique<ExpertDelivery>(device.rank(0), model.expert_files(),
                                                    std::move(sources), common);
    }

    // The experts that rank `r`'s delivery serves.
    [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> expert_range(std::size_t r) const {
        return expert_ranges.empty() ? std::pair<std::uint32_t, std::uint32_t>{0, cfg.num_experts}
                                     : expert_ranges[r];
    }

    // visit(rank, delivery, first, last) for every rank's delivery and the experts it serves.
    template <class Visit>
    void for_deliveries(Visit&& visit) const {
        if (!delivery) { return; }
        for (std::size_t r = 0; r < std::max<std::size_t>(expert_peers.size(), 1); ++r) {
            const auto [first, last] = expert_range(r);
            visit(r, r == 0 ? *delivery : *expert_peers[r].delivery, first, last);
        }
    }

    // The tokens the staging buffers in host memory hold: a call's or a prompt span's.
    [[nodiscard]] std::uint32_t staging_tokens() const {
        return std::max(std::uint32_t(max_t), span_capacity);
    }

    // A span of n tokens' rows between blocks: the residual streams (FP32), then its Engram rows as
    // the table stores them, which tokens have them, the tokens and positions, and with images the
    // rotary positions.
    struct SpanLayout {
        std::size_t engram = 0, valid = 0, tokens = 0, positions = 0, axes = 0, bytes = 0;
    };

    [[nodiscard]] SpanLayout span_layout(std::size_t n) const {
        SpanLayout at;
        const std::size_t rows = hasher ? n * hasher->rows_per_token() * engram_row_bytes : 0;
        at.engram    = round_up(n * cfg.hc_mult * cfg.hidden_size * sizeof(float), kAlign);
        at.valid     = at.engram + round_up(rows, kAlign);
        at.tokens    = at.valid + round_up(n, kAlign);
        at.positions = at.tokens + round_up(n * sizeof(std::int32_t), kAlign);
        at.axes      = at.positions + round_up(n * sizeof(std::int32_t), kAlign);
        const std::size_t axes = tower ? n * kernels::kRopeAxisRows * sizeof(std::int32_t) : 0;
        at.bytes               = at.axes + round_up(axes, kAlign);
        return at;
    }

    // The device memory the expert cache leaves free, and what a span leaves of it for the kernels
    // CUDA loads at their first launch.
    static constexpr std::size_t kKeepFree      = std::size_t(512) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;

    // The tokens of a prompt span (0: spans off), before the delivery takes the device's memory:
    // with host or disk experts, the most chunks (kSpanChunks, 4 or 2, within max_context) whose
    // rows fit the device beside two whole-layer banks and save more copies than they cost
    // (core/prompt_span.h).
    [[nodiscard]] std::uint32_t plan_span(bool elastic,
                                          std::span<const ExpertDeliveryLayer> served) const {
        if (span_capacity == 0) { return 0; }
        std::size_t free = 0, total = 0;
        check_cuda(cudaMemGetInfo(&free, &total), "free memory");
        std::uint64_t bank = 0;

        struct Bank {
            const ExpertDeliveryLayer& delivery;
        };

        std::vector<Bank> banks;
        for (const auto& block : served) {
            banks.push_back({block});
            bank = std::max(bank, all_expert_bytes(std::span(&banks.back(), 1)));
        }
        const std::uint64_t fixed = kKeepFree + 2 * bank + options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return 0; }
        const PromptSpanMemory memory =
            span_memory(elastic, options.expert_cache_bytes, free - fixed, all_expert_bytes(banks));
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(span_capacity, chunks * options.prefill_chunk);
            if (tokens <= options.prefill_chunk) { continue; }
            if (span_pays(memory, span_layout(tokens).bytes,
                          (tokens - 1) / options.prefill_chunk)) {
                return tokens;
            }
        }
        return 0;
    }

    // Refuses a start that leaves the first device less than its CUDA graphs and the kernels loaded
    // at their first launch take. An expert cache keeps its own reserve. The first of two RTX 4090
    // holding Hy4.1-flash with experts of 1.5 to 3 bits had 47 MiB left beside the workspace of
    // 2,048-token chunks and could not create the graph of its first decode step.
    void require_launch_reserve() const {
        const std::size_t reserve = std::size_t(options.cuda_graphs ? 320 : 256) << 20;
        std::size_t free = 0, total = 0;
        check_cuda(cudaMemGetInfo(&free, &total), "free memory");
        if (free >= reserve) { return; }
        throw InsufficientMemory(
            "Hy4-Flash: the caches and the workspace of " + std::to_string(workspace_bytes_total >> 20) +
            " MiB for prompt chunks of " + std::to_string(options.prefill_chunk) + " tokens leave " +
            std::to_string(free >> 20) + " MiB of the " + std::to_string(reserve >> 20) +
            " MiB kept free for CUDA graphs and kernel loading; lower --max-concurrency or "
            "--max-context");
    }

    // Every matrix that a call multiplies whole.
    template <class Visit>
    void for_products(Visit&& visit) const {
        visit(output_head);
        for (const PreparedLayer& pl : layers) {
            for (const LinearMatrix* m :
                 {&pl.q_a, &pl.q_b, &pl.kv_a_mqa, &pl.gate, &pl.output, &pl.idx_q_b, &pl.idx_k,
                  &pl.eng_kv, &pl.mlp_gate, &pl.mlp_up, &pl.mlp_down, &pl.routed_down,
                  &pl.routed_up, &pl.shared_gate, &pl.shared_up, &pl.shared_down}) {
                if (m->rows > 0) { visit(*m); }
            }
        }
        if (!drafter) { return; }
        for (const LinearMatrix* m :
             {&drafter->projection, &drafter->correction_gate, &drafter->correction_up,
              &drafter->correction_down, &drafter->correction_output}) {
            visit(*m);
        }
        for (const DraftLayer& dl : drafter->layers) {
            for (const LinearMatrix* m : {&dl.q_a, &dl.q_b, &dl.kv_a_mqa, &dl.gate, &dl.output,
                                          &dl.mlp_gate, &dl.mlp_up, &dl.mlp_down}) {
                visit(*m);
            }
        }
    }

    // The workspace of the STQ products of max_t tokens, which d_mat_act holds; 0 without them.
    std::size_t orbit_bytes() const {
        std::size_t bytes = 0;
        for_products([&](const LinearMatrix& m) {
            if (!m.is_stq) { return; }
            bytes = std::max(bytes, ops::detail::orbit_workspace_bytes(0, m.k, max_t));
        });
        return bytes;
    }

    struct Projection {
        const LinearMatrix* matrix;
        float* out;
    };

    // The products of several matrices with one input. STQ matrices, whose basis and INT8 codes of
    // the input are the same, turn and quantize it once.
    void project_shared(std::initializer_list<Projection> products, const __nv_bfloat16* x, int T) {
        std::vector<ops::detail::OrbitProduct> stq;
        for (const Projection& p : products) {
            if (!p.matrix->is_stq) {
                project_f32(*p.matrix, x, T, p.out);
                continue;
            }
            stq.push_back({&p.matrix->w, {}});
            stq.back().out.f32           = p.out;
            stq.back().out.column_stride = p.matrix->rows;
        }
        if (stq.empty()) { return; }
        orbit_project(stq, x, T);
    }

    void orbit_project(std::span<const ops::detail::OrbitProduct> products, const __nv_bfloat16* x,
                       int T) {
        WorkspaceArena workspace(DeviceSpan{d_mat_act.p, d_mat_act.bytes});
        const Tensor input(const_cast<__nv_bfloat16*>(x), DType::BF16,
                           {products.front().weight->k, T});
        ops::detail::orbit_project(input, products, workspace, stream);
    }

    // Generic linear product: out[T][m.rows] (FP32) = x[T][m.k] (BF16) @ W.T
    void project_f32(const LinearMatrix& m, const __nv_bfloat16* x, int T, float* out) {
        if (m.is_stq) {
            project_shared({{&m, out}}, x, T);
            return;
        }
        if (m.is_bf16) {
            kernels::gemm_bf16_f32(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            const bool guard = gguf::vector_activation_f16_sums(m.ggml);
            const __nv_bfloat16* xin = x;
            if (guard) {
                check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(T) * m.k * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "guard copy");
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, T,
                                       static_cast<float*>(d_guard_scale.p), stream);
                xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            }
            const bool trans = gguf::vector_activation_transposed(m.ggml, T);
            gguf::quantize_vector_activation(xin, m.k, T, nullptr, d_mat_act.p, stream, trans);
            gguf::VectorOutput vo;
            vo.f32           = out;
            vo.column_stride = m.rows;
            gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, d_mat_act.p, T, vo,
                                 stream);
            if (guard) {
                kernels::unscale_columns(out, m.rows, m.rows, T,
                                         static_cast<const float*>(d_guard_scale.p), stream);
            }
            return;
        }
        const int pk = gguf::matrix_padded_k(m.k);
        if (gguf::has_matrix_kernel(m.ggml) && m.rows % 128 == 0 && pk % 512 == 0 &&
            (pk == m.k || m.k % 32 == 0)) {
            const bool tail  = pk != m.k;
            const bool guard = gguf::matrix_activation_f16_sums(m.ggml);
            const __nv_bfloat16* xin = x;
            if (guard) {
                check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(T) * m.k * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "guard copy");
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, T,
                                       static_cast<float*>(d_guard_scale.p), stream);
                xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            }
            if (tail) {
                gguf::quantize_matrix_activation_padded(m.ggml, xin, m.k, T, nullptr, d_mat_act.p,
                                                        stream);
            } else {
                gguf::quantize_matrix_activation(m.ggml, xin, m.k, T, nullptr, d_mat_act.p, stream);
            }
            gguf::matrix_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, pk, d_mat_act.p, T, out,
                                 m.rows, d_mat_fixup.p, stream, tail);
            if (guard) {
                kernels::unscale_columns(out, m.rows, m.rows, T,
                                         static_cast<const float*>(d_guard_scale.p), stream);
            }
            return;
        }
        gguf::dequantized_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, x, T, out, m.rows,
                                  d_dequant.p, d_dequant.bytes, stream);
    }

    void project_bf16(const LinearMatrix& m, const __nv_bfloat16* x, int T, __nv_bfloat16* out) {
        if (m.is_bf16) {
            kernels::gemm_bf16_bf16(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (m.is_stq) {
            ops::detail::OrbitProduct product{&m.w, {}};
            product.out.bf16          = out;
            product.out.column_stride = m.rows;
            orbit_project({&product, 1}, x, T);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            const bool trans = gguf::vector_activation_transposed(m.ggml, T);
            gguf::quantize_vector_activation(x, m.k, T, nullptr, d_mat_act.p, stream, trans);
            gguf::VectorOutput vo;
            vo.bf16          = out;
            vo.column_stride = m.rows;
            gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, d_mat_act.p, T, vo,
                                 stream);
            return;
        }
        // Chunked FP32 -> BF16 via preallocated d_logits_tmp (no dynamic GPU allocations).
        for (int off = 0; off < T; off += kLogitTmpChunk) {
            const int n = std::min(kLogitTmpChunk, T - off);
            project_f32(m, x + std::int64_t(off) * m.k, n, static_cast<float*>(d_logits_tmp.p));
            kernels::f32_to_bf16(static_cast<const float*>(d_logits_tmp.p),
                                 out + std::int64_t(off) * m.rows, std::int64_t(n) * m.rows, stream);
        }
    }

    // The keys (or the values) of every head from the STQ rows of kv_b, [heads][rows][kv_lora] BF16
    // in the basis of the cached latent.
    const __nv_bfloat16* fused_head_weights(const LinearMatrix& kv_b, bool values) {
        const int keys = int(cfg.qk_nope_head_dim), rows = int(cfg.v_head_dim);
        auto* out = static_cast<__nv_bfloat16*>(d_dequant.p);
        ops::detail::orbit_decode_rows(kv_b.w, keys + rows, values ? keys : 0,
                                       values ? rows : keys, out, stream);
        return out;
    }

    // Dequantize head matrix [heads * rows_per_head, k] to BF16 (or direct pointer if BF16).
    const __nv_bfloat16* head_weights_bf16(const LinearMatrix& m) {
        if (m.is_bf16) { return m.bf16; }
        gguf::dequantize_rows(m.ggml, m.w.qdata, m.row_bytes, m.k, nullptr, m.rows,
                              static_cast<__nv_bfloat16*>(d_dequant.p), m.k, stream);
        return static_cast<const __nv_bfloat16*>(d_dequant.p);
    }

    // The activation buffer of STQ experts for calls of max_t tokens: the tokens' inputs and then
    // the pairs' middles, each in its bank's basis. 0 without STQ experts.
    std::size_t stq_activation_bytes() const {
        const int lat = int(cfg.expert_latent_size), width = int(cfg.moe_intermediate);
        std::size_t bytes = 0;
        for (const PreparedLayer& pl : layers) {
            if (!pl.exp.stq_experts()) { continue; }
            bytes = std::max(
                {bytes,
                 ops::stq_expert_input_bytes(max_t, lat, pl.gate_up_basis[0]) +
                     ops::stq_expert_input_bytes(max_t * int(cfg.top_k_experts), width,
                                                 pl.down_basis[0]),
                 ops::stq_expert_input_bytes(ops::kStqProductTokens, lat, pl.gate_up_basis[0]) +
                     ops::stq_products_bytes(lat, width, ops::kStqProductTokens,
                                             int(cfg.top_k_experts), int(cfg.num_experts))});
        }
        return bytes;
    }

    // The tokens' inputs of a layer's STQ experts in the basis of rank `rank`'s [gate; up] rows, at
    // the start of `act_buf`.
    static ops::StqExpertInput stq_input(const PreparedLayer& pl, std::size_t rank,
                                         const __nv_bfloat16* x_bf16, int T, int lat,
                                         const Region& act_buf, cudaStream_t st) {
        return ops::stq_expert_input(x_bf16, T, lat, pl.gate_up_basis[rank], act_buf.p, st);
    }

    // The experts that a call's products read: `tables` holds the pointers of `count` experts for
    // each of the four matrices, on device rank `rank`. A call to a delivery reads its misses once
    // they have arrived.
    struct ExpertSource {
        const void* const* tables        = nullptr;
        int count                        = 0;
        std::size_t rank                 = 0;
        ExpertDelivery* delivery         = nullptr;
        const ExpertDelivery::Call* call = nullptr;
    };

    // run_experts_gpu of a layer whose banks are STQ rows, with the rank's tables of their input
    // bases and `input` from stq_input. A pair's rows are the same bits whatever route or split its
    // call takes.
    void run_stq_experts(const PreparedLayer& pl, const ExpertSource& from, const std::int32_t* ids,
                         const float* weights, const ops::StqExpertInput& input, int T,
                         bool is_wide, const ExpertScratch& scratch, unsigned long long* fixed_sums,
                         cudaStream_t st) {
        const auto& [route_buf, act_buf, gu_buf, mid_buf, dn_buf] = scratch;
        const std::size_t rank                                    = from.rank;
        const void* const* tables                                 = from.tables;
        const ExpertDelivery::Call* split                         = from.call;
        const int E = from.count, K = int(cfg.top_k_experts);
        const int lat = int(cfg.expert_latent_size), width = int(cfg.moe_intermediate);
        const int pairs = T * K, max_a = std::min(pairs, E);
        const RpbhInput& up_basis   = pl.gate_up_basis[rank];
        const RpbhInput& down_basis = pl.down_basis[rank];
        auto* gate_up               = static_cast<float*>(gu_buf.p);
        auto* middle                = static_cast<__nv_bfloat16*>(mid_buf.p);
        auto* const middle_space =
            static_cast<std::byte*>(act_buf.p) + ops::stq_expert_input_bytes(T, lat, up_basis);

        const auto route = [&](const std::int32_t* active_ids) {
            return gguf::moe_sort_routes(active_ids, pairs, E, route_buf.p, st);
        };
        const auto& widths = pl.stq_widths[rank];
        const ops::StqExpertBank gate_up_bank{tables + 2 * E, tables, &widths.gate_up};
        const ops::StqExpertBank down_bank{tables + 3 * E, tables + E, &widths.down};
        const ops::StqProductBanks form{
            .first      = gate_up_bank,
            .down       = down_bank,
            .input      = up_basis,
            .middle     = down_basis,
            .activation = {.kind  = ops::StqActivation::Kind::ClampedSwiglu,
                           .limit = cfg.swiglu_limit},
            .hidden     = lat,
            .width      = width,
            .top        = K,
            .experts    = E};
        if (ops::stq_products_supported(form, T)) {
            ops::StqProductPairs of{.ids = ids};
            if (split != nullptr) {
                of = {.ids = split->cached_ids, .missing_ids = split->missing_ids, .arrive = [&] {
                          from.delivery->await(st);
                      }};
            }
            ops::stq_products(form, T, input, of, {.fixed = fixed_sums, .weights = weights},
                              middle_space, st);
            return;
        }
        const auto multiply_gate_up = [&](const gguf::MoeRouting& routing) {
            ops::stq_expert_rows(gate_up_bank, 2 * width, lat, up_basis, routing, max_a, pairs,
                                 input, K, gate_up, ops::StqRowsOut::Fp32, st);
        };
        const auto multiply_down = [&](const gguf::MoeRouting& routing) {
            kernels::clamped_swiglu(gate_up, 2 * width, pairs, width, cfg.swiglu_limit, nullptr, K,
                                    middle, width, st);
            const auto rotated =
                ops::stq_expert_input(middle, pairs, width, down_basis, middle_space, st);
            ops::stq_expert_rows(down_bank, lat, width, down_basis, routing, max_a, pairs, rotated,
                                 1, dn_buf.p, ops::StqRowsOut::Fp32, st);
        };
        if (split == nullptr) {
            const auto routing = route(ids);
            multiply_gate_up(routing);
            multiply_down(routing);
        } else if (is_wide) {
            // The middles of a prompt call are many rows: quantize them once, for both sets.
            multiply_gate_up(route(split->cached_ids));
            from.delivery->await(st);
            multiply_gate_up(route(split->missing_ids));
            multiply_down(route(ids));
        } else {
            // The pairs the CPU computes are in neither set: their rows add nothing below.
            if (split->products != nullptr) {
                check_cuda(cudaMemsetAsync(dn_buf.p, 0, std::size_t(pairs) * lat * 4, st),
                           "zero the CPU's rows");
            }
            const auto cached = route(split->cached_ids);
            multiply_gate_up(cached);
            multiply_down(cached);
            from.delivery->await(st);
            const auto missing = route(split->missing_ids);
            multiply_gate_up(missing);
            multiply_down(missing);
        }
        gguf::moe_weighted_rows(static_cast<const float*>(dn_buf.p), ids, weights, T, K, lat,
                                fixed_sums, st);
    }

    // Run routed experts on one GPU (ids [T * top_k] into the source's tables, -1 for a pair that
    // is not its own, weights [T * top_k]) accumulating weighted latent outputs into `fixed_sums`
    // [T][exp_lat] (2^-32 fixed-point).
    void run_experts_gpu(const PreparedLayer& pl, const ExpertSource& from, const std::int32_t* ids,
                         const float* weights, const __nv_bfloat16* x_bf16, const float* x_guard,
                         int T, bool is_wide, const ExpertScratch& scratch,
                         unsigned long long* fixed_sums, cudaStream_t st) {
        const auto& [route_buf, act_buf, gu_buf, mid_buf, dn_buf] = scratch;
        if (pl.exp.stq_experts()) {
            const auto input =
                stq_input(pl, from.rank, x_bf16, T, int(cfg.expert_latent_size), act_buf, st);
            run_stq_experts(pl, from, ids, weights, input, T, is_wide, scratch, fixed_sums, st);
            return;
        }
        const void* const* tables         = from.tables;
        const ExpertDelivery::Call* split = from.call;
        const int E                       = from.count;
        const int K     = int(cfg.top_k_experts);
        const int lat   = int(cfg.expert_latent_size);
        const int width = int(cfg.moe_intermediate);
        const int pairs = T * K;
        const int max_a = std::min(pairs, E);

        gguf::MoeTable t_dn{tables + 3 * E, pl.exp.down_row_bytes, lat, width,
                            true,           options.nvfp4_a4};

        const bool bf16_dn = pl.exp.down_format == QType::BF16;
        const bool use_mat_dn =
            !bf16_dn && is_wide &&
            gguf::moe_matrix_supported(pl.exp.down_type, lat, width, true, options.nvfp4_a4);

        const auto project = [&](const std::int32_t* active_ids) {
            const auto routing = gguf::moe_sort_routes(active_ids, pairs, E, route_buf.p, st);
            const auto* quantized = static_cast<const void*>(nullptr); // the vector activation
            for (const auto& bank : pl.exp.gate_up_products(width, pairs)) {
                const void* const* experts = tables + std::ptrdiff_t(bank.table) * E;
                float* rows                = static_cast<float*>(gu_buf.p) + bank.offset;
                const gguf::MoeTable table{experts, bank.row_bytes, bank.rows,
                                           lat,     true,           options.nvfp4_a4};
                if (bank.format == QType::BF16) {
                    ops::bf16_expert_rows(experts, bank.rows, lat, routing.bounds, routing.sorted,
                                          routing.active, routing.active_count, max_a, pairs,
                                          x_bf16, K, rows, st);
                } else if (is_wide && gguf::moe_matrix_supported(bank.type, bank.rows, lat, true,
                                                                 options.nvfp4_a4)) {
                    const auto plan = gguf::moe_matrix_activation(bank.type, lat, options.nvfp4_a4);
                    gguf::quantize_moe_matrix_activation(plan, x_bf16, routing, pairs, K, act_buf.p,
                                                         st);
                    gguf::moe_matrix_product(bank.type, table, routing, max_a, pairs, true,
                                             act_buf.p, rows, st);
                    quantized = nullptr;
                } else {
                    // Split banks share the vector activation unless one reads it transposed.
                    const bool transposed = gguf::vector_activation_transposed(bank.type, T);
                    if (quantized == nullptr || transposed) {
                        gguf::quantize_vector_activation(x_bf16, lat, T, nullptr, act_buf.p, st,
                                                         transposed);
                    }
                    quantized = transposed ? nullptr : act_buf.p;
                    gguf::MoeOutput mo;
                    mo.f32          = rows;
                    const int chunk = gguf::moe_columns(T);
                    gguf::moe_vector_product(bank.type, table, routing, max_a, K, K, act_buf.p, T,
                                             mo, chunk, st);
                }
            }

            if (use_mat_dn) {
                const auto plan = gguf::moe_matrix_activation(pl.exp.down_type, width, options.nvfp4_a4);
                kernels::clamped_swiglu_matrix(static_cast<const float*>(gu_buf.p), pairs, width,
                                               cfg.swiglu_limit, x_guard, K, plan, routing,
                                               act_buf.p, st, pl.exp.split);
                gguf::moe_matrix_product(pl.exp.down_type, t_dn, routing, max_a, pairs, true, act_buf.p,
                                         static_cast<float*>(dn_buf.p), st);
            } else {
                kernels::clamped_swiglu(
                    static_cast<const float*>(gu_buf.p), pl.exp.gate_up_stride(width), pairs, width,
                    cfg.swiglu_limit, x_guard, K, static_cast<__nv_bfloat16*>(mid_buf.p), width, st,
                    pl.exp.split);
                if (bf16_dn) {
                    ops::bf16_expert_rows(tables + 3 * E, lat, width, routing.bounds, routing.sorted,
                                          routing.active, routing.active_count, max_a, pairs,
                                          static_cast<const __nv_bfloat16*>(mid_buf.p), 1,
                                          static_cast<float*>(dn_buf.p), st);
                    return;
                }
                gguf::quantize_vector_activation(
                    static_cast<const __nv_bfloat16*>(mid_buf.p), width, pairs, nullptr, act_buf.p, st,
                    gguf::vector_activation_transposed(pl.exp.down_type, pairs));
                gguf::MoeOutput mo;
                mo.weighted = fixed_sums;
                mo.weights  = weights;
                const int chunk = gguf::moe_columns(T);
                gguf::moe_vector_product(pl.exp.down_type, t_dn, routing, max_a, 1, K, act_buf.p, pairs,
                                         mo, chunk, st);
            }
        };
        if (split) {
            project(split->cached_ids);
            from.delivery->await(st);
            project(split->missing_ids);
        } else {
            project(ids);
        }
        // Matrix and BF16 products write disjoint rows for the two sets. Weigh all routed pairs once.
        if (use_mat_dn || bf16_dn) {
            gguf::moe_weighted_rows(static_cast<const float*>(dn_buf.p), ids, weights, T, K, lat,
                                    fixed_sums, st);
        }
    }

    // run_experts_gpu of the experts that rank `rank`'s delivery serves from host memory or files,
    // with the CPU's share of a decode call's misses. `ids` are those of the delivery's tables;
    // `scales` are the guard's factors, or ones where the call has no guard.
    void run_delivered(const PreparedLayer& pl, std::size_t rank, const std::int32_t* ids,
                       const float* weights, const __nv_bfloat16* x_bf16, const float* x_guard,
                       const float* scales, int T, bool is_wide, const ExpertScratch& scratch,
                       unsigned long long* fixed_sums, cudaStream_t st) {
        ExpertDelivery& from   = rank == 0 ? *delivery : *expert_peers[rank].delivery;
        const CpuExperts* cpu  = rank == 0 ? cpu_experts.get() : expert_peers[rank].cpu.get();
        void* const cpu_buffer = rank == 0 ? d_cpu_input_buf.p : expert_peers[rank].cpu_input.p;
        const auto block       = std::size_t(pl.moe_idx);
        const int lat          = int(cfg.expert_latent_size);
        const bool stq         = pl.exp.stq_experts();
        const ops::StqExpertInput stq_x =
            stq ? stq_input(pl, rank, x_bf16, T, lat, scratch.act, st) : ops::StqExpertInput{};
        std::vector<ExpertDelivery::Input> cpu_in;
        if (cpu != nullptr && !pl.exp.bf16_experts() && !is_wide && T <= CpuExperts::kMaxTokens &&
            cpu->supports(block)) {
            if (stq) {
                cpu_in.push_back({stq_x.codes, std::size_t(T) * lat});
                cpu_in.push_back({stq_x.scales, std::size_t(T) * sizeof(float)});
            } else {
                gguf::quantize_vector_activation(
                    x_bf16, lat, T, nullptr, cpu_buffer, st,
                    gguf::vector_activation_transposed(pl.exp.gate_up_type, T));
                cpu_in.push_back({cpu_buffer, cpu->activation_bytes(block, T)});
            }
            cpu_in.push_back({weights, cpu->weight_bytes(T)});
            if (!stq) { cpu_in.push_back({scales, CpuExperts::scale_bytes(T)}); }
        }
        const auto call =
            from.begin(block, ids, std::uint32_t(T * int(cfg.top_k_experts)), st, cpu_in);
        const auto [first, last] = expert_range(rank);
        const ExpertSource source{from.tables(block), int(last - first), rank, &from, &call};
        if (stq) {
            run_stq_experts(pl, source, ids, weights, stq_x, T, is_wide, scratch, fixed_sums, st);
        } else {
            run_experts_gpu(pl, source, ids, weights, x_bf16, x_guard, T, is_wide, scratch,
                            fixed_sums, st);
        }
        if (call.products != nullptr) {
            kernels::add_fixed(fixed_sums, call.products, call.cpu, std::int64_t(T) * lat, st);
        }
    }

    // Whether a call of T tokens runs block `pl`'s routed experts as a narrow one: on the vector
    // kernels, with a CPU share of the experts the cache lacks. Up to 8 tokens always, up to
    // CpuExperts::kMaxTokens where the first device's cache holds fewer experts than it serves and
    // the CPU computes a share. A wider call copies every miss. So does a prompt with experts on
    // disk: the drive takes the time there, not the bus.
    [[nodiscard]] bool vector_call(const PreparedLayer& pl, int T, bool prompt) const {
        if (T <= gguf::kMaxVectorColumns) { return true; }
        if (T > CpuExperts::kMaxTokens || !delivery || !cpu_experts || pl.exp.bf16_experts()) {
            return false;
        }
        if (prompt && model.expert_residency() != ExpertResidency::Host) { return false; }
        const auto memory = delivery->memory();
        return memory.cache_slots < memory.experts &&
               cpu_experts->supports(std::size_t(pl.moe_idx));
    }

    // Rank `rank`'s part of a MoE call that several devices divide: the call's pairs of the experts
    // it holds or serves, whose ids go to `own` (`ids` itself may be it).
    void expert_part(const PreparedLayer& pl, std::size_t rank, const std::int32_t* ids,
                     std::int32_t* own, const float* weights, const __nv_bfloat16* x_bf16,
                     const float* x_guard, const float* scales, int T, bool is_wide,
                     const ExpertScratch& scratch, unsigned long long* fixed_sums,
                     cudaStream_t st) {
        const int pairs = T * int(cfg.top_k_experts);
        if (delivery) {
            const auto [first, last] = expert_range(rank);
            gguf::moe_local_experts(ids, pairs, int(first), int(last), own, st);
            run_delivered(pl, rank, own, weights, x_bf16, x_guard, scales, T, is_wide, scratch,
                          fixed_sums, st);
            return;
        }
        gguf::moe_keep_experts(ids, pairs, static_cast<const std::int32_t*>(pl.rank_held[rank].p),
                               own, st);
        run_experts_gpu(pl,
                        {.tables = static_cast<const void* const*>(pl.rank_tables[rank].p),
                         .count  = int(cfg.num_experts),
                         .rank   = rank},
                        own, weights, x_bf16, x_guard, T, is_wide, scratch, fixed_sums, st);
    }

    // The position below which a sparse layer's token attends to every key: the indexer has no more
    // pools than it selects.
    int dense_below() const {
        const int kpool = int(cfg.index_kpool);
        return (int(cfg.index_topk) / kpool - (cfg.index_select_tail ? 1 : 0) + 1) * kpool;
    }

    // The rows of a call, or of one chunk of a prompt span, as run_block() reads and writes them.
    struct BlockRows {
        int tokens                    = 0;
        float* h                      = nullptr; // [tokens][hc][H], the residual streams
        const std::int32_t* positions = nullptr;
        kernels::RopeAxes axes;                  // with images: what turns the rows' heads
        const std::int32_t* sequences = nullptr; // null: every row is sequence `sequence`'s
        const std::int32_t* slots     = nullptr;
        int sequence                  = 0;
        int first_position            = -1;
        bool prompt                   = false;
        int drafted_after             = 0; // the last rows whose selections the drafter keeps
        // The Engram rows [engram block][engram_tokens][column] from this chunk's first token of
        // block 0 on, and which of the chunk's tokens have them.
        const std::uint8_t* engram       = nullptr;
        std::size_t engram_tokens        = 0;
        const std::uint8_t* engram_valid = nullptr;
    };

    // Re-uploads a paused prompt's tokens, positions and rotary axes after nested work ran on the
    // same executor. The paused prompt's residual streams and Engram rows live in pause buffers.
    void restage_prompt(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                        std::uint32_t pos0) {
        staged->synchronize();
        const int T = int(tokens.size());
        auto* h_tok = static_cast<std::int32_t*>(h_meta->data());
        auto* h_pos = h_tok + max_t;
        std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
        for (int i = 0; i < T; ++i) { h_pos[i] = int(pos0) + i; }
        check_cuda(cudaMemcpyAsync(d_tokens.p, h_tok, std::size_t(T) * 4,
                                   cudaMemcpyHostToDevice, stream),
                   "restage tokens");
        check_cuda(cudaMemcpyAsync(d_positions.p, h_pos, std::size_t(T) * 4,
                                   cudaMemcpyHostToDevice, stream),
                   "restage pos");
        if (tower) {
            std::uint32_t seq_arr[1] = {sequence};
            stage_axes(seq_arr, h_pos, T, h_axes.get(), d_axes.p);
        }
        staged->record(stream);
    }

    // Core forward body (runs on already-uploaded d_tokens, d_positions, d_sequences, d_engram_*).
    // With `between` (a paused prompt), the rows and Engram buffers are the dedicated pause
    // buffers, and tokens/positions/axes are restaged after each pause.
    void execute_body(int T, int single_seq, bool multi_seq, int logit_rows,
                      const std::int32_t* slots_override, bool is_prefill, int logit_dst_row = 0,
                      int first_position = -1, const Between* between = nullptr,
                      float* h_override = nullptr, const std::uint8_t* engram_override = nullptr,
                      const std::uint8_t* valid_override = nullptr,
                      std::span<const std::int32_t> restage_tokens = {},
                      std::uint32_t restage_pos0 = 0) {
        const bool paused = between != nullptr;
        const bool engram = engram_reader != nullptr && hasher != nullptr;
        const BlockRows rows{
            .tokens         = T,
            .h              = paused ? h_override : static_cast<float*>(d_h.p),
            .positions      = static_cast<const std::int32_t*>(d_positions.p),
            .axes           = {static_cast<const std::int32_t*>(d_axes.p), T},
            .sequences      = multi_seq ? static_cast<const std::int32_t*>(d_sequences.p) : nullptr,
            .slots          = slots_override,
            .sequence       = single_seq,
            .first_position = first_position,
            .prompt         = is_prefill,
            .drafted_after  = logit_rows == 0 ? 0 : is_prefill ? 1 : T,
            .engram         = paused && engram ? engram_override
                                              : static_cast<const std::uint8_t*>(d_engram_raw.p),
            .engram_tokens  = std::size_t(T),
            .engram_valid   = paused && engram ? valid_override
                                              : static_cast<const std::uint8_t*>(d_engram_valid.p)};
        embed(static_cast<const std::int32_t*>(d_tokens.p), T, rows.h);
        const std::size_t pause_blocks = cfg.num_hidden_layers > 1 ? cfg.num_hidden_layers - 1 : 0;
        const double pause_share = pause_blocks != 0 ? 1.0 / double(pause_blocks) : 0.0;
        double paused_share      = 0.0;
        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            run_block(il, rows);
            if (paused && il + 1 < cfg.num_hidden_layers) {
                const double share =
                    il + 1 == pause_blocks ? 1.0 - paused_share : pause_share;
                paused_share += share;
                (*between)(share);
                settle_graph();
                if (!restage_tokens.empty()) {
                    restage_prompt(static_cast<std::uint32_t>(rows.sequence), restage_tokens,
                                   restage_pos0);
                }
            }
        }
        if (logit_rows > 0) { head(rows.h, T, logit_rows, logit_dst_row); }
    }

    // Before calls outside a graph: a kernel that loads at its first launch while a graph waits on
    // the device for the experts' host service never returns, so such a graph ends first.
    void settle_graph() {
        if (!graph_waits) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        graph_waits = false;
    }

    // A decode or verification call of T staged rows, whose logits it keeps. Up to
    // kMaxDecodeGraphT rows run from a graph: first without it, so that every kernel is loaded
    // before the capture, then captured and replayed.
    void run_rows(int T) {
        const auto body = [&] { execute_body(T, 0, true, T, nullptr, false); };
        if (!options.cuda_graphs || T > kMaxDecodeGraphT) {
            settle_graph();
            body();
            return;
        }
        GraphEntry& entry = decode_graphs[T];
        if (!entry.warmed) {
            settle_graph();
            body();
            entry.warmed = true;
            return;
        }
        if (entry.eager) {
            settle_graph();
            body();
            return;
        }
        if (!entry.exec.ready()) {
            settle_graph();
            const auto capture = [&] { entry.def.capture(stream, body); };
            if (!entry.exec.install(entry.def, options.allow_eager_on_oom, capture)) {
                entry.def.reset();
                entry.eager = true;
                body();
                return;
            }
        }
        for_deliveries([](auto, ExpertDelivery& from, auto, auto) { from.settle(); });
        entry.exec.launch(stream);
        graph_waits = delivery != nullptr;
    }

    // Token embeddings -> stream 0, then replicated across the streams.
    void embed(const std::int32_t* tokens, int T, float* h) {
        const int H = int(cfg.hidden_size), S = int(cfg.hc_mult);
        if (token_embedding.is_stq) {
            ops::detail::orbit_table_rows(token_embedding.w, tokens, T, h, std::int64_t(S) * H,
                                          stream);
        } else {
            ops::detail::table_rows(token_embedding.w, tokens, T, h, std::int64_t(S) * H, stream);
        }
        const std::int64_t stride = std::int64_t(S) * H;
        for (const ImageRows& piece : step_images) {
            check_cuda(cudaMemcpyAsync(d_media.p, piece.embeddings.data(),
                                       piece.embeddings.size() * 2, cudaMemcpyHostToDevice, stream),
                       "image rows H2D");
            kernels::place_rows(static_cast<const __nv_bfloat16*>(d_media.p),
                                int(piece.embeddings.size() / std::size_t(H)), H,
                                h + piece.row * stride, stride, stream);
        }
        kernels::expand_streams(h, T, S, H, stream);
    }

    // ---- Images ---------------------------------------------------------------------------------

    void plan_vision() {
        if (!model.vision_config()) {
            throw std::invalid_argument("Hy4-Flash: images need the model's vision tower");
        }
        const VisionConfig& vc   = *model.vision_config();
        const std::uint64_t cell = std::uint64_t(vc.spatial_merge) * vc.spatial_merge;
        const std::uint64_t patches =
            std::min(cell * options.image_cells,
                     vc.max_pixels / (std::uint64_t(vc.patch_size) * vc.patch_size));
        tower            = std::make_unique<VisionTower>(model, std::uint32_t(patches));
        d_media          = DeviceBuffer(
            2 * std::max<std::size_t>(std::size_t(patches) * vc.patch_features(),
                                      std::size_t(options.image_cells) * cfg.hidden_size));
        image_positions.resize(options.sequences);
        const std::size_t axis_row = kernels::kRopeAxisRows * sizeof(std::int32_t);
        d_axes = DeviceBuffer(std::size_t(max_t) * axis_row);
        h_axes = std::make_unique<PinnedHostBuffer>(std::size_t(staging_tokens()) * axis_row);
        if (drafter) {
            const std::size_t rows = std::size_t(drafter->sequences) * drafter->cfg.drafts;
            d_draft_axes           = DeviceBuffer(rows * axis_row);
            h_draft_axes           = std::make_unique<PinnedHostBuffer>(rows * axis_row);
            d_draft_axes.fill(0);
        }
        workspace_bytes_total += vision_bytes();
    }

    [[nodiscard]] std::uint64_t vision_bytes() const noexcept {
        return tower ? std::uint64_t(d_media.bytes) + d_axes.bytes + d_draft_axes.bytes : 0;
    }

    // The rotary positions of n rows at token positions `at`, of `sequences` (one of them: of all
    // the rows), from `host` to `to`; none without image_cells.
    kernels::RopeAxes stage_axes(std::span<const std::uint32_t> sequences, const std::int32_t* at,
                                 int n, PinnedHostBuffer* host, void* to) {
        if (!tower) { return {}; }
        auto* out        = static_cast<std::int32_t*>(host->data());
        const int kpool  = int(cfg.index_kpool);
        const auto place = [&](int first_axis, int row, const ImagePositions::Axes& axes) {
            for (int axis = 0; axis < 3; ++axis) {
                out[std::size_t(first_axis + axis) * n + row] = axes[std::size_t(axis)];
            }
        };
        for (int row = 0; row < n; ++row) {
            const auto& images =
                image_positions.at(sequences[sequences.size() == 1 ? 0 : std::size_t(row)]);
            place(0, row, images.at(std::uint32_t(at[row])));
            place(3, row, images.at(std::uint32_t(at[row] - at[row] % kpool)));
        }
        check_cuda(cudaMemcpyAsync(to, out,
                                   std::size_t(n) * kernels::kRopeAxisRows * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "rotary positions H2D");
        return {static_cast<const std::int32_t*>(to), n};
    }

    std::uint32_t encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                               std::span<std::uint16_t> rows) {
        if (!tower) { throw std::invalid_argument("Hy4-Flash encode_image: no vision tower"); }
        const VisionConfig& vc = tower->config();
        const int m            = int(vc.spatial_merge);
        if (grid_w <= 0 || grid_h <= 0 || grid_w % m != 0 || grid_h % m != 0 ||
            std::uint64_t(grid_w) * std::uint64_t(grid_h) > tower->max_patches() ||
            patches.size() != std::size_t(grid_w) * grid_h * vc.patch_features()) {
            throw std::invalid_argument("Hy4-Flash encode_image: invalid image");
        }
        const std::uint32_t span =
            VisionConfig::span_tokens(std::uint32_t(grid_h / m), std::uint32_t(grid_w / m));
        if (span > options.image_cells || rows.size() != std::size_t(span) * cfg.hidden_size) {
            throw std::invalid_argument("Hy4-Flash encode_image: the image exceeds its rows");
        }
        device.activate_rank(0);
        settle_graph();
        auto* media = static_cast<__nv_bfloat16*>(d_media.p);
        check_cuda(cudaMemcpyAsync(media, patches.data(), patches.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "image patches H2D");
        WorkspaceArena scratch(DeviceSpan{d_regions.p, d_regions.bytes});
        tower->encode(media, grid_w, grid_h, media, scratch, stream);
        check_cuda(cudaMemcpyAsync(rows.data(), media, rows.size() * 2, cudaMemcpyDeviceToHost,
                                   stream),
                   "image rows D2H");
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        return span;
    }

    // A prompt call's images, checked against its rows and kept while it runs.
    class StepImages {
    public:
        StepImages(Impl& impl, std::span<const ImageRows> images, std::size_t tokens)
            : impl_(impl) {
            if (images.empty()) { return; }
            if (!impl.tower) {
                throw std::invalid_argument("Hy4-Flash forward: images need the vision tower");
            }
            const std::size_t hidden = impl.cfg.hidden_size;
            std::size_t next         = 0;
            for (const ImageRows& piece : images) {
                const std::size_t count = piece.embeddings.size() / hidden;
                if (count == 0 || piece.embeddings.size() % hidden != 0 || piece.row < next ||
                    piece.row + count > tokens || count > impl.options.image_cells) {
                    throw std::invalid_argument("Hy4-Flash forward: image rows outside the call or "
                                                "out of order");
                }
                next = piece.row + count;
            }
            impl.step_images = images;
        }
        ~StepImages() { impl_.step_images = {}; }
        StepImages(const StepImages&)            = delete;
        StepImages& operator=(const StepImages&) = delete;

    private:
        Impl& impl_;
    };

    // The pieces of `images` within rows [begin, end), rows counted from begin.
    [[nodiscard]] std::vector<ImageRows> slice_images(std::span<const ImageRows> images,
                                                      std::size_t begin, std::size_t end) const {
        const std::size_t hidden = cfg.hidden_size;
        std::vector<ImageRows> out;
        for (const ImageRows& piece : images) {
            const std::size_t count = piece.embeddings.size() / hidden;
            const std::size_t from  = std::max<std::size_t>(piece.row, begin);
            const std::size_t to    = std::min<std::size_t>(piece.row + count, end);
            if (from >= to) { continue; }
            out.push_back({std::uint32_t(from - begin),
                           piece.embeddings.subspan((from - piece.row) * hidden,
                                                    (to - from) * hidden)});
        }
        return out;
    }

    // Output iHC collapse + final norm + output head for the last `logit_rows` of the T rows at h.
    void head(const float* h, int T, int logit_rows, int logit_dst_row) {
        const int H = int(cfg.hidden_size), S = int(cfg.hc_mult);
        kernels::ihc_head_norm(h + std::int64_t(T - logit_rows) * S * H, hc_head_fn, hc_head_scale,
                               hc_head_base, final_norm, static_cast<float*>(d_hc_scratch.p),
                               logit_rows, S, H, cfg.rms_norm_eps, cfg.hc_eps,
                               static_cast<__nv_bfloat16*>(d_head_in.p), nullptr, stream);
        project_bf16(output_head, static_cast<const __nv_bfloat16*>(d_head_in.p), logit_rows,
                     static_cast<__nv_bfloat16*>(d_logits_bf16.p) +
                         std::int64_t(logit_dst_row) * cfg.vocab_size);
    }

    // Block `il` over a call's rows, whose other buffers hold nothing between blocks.
    void run_block(std::uint32_t il, const BlockRows& rows) {
        const int T              = rows.tokens;
        const int H       = int(cfg.hidden_size);
        const int S       = int(cfg.hc_mult);
        const int kv_l    = int(cfg.kv_lora_rank);
        const int qk_r    = int(cfg.qk_rope_head_dim);
        const int qk_n    = int(cfg.qk_nope_head_dim);
        const int v_dim   = int(cfg.v_head_dim);
        const int idx_h   = int(cfg.index_heads);
        const int idx_d   = int(cfg.index_dim);
        const int kpool   = int(cfg.index_kpool);
        const int lat     = int(cfg.expert_latent_size);
        const int top_k   = int(cfg.top_k_experts);
        const auto* d_pos        = rows.positions;
        const auto* d_seq        = rows.sequences;
        const int single_seq     = rows.sequence;
        const int first_position = rows.first_position;
        auto* h_ptr              = rows.h;
        // A prompt's run of one sequence, whose attention and indexer run as matrix products.
        const bool prompt_run = T > kSplitTokens && first_position >= 0;
        const bool offload    = delivery != nullptr;
        const auto& pl        = layers[il];

        // 2a. Engram
        if (pl.engram_idx >= 0 && engram_reader != nullptr) {
            const int n_cols              = int(cfg.engram.columns());
            const int hd                  = int(cfg.engram.head_dim);
            const std::uint8_t* raw_layer = rows.engram + std::size_t(pl.engram_idx) *
                                                              rows.engram_tokens * n_cols *
                                                              engram_row_bytes;
            // d_eng_kv holds the decoded rows until the projection writes it.
            Tensor decoded(d_eng_kv.p, DType::FP32, {n_cols * hd, T});
            const Tensor stored(const_cast<std::uint8_t*>(raw_layer), DType::U8,
                                {int(engram_row_bytes), n_cols * T});
            if (d_engram_tables.p != nullptr) {
                const Tensor table(static_cast<std::int32_t*>(d_engram_tables.p) +
                                       std::int64_t(pl.engram_idx) * ops::kNgramStepTableWords,
                                   DType::I32, {ops::kNgramStepTableWords});
                ops::ngram_embed_step_rows(stored, table, n_cols, decoded, stream);
            } else {
                ops::ngram_embed_rows(stored, options.engram_format, n_cols, decoded, stream);
            }
            kernels::engram_norm(static_cast<const float*>(d_eng_kv.p), T, n_cols, hd,
                                 pl.eng_lookup_norm, rows.engram_valid,
                                 static_cast<__nv_bfloat16*>(d_eng_rows.p), stream);
            project_f32(pl.eng_kv, static_cast<const __nv_bfloat16*>(d_eng_rows.p), T,
                        static_cast<float*>(d_eng_kv.p));
            kernels::engram_apply({h_ptr, static_cast<const float*>(d_eng_kv.p), pl.eng_kv_b,
                                   pl.eng_gate, pl.eng_pre_gamma, pl.eng_hc_scale,
                                   rows.engram_valid, T, S, H},
                                  stream);
        }

        // 2b. Attention iHC pre + input_norm
        kernels::ihc_mix_split({h_ptr, pl.hc_attn.fn, static_cast<float*>(d_hc_scratch.p), T, S, H,
                                pl.hc_attn.scale, pl.hc_attn.base, cfg.rms_norm_eps, cfg.hc_eps,
                                cfg.hc_magnitude, static_cast<float*>(d_pre.p),
                                static_cast<float*>(d_post.p)},
                               stream);
        kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.input_norm, T, S, H,
                              cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                              static_cast<float*>(d_norm_f32.p), stream);

        // 2c. Gated MLA + Sinks (SWA or Sparse)
        const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
        const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);
        const float* freq    = static_cast<const float*>(pl.is_swa ? freq_swa.p : freq_sparse.p);

        project_shared({{&pl.q_a, static_cast<float*>(d_q_a.p)},
                        {&pl.gate, static_cast<float*>(d_attn_gate.p)}},
                       cur_bf16, T);
        kernels::rms_rows(static_cast<const float*>(d_q_a.p), cfg.q_lora_rank, int(cfg.q_lora_rank),
                          T, pl.q_a_norm, cfg.rms_norm_eps,
                          static_cast<__nv_bfloat16*>(d_q_a_bf16.p), nullptr, stream);
        project_f32(pl.q_b, static_cast<const __nv_bfloat16*>(d_q_a_bf16.p), T,
                    static_cast<float*>(d_q_b.p));
        kernels::split_rotate_q(static_cast<const float*>(d_q_b.p), T, pl.heads, qk_n, qk_r, d_pos,
                                freq, static_cast<__nv_bfloat16*>(d_q_nope_bf16.p),
                                static_cast<float*>(d_q_pe.p), stream, rows.axes);

        // Absorbed q_nope: [T][heads][qk_n] @ k_b[heads][kv_l][qk_n].T -> [T][heads][kv_l]
        const bool fused = pl.kv_b.is_stq;
        const __nv_bfloat16* kb_bf16 =
            fused ? fused_head_weights(pl.kv_b, false) : head_weights_bf16(pl.k_b);
        kernels::batched_head_gemm_bf16_f32(
            T, pl.heads, kv_l, qk_n, static_cast<const __nv_bfloat16*>(d_q_nope_bf16.p), qk_n,
            pl.heads * qk_n, kb_bf16, static_cast<float*>(d_q_abs.p), kv_l, pl.heads * kv_l, stream,
            fused);
        kernels::pack_absorbed_q(static_cast<const float*>(d_q_abs.p),
                                 static_cast<const float*>(d_q_pe.p), T, pl.heads, kv_l, qk_r,
                                 static_cast<__half*>(d_q_packed.p), stream);

        // KV latent -> cache
        project_f32(pl.kv_a_mqa, cur_bf16, T, static_cast<float*>(d_kv_pe.p));
        __half* kv_cache = static_cast<__half*>(pl.is_swa ? swa_caches[pl.swa_idx].p
                                                          : sparse_caches[pl.sparse_idx].p);
        const std::int64_t kv_seq_stride =
            std::int64_t(pl.is_swa ? swa_ring : int(options.max_context)) * lat_dim;
        kernels::mla_kv_post({static_cast<const float*>(d_kv_pe.p), T, kv_l, qk_r, pl.kv_a_norm,
                              cfg.rms_norm_eps, d_pos, rows.slots, freq, kv_cache, kv_seq_stride,
                              d_seq, single_seq, pl.is_swa ? swa_ring : 0, pl.kv_b.w.rpbh,
                              rows.axes},
                             stream);

        // Sparse indexer
        if (!pl.is_swa) {
            const int si = pl.sparse_idx;
            project_f32(pl.idx_q_b, static_cast<const __nv_bfloat16*>(d_q_a_bf16.p), T,
                        static_cast<float*>(d_idx_q.p));
            kernels::rotate_heads_f32(static_cast<float*>(d_idx_q.p), T, idx_h, idx_d, qk_r, d_pos,
                                      freq, stream, rows.axes);
            project_f32(pl.idx_k, cur_bf16, T, static_cast<float*>(d_idx_k.p));
            kernels::rms_rows(static_cast<const float*>(d_idx_k.p), idx_d, idx_d, T, pl.idx_k_norm,
                              cfg.rms_norm_eps, nullptr, static_cast<float*>(d_idx_k.p), stream);
            kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_value,
                              static_cast<const float*>(d_idx_k.p), static_cast<float*>(d_idx_iv.p),
                              stream);
            kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_gate,
                              static_cast<const float*>(d_idx_k.p), static_cast<float*>(d_idx_ig.p),
                              stream);
            kernels::indexer_pool_update(
                {static_cast<const float*>(d_idx_iv.p), static_cast<const float*>(d_idx_ig.p), T,
                 idx_d, qk_r, kpool, tail_ring, d_pos, d_seq, single_seq, pl.idx_comp_ape,
                 pl.idx_comp_norm, cfg.rms_norm_eps, freq, static_cast<float*>(tail_iv[si].p),
                 static_cast<float*>(tail_ig[si].p), std::int64_t(tail_ring) * idx_d,
                 static_cast<__half*>(pool_caches[si].p), std::int64_t(max_pools) * idx_d,
                 rows.axes},
                stream);
            kernels::gemm_f32(idx_h, T, H, pl.idx_proj, cur_f32, static_cast<float*>(d_idx_w.p),
                              stream);
            const float w_scale = 1.0F / std::sqrt(float(idx_d * idx_h));
            const kernels::IndexerScoreArgs score{static_cast<const float*>(d_idx_q.p),
                                                  static_cast<const float*>(d_idx_w.p),
                                                  w_scale,
                                                  T,
                                                  idx_h,
                                                  idx_d,
                                                  kpool,
                                                  max_pools,
                                                  d_pos,
                                                  d_seq,
                                                  single_seq,
                                                  static_cast<const __half*>(pool_caches[si].p),
                                                  std::int64_t(max_pools) * idx_d,
                                                  static_cast<float*>(d_idx_scores.p)};
            if (prompt_run) {
                kernels::indexer_prompt_scores(score, first_position,
                                               std::clamp(dense_below() - first_position, 0, T),
                                               d_attn_v.p, d_attn_v.bytes, stream);
            } else {
                kernels::indexer_scores(score, stream);
            }
            kernels::indexer_select_pools(static_cast<const float*>(d_idx_scores.p), max_pools, T,
                                          d_pos, kpool, int(cfg.index_topk), cfg.index_select_tail,
                                          static_cast<std::int32_t*>(d_vis_pos.p),
                                          static_cast<std::int32_t*>(d_vis_count.p), stream);
            if (drafter && drafter->place_of[il] >= 0 && rows.drafted_after > 0) {
                keep_choices(drafter->place_of[il], T, rows.drafted_after);
            }
        }

        // Absorbed MLA attention
        if (prompt_run) {
            kernels::mla_prompt_attention(
                {.q              = static_cast<const __half*>(d_q_packed.p),
                 .tokens         = T,
                 .heads          = pl.heads,
                 .kv_lora        = kv_l,
                 .qk_rope        = qk_r,
                 .first_position = first_position,
                 .cache          = kv_cache + std::int64_t(single_seq) * kv_seq_stride,
                 .ring           = pl.is_swa ? swa_ring : 0,
                 .window_size    = pl.is_swa ? int(cfg.sliding_window) : 0,
                 .dense_below    = pl.is_swa ? 0 : dense_below(),
                 .vis_pos   = pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_pos.p),
                 .vis_count = pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_count.p),
                 .top_k     = pl.is_swa ? 0 : int(cfg.index_topk),
                 .sinks     = pl.sinks,
                 .scale     = 1.0F / std::sqrt(float(cfg.qk_head_dim())),
                 .out       = static_cast<__nv_bfloat16*>(d_attn_lat.p)},
                d_attn_v.p, d_attn_v.bytes, stream);
        } else {
            kernels::mla_attention(
                {static_cast<const __half*>(d_q_packed.p),
                 T,
                 pl.heads,
                 kv_l,
                 qk_r,
                 d_pos,
                 d_seq,
                 single_seq,
                 kv_cache,
                 kv_seq_stride,
                 pl.is_swa ? swa_ring : 0,
                 pl.is_swa ? int(cfg.sliding_window) : 0,
                 pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_pos.p),
                 pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_count.p),
                 int(cfg.index_topk),
                 pl.sinks,
                 1.0F / std::sqrt(float(cfg.qk_head_dim())),
                 T <= kSplitTokens ? attention_splits(pl.is_swa) : 1,
                 static_cast<float*>(d_attn_partial.p),
                 static_cast<__nv_bfloat16*>(d_attn_lat.p)},
                stream);
        }

        // Project latent value output: [T][heads][kv_l] @ v_b[heads][v_dim][kv_l].T ->
        // [T][heads][v_dim]
        const __nv_bfloat16* vb_bf16 =
            fused ? fused_head_weights(pl.kv_b, true) : head_weights_bf16(pl.v_b);
        kernels::batched_head_gemm_bf16_f32(
            T, pl.heads, v_dim, kv_l, static_cast<const __nv_bfloat16*>(d_attn_lat.p), kv_l,
            pl.heads * kv_l, vb_bf16, static_cast<float*>(d_attn_v.p), v_dim, pl.heads * v_dim,
            stream);

        // Output gate + projection + sandwich post_attention_norm + iHC post
        kernels::mla_gate_mul(static_cast<const float*>(d_attn_v.p),
                              static_cast<const float*>(d_attn_gate.p), T, pl.heads * v_dim,
                              static_cast<__nv_bfloat16*>(d_attn_gated.p), stream);
        project_f32(pl.output, static_cast<const __nv_bfloat16*>(d_attn_gated.p), T,
                    static_cast<float*>(d_sub_out.p));
        kernels::rms_rows(static_cast<const float*>(d_sub_out.p), H, H, T, pl.post_attention_norm,
                          cfg.rms_norm_eps, nullptr, static_cast<float*>(d_sub_out.p), stream);
        kernels::ihc_post(h_ptr, static_cast<const float*>(d_sub_out.p),
                          static_cast<const float*>(d_post.p), T, S, H, stream);

        // 2d. FFN iHC pre + ffn_norm
        kernels::ihc_mix_split({h_ptr, pl.hc_ffn.fn, static_cast<float*>(d_hc_scratch.p), T, S, H,
                                pl.hc_ffn.scale, pl.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps,
                                cfg.hc_magnitude, static_cast<float*>(d_pre.p),
                                static_cast<float*>(d_post.p)},
                               stream);
        kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.ffn_norm, T, S, H,
                              cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                              static_cast<float*>(d_norm_f32.p), stream);

        // 2e. Dense MLP (layer 0) or Latent MoE (layers 1..N-1)
        if (pl.is_dense) {
            project_shared({{&pl.mlp_gate, static_cast<float*>(d_dense_gate.p)},
                            {&pl.mlp_up, static_cast<float*>(d_dense_up.p)}},
                           cur_bf16, T);
            kernels::swiglu(static_cast<const float*>(d_dense_gate.p),
                            static_cast<const float*>(d_dense_up.p), T, int(cfg.intermediate_size),
                            static_cast<__nv_bfloat16*>(d_dense_mid.p), stream);
            project_f32(pl.mlp_down, static_cast<const __nv_bfloat16*>(d_dense_mid.p), T,
                        static_cast<float*>(d_sub_out.p));
        } else {
            // Router (FP32) + sigmoid + bias + top-16
            kernels::gemm_f32(int(cfg.num_experts), T, H, pl.router, cur_f32,
                              static_cast<float*>(d_router_lg.p), stream);
            ExpertRouteBias held_bias{};
            if (offload && options.expert_route_bias != 0.0F &&
                (!rows.prompt || options.expert_route_bias_prompts)) {
                held_bias =
                    delivery->route_bias(std::size_t(pl.moe_idx), options.expert_route_bias);
            }
            kernels::route_sigmoid_bias(static_cast<const float*>(d_router_lg.p), pl.router_bias, T,
                                        int(cfg.num_experts), top_k, cfg.routed_scaling_factor,
                                        static_cast<std::int32_t*>(d_exp_ids.p),
                                        static_cast<float*>(d_exp_wt.p), stream, held_bias);

            // Latent down projection: [T][H] -> [T][exp_lat] BF16 (guarded if needed)
            // The shared expert's STQ rows take the same codes; blocks run after the experts.
            const bool shared_first = pl.shared_gate.is_stq && pl.shared_up.is_stq;
            const Projection routed{&pl.routed_down, static_cast<float*>(d_routed_in.p)};
            const Projection gate{&pl.shared_gate, static_cast<float*>(d_shared_gate.p)};
            const Projection up{&pl.shared_up, static_cast<float*>(d_shared_up.p)};
            if (shared_first) {
                project_shared({routed, gate, up}, cur_bf16, T);
            } else {
                project_shared({routed}, cur_bf16, T);
            }
            kernels::f32_to_bf16(static_cast<const float*>(d_routed_in.p),
                                 static_cast<__nv_bfloat16*>(d_routed_bf16.p),
                                 std::int64_t(T) * lat, stream);
            bool need_guard = false;
            for (const auto& bank : pl.exp.gate_up_products(1, 1)) {
                need_guard = need_guard || (is_gguf(bank.format) &&
                                            (gguf::vector_activation_f16_sums(bank.type) ||
                                             gguf::matrix_activation_f16_sums(bank.type)));
            }
            float* exp_guard = nullptr;
            if (need_guard) {
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_routed_bf16.p), lat, T,
                                       static_cast<float*>(d_guard_scale.p), stream);
                exp_guard = static_cast<float*>(d_guard_scale.p);
            }

            // Zero fixed-point sums
            check_cuda(cudaMemsetAsync(d_moe_fixed.p, 0, std::size_t(T) * lat * 8, stream),
                       "zero moe_fixed");
            auto* fixed_sums = static_cast<unsigned long long*>(d_moe_fixed.p);
            const bool wide  = !vector_call(pl, T, rows.prompt);

            const ExpertScratch scratch{d_moe_route, d_mat_act, d_moe_gu_out, d_moe_mid_bf16,
                                        d_moe_dn_out};
            const auto* ids    = static_cast<const std::int32_t*>(d_exp_ids.p);
            const auto* wt     = static_cast<const float*>(d_exp_wt.p);
            const auto* latent = static_cast<const __nv_bfloat16*>(d_routed_bf16.p);
            const auto* scales =
                exp_guard != nullptr ? exp_guard : static_cast<const float*>(d_ones.p);
            if (device.size() > 1) {
                const int pairs         = T * top_k;
                const ExpertInput input = expert_input(T);
                auto* pack              = static_cast<std::byte*>(expert_pack.p);
                const auto put          = [&](std::size_t at, const void* from, std::size_t bytes) {
                    check_cuda(
                        cudaMemcpyAsync(pack + at, from, bytes, cudaMemcpyDeviceToDevice, stream),
                        "expert input");
                };
                put(0, latent, std::size_t(T) * lat * 2);
                put(input.ids, ids, std::size_t(pairs) * 4);
                put(input.weights, wt, std::size_t(pairs) * 4);
                if (exp_guard != nullptr || offload) {
                    put(input.guard, scales, std::size_t(T) * 4);
                }
                const std::size_t part = std::size_t(T) * lat * 8;
                const std::size_t slot = expert_exchange->send(pack, input.bytes, stream);
                for (std::size_t r = 1; r < device.size(); ++r) {
                    RankBinding bind(device, r);
                    cudaStream_t rst = device.rank(r).stream;
                    auto* in         = static_cast<std::byte*>(
                        expert_exchange->receive(r, input.bytes, slot, rst));
                    auto* own         = reinterpret_cast<std::int32_t*>(in + input.ids);
                    const auto* scale = reinterpret_cast<const float*>(in + input.guard);
                    auto* fixed       = static_cast<unsigned long long*>(expert_exchange->part(r));
                    check_cuda(cudaMemsetAsync(fixed, 0, part, rst), "zero a rank's sums");
                    expert_part(pl, r, own, own, reinterpret_cast<const float*>(in + input.weights),
                                reinterpret_cast<const __nv_bfloat16*>(in),
                                exp_guard != nullptr ? scale : nullptr, scale, T, wide,
                                {rank_route[r], rank_act[r], rank_gu[r], rank_mid[r], rank_dn[r]},
                                fixed, rst);
                    expert_exchange->reply(r, part, slot, rst);
                }
                expert_part(pl, 0, ids, static_cast<std::int32_t*>(own_ids.p), wt, latent,
                            exp_guard, scales, T, wide, scratch, fixed_sums, stream);
                std::vector<const unsigned long long*> parts;
                for (void* received : expert_exchange->collect(stream)) {
                    parts.push_back(static_cast<const unsigned long long*>(received));
                }
                gguf::add_fixed_parts(fixed_sums, parts.data(), int(parts.size()),
                                      std::int64_t(T) * lat, stream);
            } else if (offload) {
                run_delivered(pl, 0, ids, wt, latent, exp_guard, scales, T, wide, scratch,
                              fixed_sums, stream);
            } else {
                run_experts_gpu(pl,
                                {.tables = static_cast<const void* const*>(pl.exp_tables.p),
                                 .count  = int(cfg.num_experts)},
                                ids, wt, latent, exp_guard, T, wide, scratch, fixed_sums, stream);
            }

            // Convert fixed sums -> FP32 -> BF16 -> routed_up
            kernels::moe_combine_replace(static_cast<float*>(d_moe_lat_f32.p), T, lat, nullptr,
                                         nullptr, top_k, fixed_sums, stream);
            kernels::f32_to_bf16(static_cast<const float*>(d_moe_lat_f32.p),
                                 static_cast<__nv_bfloat16*>(d_moe_lat_bf16.p),
                                 std::int64_t(T) * lat, stream);
            project_f32(pl.routed_up, static_cast<const __nv_bfloat16*>(d_moe_lat_bf16.p), T,
                        static_cast<float*>(d_moe_up_f32.p));

            // Shared expert (unclamped SwiGLU)
            if (!shared_first) { project_shared({gate, up}, cur_bf16, T); }
            kernels::swiglu(static_cast<const float*>(d_shared_gate.p),
                            static_cast<const float*>(d_shared_up.p), T,
                            int(cfg.shared_intermediate()),
                            static_cast<__nv_bfloat16*>(d_shared_mid.p), stream);
            project_f32(pl.shared_down, static_cast<const __nv_bfloat16*>(d_shared_mid.p), T,
                        static_cast<float*>(d_shared_f32.p));

            kernels::add_f32(static_cast<float*>(d_moe_up_f32.p),
                             static_cast<const float*>(d_shared_f32.p), std::int64_t(T) * H,
                             stream);
            check_cuda(cudaMemcpyAsync(d_sub_out.p, d_moe_up_f32.p, std::size_t(T) * H * 4,
                                       cudaMemcpyDeviceToDevice, stream),
                       "copy moe out");
        }

        // Sandwich post_ffw_norm + iHC post
        kernels::rms_rows(static_cast<const float*>(d_sub_out.p), H, H, T, pl.post_ffw_norm,
                          cfg.rms_norm_eps, nullptr, static_cast<float*>(d_sub_out.p), stream);
        kernels::ihc_post(h_ptr, static_cast<const float*>(d_sub_out.p),
                          static_cast<const float*>(d_post.p), T, S, H, stream);
    }

    // The table rows of `toks` as [engram block][token][column] in h_engram_ids, and which tokens
    // have them in h_engram_valid.
    void hash_engram(std::span<const std::uint32_t> seqs, std::span<const std::int32_t> toks,
                     bool advance) {
        const std::size_t T      = toks.size();
        const std::size_t n_e    = cfg.engram.layers.size();
        const std::size_t n_cols = cfg.engram.columns();
        std::vector<std::uint64_t> tmp_ids(n_e * n_cols);
        auto* valid_dst = static_cast<std::uint8_t*>(h_engram_valid->data());
        for (std::size_t t = 0; t < T; ++t) {
            const std::uint32_t s = seqs.size() == 1 ? seqs[0] : seqs[t];
            hasher->rows(histories[s], toks.subspan(t, 1), tmp_ids.data(), valid_dst + t, advance);
            if (advance) { ledgers[s].ids.push_back(hasher->compressed(toks[t])); }
            for (std::size_t e = 0; e < n_e; ++e) {
                std::memcpy(h_engram_ids.data() + (e * T + t) * n_cols, tmp_ids.data() + e * n_cols,
                            n_cols * sizeof(std::uint64_t));
            }
        }
    }

    // Reads `count` of the hashed rows from `first` on and copies them to the same place of `raw`.
    void read_engram(std::size_t first, std::size_t count, std::uint8_t* raw) {
        auto* host = static_cast<std::uint8_t*>(h_engram_raw->data()) + first * engram_row_bytes;
        engram_reader->read_rows(std::span<const std::uint64_t>(h_engram_ids.data() + first, count),
                                 std::span<std::uint8_t>(host, count * engram_row_bytes));
        check_cuda(cudaMemcpyAsync(raw + first * engram_row_bytes, host, count * engram_row_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "engram raw H2D");
    }

    // Prepare Engram rows in layer-major [n_e][T][n_cols] layout on device.
    void prepare_engram(std::span<const std::uint32_t> seqs, std::span<const std::int32_t> toks,
                        bool advance) {
        if (engram_reader == nullptr || hasher == nullptr) { return; }
        const std::size_t T = toks.size();
        hash_engram(seqs, toks, advance);
        read_engram(0, T * cfg.engram.layers.size() * cfg.engram.columns(),
                    static_cast<std::uint8_t*>(d_engram_raw.p));
        check_cuda(cudaMemcpyAsync(d_engram_valid.p, h_engram_valid->data(), T,
                                   cudaMemcpyHostToDevice, stream),
                   "engram valid H2D");
    }

    // Before a call that writes `sequence`'s positions below `end`: the pool's pages behind them.
    // Outside capture.
    void back(std::uint32_t sequence, std::uint32_t end) {
        if (pages && !pages->reserve(sequence, end, stream)) {
            throw DeviceMemoryExhausted("Hy4-Flash: the KV page pool has no pages left for " +
                                        std::to_string(end) + " positions of sequence " +
                                        std::to_string(sequence) + "; raise --kv-page-budget");
        }
    }

    // The pages of `sequence` past `tokens` (never past its own position) go back to the pool
    // once the stream has finished with them.
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
        if (!pages) { return; }
        check_cuda(cudaStreamSynchronize(stream), "trim_pages");
        pages->trim(sequence, std::max(tokens, positions.at(sequence)));
    }

    // A prompt span of several chunks, block by block (Executor::prompt_step): every chunk passes a
    // block before any passes the next, so the block's wide expert calls bring the experts the
    // cache lacks into one layer bank for every chunk of the span while the delivery fetches the
    // next block's. The span's residual streams and Engram rows stay between blocks, in memory
    // borrowed from an elastic expert cache (borrow_span) or else in span_rows. Each chunk's
    // arithmetic is execute_body()'s for that chunk alone, so a span computes the bits its chunks
    // would one after another; the logit rows are the last chunk's.
    void forward_span(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, const ScoreRows& score = {},
                      std::span<const ImageRows> images = {}) {
        const int n      = int(tokens.size());
        const int c      = int(score.chunk(options.prefill_chunk, Executor::kMaxLogitRows));
        const int last_t = n - (n - 1) / c * c;
        if (std::uint32_t(n) > span_tokens ||
            logit_rows > std::min(std::uint32_t(last_t), Executor::kMaxLogitRows)) {
            throw std::invalid_argument("Hy4-Flash forward: invalid prompt span");
        }
        device.activate_rank(0);
        settle_graph();
        const std::uint32_t pos0 = positions.at(sequence);
        if (pos0 + tokens.size() > options.max_context) {
            throw std::invalid_argument("Hy4-Flash forward exceeds max_context");
        }
        const SpanLayout layout = span_layout(std::size_t(n));
        GrowableRegion borrowed;
        const SpanGuard guard{delivery.get(), borrowed, stream};
        if (span_borrow) {
            borrowed = borrow_span(*delivery, layout.bytes, kKernelReserve);
            if (!borrowed) {
                // The cache cannot lend the span's rows now: its halves (whole chunks) as spans
                // whose rows it may lend, down to chunk by chunk, which compute the same bits.
                const std::size_t half = half_span(std::size_t(n), std::size_t(c));
                if (score.take != nullptr) {
                    if (half == 0) {
                        score_chunk_rows(sequence, tokens, score);
                        return;
                    }
                    forward_span(sequence, tokens.first(half), 0, score);
                    forward_span(sequence, tokens.subspan(half), 0, score.from(half));
                    return;
                }
                const auto first_images = slice_images(images, 0, half);
                const auto last_images  = slice_images(images, half, std::size_t(n));
                forward_into(sequence, tokens.first(half), 0, 0, first_images);
                forward_into(sequence, tokens.subspan(half), logit_rows, 0, last_images);
                return;
            }
        }
        const StepImages call_images(*this, images, std::size_t(n));
        back(sequence, pos0 + std::uint32_t(n));
        auto* base   = static_cast<std::byte*>(span_borrow ? borrowed.data() : span_rows.p);
        auto* h      = reinterpret_cast<float*>(base);
        auto* engram = reinterpret_cast<std::uint8_t*>(base + layout.engram);
        auto* valid  = reinterpret_cast<std::uint8_t*>(base + layout.valid);
        auto* d_tok  = reinterpret_cast<std::int32_t*>(base + layout.tokens);
        auto* d_pos  = reinterpret_cast<std::int32_t*>(base + layout.positions);
        staged->synchronize();
        auto* h_tok = static_cast<std::int32_t*>(h_meta->data());
        auto* h_pos = h_tok + n;
        std::memcpy(h_tok, tokens.data(), std::size_t(n) * 4);
        for (int i = 0; i < n; ++i) { h_pos[i] = int(pos0) + i; }
        const auto upload = [&](void* to, const void* from, std::size_t bytes) {
            check_cuda(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream),
                       "span rows H2D");
        };
        upload(d_tok, h_tok, std::size_t(n) * 4);
        upload(d_pos, h_pos, std::size_t(n) * 4);
        const kernels::RopeAxes axes = stage_axes(std::span<const std::uint32_t>(&sequence, 1),
                                                  h_pos, n, h_axes.get(), base + layout.axes);
        const bool tables        = engram_reader != nullptr && hasher != nullptr;
        const std::size_t n_cols = cfg.engram.columns();
        if (tables) {
            hash_engram(std::span<const std::uint32_t>(&sequence, 1), tokens, true);
            upload(valid, h_engram_valid->data(), std::size_t(n));
        }
        embed(d_tok, n, h);
        const std::int64_t row_floats = std::int64_t(cfg.hc_mult) * cfg.hidden_size;
        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            for (int row = 0; row < n; row += c) {
                const int t = std::min(c, n - row);
                // An Engram block's rows are read as its chunks come, while the device runs the
                // work queued before them.
                if (tables && layers[il].engram_idx >= 0) {
                    read_engram((std::size_t(layers[il].engram_idx) * n + row) * n_cols, t * n_cols,
                                engram);
                }
                run_block(il, {.tokens         = t,
                               .h              = h + row * row_floats,
                               .positions      = d_pos + row,
                               .axes           = {axes.values ? axes.values + row : nullptr, n},
                               .sequence       = int(sequence),
                               .first_position = int(pos0) + row,
                               .prompt         = true,
                               .drafted_after  = logit_rows > 0 && row + t == n ? 1 : 0,
                               .engram = engram + std::size_t(row) * n_cols * engram_row_bytes,
                               .engram_tokens = std::size_t(n),
                               .engram_valid  = valid + row});
            }
        }
        staged->record(stream);
        if (logit_rows > 0) { head(h, n, int(logit_rows), 0); }
        for (int row = 0; row < n; row += c) {
            const int t = std::min(c, n - row);
            if (!score.before(std::size_t(row + t))) { continue; }
            head(h + row * row_floats, t, t, 0);
            score.hand(std::size_t(row), row_logits(std::size_t(t)));
        }
        if (span_borrow) { return_span(*delivery, borrowed, stream); }
        positions[sequence]     = pos0 + std::uint32_t(n);
        rewind_floors[sequence] = positions[sequence];
        keep_state(sequence, 0, int(logit_rows) - 1);
    }

    // The first `rows` logit rows.
    [[nodiscard]] Tensor row_logits(std::size_t rows) const {
        return Tensor(d_logits_bf16.p, DType::BF16,
                      {std::int32_t(cfg.vocab_size), std::int32_t(rows)});
    }

    // Executor::score in chunks of one head call's rows.
    void score_chunk_rows(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          const ScoreRows& rows) {
        score_chunks(tokens, std::min(options.prefill_chunk, Executor::kMaxLogitRows), rows,
                     [&](std::span<const std::int32_t> part, std::uint32_t logit_rows) {
                         forward_into(sequence, part, logit_rows, 0);
                         return row_logits(part.size());
                     });
    }

    void forward_into(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, int logit_dst_row,
                      std::span<const ImageRows> images = {},
                      const Between* between = nullptr) {
        if (tokens.empty()) { return; }
        if (between != nullptr && tokens.size() > options.prefill_chunk) {
            throw std::invalid_argument(
                "Hy4-Flash forward: a prompt span cannot pause between the layers of a prompt "
                "step");
        }
        if (tokens.size() > options.prefill_chunk && tokens.size() <= span_tokens &&
            logit_dst_row == 0) {
            forward_span(sequence, tokens, logit_rows, {}, images);
            return;
        }
        if (tokens.size() > options.prefill_chunk || logit_rows > Executor::kMaxLogitRows ||
            logit_rows > tokens.size()) {
            throw std::invalid_argument("Hy4-Flash forward: invalid token or logit_rows count");
        }
        device.activate_rank(0);
        settle_graph();
        const std::uint32_t pos0 = positions.at(sequence);
        if (pos0 + tokens.size() > options.max_context) {
            throw std::invalid_argument("Hy4-Flash forward exceeds max_context");
        }
        const StepImages call_images(*this, images, tokens.size());
        back(sequence, pos0 + std::uint32_t(tokens.size()));
        const int T = int(tokens.size());
        const Between* pause =
            between != nullptr && options.interleave_prompts && images.empty() &&
                    T >= int(Executor::kLendTokens)
                ? between
                : nullptr;
        staged->synchronize();
        auto* h_tok = static_cast<std::int32_t*>(h_meta->data());
        auto* h_pos = h_tok + max_t;
        std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
        for (int i = 0; i < T; ++i) { h_pos[i] = int(pos0) + i; }
        check_cuda(cudaMemcpyAsync(d_tokens.p, h_tok, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "forward tokens");
        check_cuda(cudaMemcpyAsync(d_positions.p, h_pos, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "forward pos");
        std::uint32_t seq_arr[1] = {sequence};
        stage_axes(seq_arr, h_pos, T, h_axes.get(), d_axes.p);
        prepare_engram(seq_arr, tokens, true);
        staged->record(stream);
        if (pause != nullptr) {
            const bool engram = engram_reader != nullptr && hasher != nullptr;
            if (engram) {
                const std::size_t bytes =
                    std::size_t(T) * hasher->rows_per_token() * engram_row_bytes;
                check_cuda(cudaMemcpyAsync(pause_engram_raw.p, d_engram_raw.p, bytes,
                                           cudaMemcpyDeviceToDevice, stream),
                           "pause engram rows");
                check_cuda(cudaMemcpyAsync(pause_engram_valid.p, d_engram_valid.p, std::size_t(T),
                                           cudaMemcpyDeviceToDevice, stream),
                           "pause engram valid");
            }
            execute_body(T, int(sequence), false, int(logit_rows), nullptr, true, logit_dst_row,
                         int(pos0), pause, static_cast<float*>(pause_h.p),
                         engram ? static_cast<const std::uint8_t*>(pause_engram_raw.p) : nullptr,
                         engram ? static_cast<const std::uint8_t*>(pause_engram_valid.p) : nullptr,
                         tokens, pos0);
        } else {
            execute_body(T, int(sequence), false, int(logit_rows), nullptr, true, logit_dst_row,
                         int(pos0));
        }
        positions[sequence]     = pos0 + std::uint32_t(T);
        rewind_floors[sequence] = positions[sequence];
        keep_state(sequence, 0, int(logit_rows) - 1);
    }

    // ---- The draft model --------------------------------------------------------------------------

    template <class Alloc>
    void bind_drafter(Alloc&& alloc) {
        if (!model.dfly2()) {
            throw std::invalid_argument("Hy4-Flash: the model was loaded without its draft model");
        }
        const std::uint64_t before = workspace_bytes_total;
        drafter                    = std::make_unique<Drafter>();
        Drafter& d                 = *drafter;
        const Dfly2Weights& w = *model.dfly2();
        d.cfg                 = *model.dfly2_config();
        const std::int64_t h  = cfg.hidden_size;
        d.embedding_norm      = fp32_ptr(model, w.embedding_norm, h);
        d.hidden_norm         = fp32_ptr(model, w.hidden_norm, h);
        d.gates               = fp32_ptr(model, w.gates, kDfly2FusedRows * h);
        d.final_norm          = fp32_ptr(model, w.final_norm, h);
        d.pair_hidden_norm    = fp32_ptr(model, w.pair_hidden_norm, h);
        d.pair_embedding_norm = fp32_ptr(model, w.pair_embedding_norm, h);
        d.slot_scale          = fp32_ptr(model, w.slot_scale, d.cfg.drafts);
        d.confidence_weight   = fp32_ptr(model, w.confidence, h + d.cfg.correction_rank);
        d.confidence_bias     = fp32_ptr(model, w.confidence_bias, 1);
        d.projection          = bind_linear(model, w.projection);
        d.correction_gate     = bind_linear(model, w.correction_gate);
        d.correction_up       = bind_linear(model, w.correction_up);
        d.correction_down     = bind_linear(model, w.correction_down);
        d.correction_output   = bind_linear(model, w.correction_output);
        d.place_of.assign(cfg.num_hidden_layers, -1);
        int places = 0;
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            const Dfly2LayerWeights& lw = w.layers[i];
            const std::uint32_t target  = d.cfg.target_layers[i];
            if (d.place_of[target] < 0) { d.place_of[target] = places++; }
            DraftLayer dl;
            dl.input_norm          = fp32_ptr(model, lw.input_norm, h);
            dl.post_attention_norm = fp32_ptr(model, lw.post_attention_norm, h);
            dl.ffn_norm            = fp32_ptr(model, lw.ffn_norm, h);
            dl.q_a_norm            = fp32_ptr(model, lw.q_a_norm, cfg.q_lora_rank);
            dl.kv_a_norm           = fp32_ptr(model, lw.kv_a_norm, cfg.kv_lora_rank);
            dl.sinks               = fp32_ptr(model, lw.sinks, cfg.num_attention_heads);
            dl.q_a                 = bind_linear(model, lw.q_a);
            dl.q_b                 = bind_linear(model, lw.q_b);
            dl.kv_a_mqa            = bind_linear(model, lw.kv_a_mqa);
            dl.gate                = bind_linear(model, lw.gate);
            dl.output              = bind_linear(model, lw.output);
            dl.kv_b                = bind_latent_rows(model, lw.kv_b, lw.kv_basis);
            dl.mlp_gate            = bind_linear(model, lw.mlp_gate);
            dl.mlp_up              = bind_linear(model, lw.mlp_up);
            dl.mlp_down            = bind_linear(model, lw.mlp_down);
            dl.target              = layers[target].sparse_idx;
            dl.place               = d.place_of[target];
            d.layers.push_back(std::move(dl));
        }
        d.domain = int(std::min(model.resources().public_token_count, cfg.vocab_size));
        d.sequences =
            int(std::min(options.sequences, std::uint32_t(Executor::kMaxDraftSequences)));
        d.choice = 1 + int(cfg.index_topk);
        d.select = std::int64_t(places) * d.choice;
        d.call_rows = std::max(int(options.sequences), d.sequences * int(1 + verify_drafts()));
        const std::size_t rows = std::size_t(d.sequences) * d.cfg.drafts;
        d.call_selections      = alloc(std::size_t(d.call_rows) * d.select * 4);
        d.selections           = alloc(std::size_t(options.sequences) * d.select * 4);
        d.hidden               = alloc(std::size_t(options.sequences) * h * 2);
        d.at.assign(options.sequences, Drafter::kNowhere);
        const std::size_t staged_values = 5 * rows + 2 * std::size_t(d.sequences);
        d.d_inputs     = alloc(staged_values * 4);
        d.d_ids        = alloc(std::size_t(d.sequences) * (1 + d.cfg.drafts) * 4);
        d.d_confidence = alloc(rows * 4);
        d.h_inputs     = std::make_unique<PinnedHostBuffer>(staged_values * 4);
        d.h_outputs    = std::make_unique<PinnedHostBuffer>(rows * 2 * 4);
        d.copied       = std::make_unique<CudaCompletionEvent>(device);
        if (options.sampled_drafts) {
            const std::size_t bytes = d.sequences * (sizeof(ops::SamplingConfig) + 4);
            d.d_samplers            = alloc(bytes);
            d.h_samplers            = std::make_unique<PinnedHostBuffer>(d.d_samplers.bytes);
            d.sampling              = std::make_unique<WorkspaceArena>(
                ops::sampling_workspace_capacity_bytes(d.domain, 1, d.sequences));
            workspace_bytes_total += d.sampling->capacity();
        }
        drafter_bytes = std::exchange(workspace_bytes_total, before) - before;
    }

    // The choices of the last `count` of a call's T rows, by one of the layers the drafter reads.
    void keep_choices(int place, int T, int count) {
        Drafter& d = *drafter;
        if (count > d.call_rows) {
            throw std::invalid_argument("Hy4-Flash: more rows than the draft model keeps");
        }
        const std::size_t row = std::size_t(cfg.index_topk) * 4;
        auto* to = static_cast<std::int32_t*>(d.call_selections.p) + std::int64_t(place) * d.choice;
        const auto copy = [&](std::int32_t* at, const Region& from, std::size_t width) {
            check_cuda(cudaMemcpy2DAsync(at, std::size_t(d.select) * 4,
                                         static_cast<const std::byte*>(from.p) + (T - count) * width,
                                         width, width, std::size_t(count), cudaMemcpyDeviceToDevice,
                                         stream),
                       "keep the indexer's choices");
        };
        copy(to, d_vis_count, 4);
        copy(to + 1, d_vis_pos, row);
    }

    // Keeps for draft() what the last call computed for the token before the sequence's position:
    // its selection, row `selected` of the call's, and the head's input, row `head_row` of
    // d_head_in; none where that is negative.
    void keep_state(std::uint32_t sequence, int selected, int head_row) {
        if (!drafter) { return; }
        if (head_row < 0) {
            forget_state(sequence);
            return;
        }
        Drafter& d = *drafter;
        const auto copy = [&](const DeviceBuffer& to, const DeviceBuffer& from, int row,
                              std::size_t bytes) {
            check_cuda(cudaMemcpyAsync(static_cast<std::byte*>(to.p) + sequence * bytes,
                                       static_cast<const std::byte*>(from.p) + row * bytes, bytes,
                                       cudaMemcpyDeviceToDevice, stream),
                       "keep a sequence's state");
        };
        copy(d.selections, d.call_selections, selected, std::size_t(d.select) * 4);
        copy(d.hidden, d_head_in, head_row, std::size_t(cfg.hidden_size) * 2);
        d.at[sequence] = positions[sequence];
    }

    void forget_state(std::uint32_t sequence) {
        if (drafter) { drafter->at[sequence] = Drafter::kNowhere; }
    }

    // The sequence's host state back at `at`, whose rings and tails are in place.
    void return_to(std::uint32_t sequence, const SequenceSnapshot& at) {
        forget_state(sequence);
        positions.at(sequence)     = at.position;
        rewind_floors.at(sequence) = at.position;
        image_floors.lower(sequence, at.position);
        histories.at(sequence) = at.history;
        ledgers.at(sequence).start(at.position, at.history);
    }

    void copy_branch_tails(std::uint32_t sequence, bool save) {
        const std::size_t bytes = std::size_t(tail_ring) * cfg.index_dim * sizeof(float);
        auto* kept              = static_cast<std::byte*>(branch_tails.p);
        device.activate_rank(0);
        for (std::size_t i = 0; i < tail_iv.size(); ++i) {
            for (const DeviceBuffer* tails : {&tail_iv[i], &tail_ig[i]}) {
                auto* live = static_cast<std::byte*>(tails->p) + sequence * bytes;
                check_cuda(cudaMemcpyAsync(save ? kept : live, save ? live : kept, bytes,
                                           cudaMemcpyDeviceToDevice, stream),
                           "branch tails");
                kept += bytes;
            }
        }
    }

    // The buffers of a draft pass over n sequences, one after another from `base` on.
    struct DraftRows {
        float *h, *q_a, *q_b, *q_pe, *q_abs, *kv_pe, *gate, *values, *sub, *mlp_gate, *mlp_up, *last;
        __nv_bfloat16 *normed, *q_a_bf16, *q_nope, *latent, *gated, *mlp_mid, *base;
        __half *q_packed, *own;
        float *embedding, *hidden, *fused, *pair_gate, *pair_up, *low, *logits; // of n rows
        __nv_bfloat16 *pair, *pair_mid, *low_bf16;
        std::size_t bytes;
    };

    [[nodiscard]] DraftRows draft_rows(void* base, int n) const {
        const Drafter& d     = *drafter;
        const std::size_t R = std::size_t(n) * d.cfg.drafts, H = cfg.hidden_size;
        const std::size_t heads = cfg.num_attention_heads, lora = cfg.kv_lora_rank;
        const std::size_t W = d.cfg.intermediate_size, M = d.cfg.correction_intermediate;
        std::size_t at = 0;
        const auto take = [&]<class T>(T*& to, std::size_t count) {
            to = reinterpret_cast<T*>(static_cast<std::byte*>(base) + at);
            at += round_up(count * sizeof(T), kAlign);
        };
        DraftRows b{};
        take(b.h, R * H);
        take(b.normed, R * H);
        take(b.q_a, R * cfg.q_lora_rank);
        take(b.q_a_bf16, R * cfg.q_lora_rank);
        take(b.q_b, R * heads * cfg.qk_head_dim());
        take(b.q_nope, R * heads * cfg.qk_nope_head_dim);
        take(b.q_pe, R * heads * cfg.qk_rope_head_dim);
        take(b.q_abs, R * heads * lora);
        take(b.q_packed, R * heads * lat_dim);
        take(b.kv_pe, R * lat_dim);
        take(b.own, R * lat_dim);
        take(b.latent, R * heads * lora);
        take(b.gate, R * heads * cfg.v_head_dim);
        take(b.values, R * heads * cfg.v_head_dim);
        take(b.gated, R * heads * cfg.v_head_dim);
        take(b.sub, R * H);
        take(b.mlp_gate, R * W);
        take(b.mlp_up, R * W);
        take(b.mlp_mid, R * W);
        take(b.last, R * H);
        take(b.base, R * cfg.vocab_size);
        take(b.embedding, n * H);
        take(b.hidden, n * H);
        take(b.fused, n * H);
        take(b.pair, n * 2 * H);
        take(b.pair_gate, n * M);
        take(b.pair_up, n * M);
        take(b.pair_mid, n * M);
        take(b.low, n * std::size_t(d.cfg.correction_rank));
        take(b.low_bf16, n * std::size_t(d.cfg.correction_rank));
        take(b.logits, n * std::size_t(cfg.vocab_size));
        b.bytes = at;
        return b;
    }

    void token_rows(const std::int32_t* ids, int n, float* out) {
        if (token_embedding.is_stq) {
            ops::detail::orbit_table_rows(token_embedding.w, ids, n, out, cfg.hidden_size, stream);
        } else {
            ops::detail::table_rows(token_embedding.w, ids, n, out, cfg.hidden_size, stream);
        }
    }

    // One layer of the draft model over the block's R rows at h, at positions `at`. Row j of a
    // sequence's block reads what its target layer cached and chose for the token at `last`, and
    // the rows 0 to j of the block.
    void draft_layer(const DraftLayer& dl, const DraftRows& b, int R, const std::int32_t* at,
                     const std::int32_t* last, const std::int32_t* sequences) {
        const Drafter& d   = *drafter;
        const int H        = int(cfg.hidden_size), heads = int(cfg.num_attention_heads);
        const int lora     = int(cfg.kv_lora_rank), rope = int(cfg.qk_rope_head_dim);
        const int keys     = int(cfg.qk_nope_head_dim), values = int(cfg.v_head_dim);
        const float eps    = d.cfg.rms_norm_eps;
        const float* freq  = static_cast<const float*>(freq_sparse.p);
        const bool stq     = dl.kv_b.is_stq;
        const auto stride  = std::int64_t(keys + values) * lora; // of a head's BF16 rows
        const auto weights = [&](bool value_rows) {
            return stq ? fused_head_weights(dl.kv_b, value_rows)
                       : dl.kv_b.bf16 + (value_rows ? std::int64_t(keys) * lora : 0);
        };

        kernels::rms_rows(b.h, H, H, R, dl.input_norm, eps, b.normed, nullptr, stream);
        project_shared({{&dl.q_a, b.q_a}, {&dl.gate, b.gate}}, b.normed, R);
        kernels::rms_rows(b.q_a, cfg.q_lora_rank, int(cfg.q_lora_rank), R, dl.q_a_norm, eps,
                          b.q_a_bf16, nullptr, stream);
        project_f32(dl.q_b, b.q_a_bf16, R, b.q_b);
        const kernels::RopeAxes axes{static_cast<const std::int32_t*>(d_draft_axes.p), R};
        kernels::split_rotate_q(b.q_b, R, heads, keys, rope, at, freq, b.q_nope, b.q_pe, stream,
                                axes);
        kernels::batched_head_gemm_bf16_f32(R, heads, lora, keys, b.q_nope, keys, heads * keys,
                                            weights(false), b.q_abs, lora, heads * lora, stream,
                                            true, stq ? 0 : stride);
        kernels::pack_absorbed_q(b.q_abs, b.q_pe, R, heads, lora, rope, b.q_packed, stream);

        project_f32(dl.kv_a_mqa, b.normed, R, b.kv_pe);
        kernels::MlaKvPostArgs own;
        own.kv_pe     = b.kv_pe;
        own.tokens    = R;
        own.kv_lora   = lora;
        own.qk_rope   = rope;
        own.kv_norm   = dl.kv_a_norm;
        own.rms_eps   = eps;
        own.positions = at;
        own.slots     = static_cast<const std::int32_t*>(d.d_inputs.p) + 4 * R;
        own.freq      = freq;
        own.cache     = b.own;
        own.basis     = dl.kv_b.w.rpbh;
        own.axes      = axes;
        kernels::mla_kv_post(own, stream);

        kernels::MlaAttentionArgs a;
        a.q                = b.q_packed;
        a.tokens           = R;
        a.heads            = heads;
        a.kv_lora          = lora;
        a.qk_rope          = rope;
        a.positions        = last;
        a.sequences        = sequences;
        a.cache            = static_cast<const __half*>(sparse_caches[dl.target].p);
        a.cache_seq_stride = std::int64_t(options.max_context) * lat_dim;
        a.vis_count =
            static_cast<const std::int32_t*>(d.selections.p) + std::int64_t(dl.place) * d.choice;
        a.vis_pos          = a.vis_count + 1;
        a.top_k            = int(cfg.index_topk);
        a.block            = b.own;
        a.block_rows       = int(d.cfg.drafts);
        a.selection_stride = d.select;
        a.sinks            = dl.sinks;
        a.scale            = 1.0F / std::sqrt(float(cfg.qk_head_dim()));
        a.splits           = R <= kSplitTokens ? attention_splits(false) : 1;
        a.partial          = static_cast<float*>(d_attn_partial.p);
        a.out              = b.latent;
        kernels::mla_attention(a, stream);
        kernels::batched_head_gemm_bf16_f32(R, heads, values, lora, b.latent, lora, heads * lora,
                                            weights(true), b.values, values, heads * values, stream,
                                            false, stq ? 0 : stride);
        kernels::mla_gate_mul(b.values, b.gate, R, heads * values, b.gated, stream);
        project_f32(dl.output, b.gated, R, b.sub);
        kernels::rms_rows(b.sub, H, H, R, dl.post_attention_norm, eps, nullptr, b.sub, stream);
        kernels::add_f32(b.h, b.sub, std::int64_t(R) * H, stream);

        kernels::rms_rows(b.h, H, H, R, dl.ffn_norm, eps, b.normed, nullptr, stream);
        project_shared({{&dl.mlp_gate, b.mlp_gate}, {&dl.mlp_up, b.mlp_up}}, b.normed, R);
        kernels::swiglu(b.mlp_gate, b.mlp_up, R, int(d.cfg.intermediate_size), b.mlp_mid, stream);
        project_f32(dl.mlp_down, b.mlp_mid, R, b.sub);
        kernels::add_f32(b.h, b.sub, std::int64_t(R) * H, stream);
    }

    // The draft model over the staged inputs of n sequences (draft()): d_ids and d_confidence. The
    // block's rows are the newest token and mask tokens, the first of which take the target's state
    // of the token before; the head's logits of each row are then corrected by the draft before it,
    // one place after another.
    void draft_pass(int n, bool sampled) {
        Drafter& d        = *drafter;
        const int drafts  = int(d.cfg.drafts), R = n * drafts, H = int(cfg.hidden_size);
        const int rank    = int(d.cfg.correction_rank), vocab = int(cfg.vocab_size);
        const float eps   = d.cfg.rms_norm_eps;
        const DraftRows b = draft_rows(d_regions.p, n);
        const auto* ids   = static_cast<const std::int32_t*>(d.d_inputs.p);
        const auto *at = ids + R, *last = at + R, *sequences = last + R;
        auto* chain = static_cast<std::int32_t*>(d.d_ids.p); // the newest tokens, then the drafts

        gguf::bf16_rows(static_cast<const __nv_bfloat16*>(d.hidden.p), H, ids + 5 * R,
                                     n, b.hidden, H, stream);
        token_rows(ids, R, b.h);
        token_rows(chain, n, b.embedding);
        kernels::norm_pairs(b.embedding, H, d.embedding_norm, b.hidden, d.hidden_norm, n, H, eps,
                            b.pair, stream);
        project_f32(d.projection, b.pair, n, b.fused);
        kernels::add_gated_rows(b.h, b.fused, d.gates, int(kDfly2FusedRows), drafts, n, H, stream);
        for (const DraftLayer& dl : d.layers) { draft_layer(dl, b, R, at, last, sequences); }
        kernels::rms_rows(b.h, H, H, R, d.final_norm, eps, b.normed, b.last, stream);
        project_bf16(output_head, b.normed, R, b.base);

        for (int s = 0; s < drafts; ++s) {
            const float* rows = b.last + std::int64_t(s) * H;
            if (s > 0) { token_rows(chain + std::int64_t(s) * n, n, b.embedding); }
            kernels::norm_pairs(rows, std::int64_t(drafts) * H, d.pair_hidden_norm, b.embedding,
                                d.pair_embedding_norm, n, H, eps, b.pair, stream);
            project_shared({{&d.correction_gate, b.pair_gate}, {&d.correction_up, b.pair_up}},
                           b.pair, n);
            kernels::swiglu(b.pair_gate, b.pair_up, n, int(d.cfg.correction_intermediate),
                            b.pair_mid, stream);
            project_f32(d.correction_down, b.pair_mid, n, b.low);
            kernels::draft_confidence(
                {.hidden        = rows,
                 .hidden_stride = std::int64_t(drafts) * H,
                 .raw           = b.low,
                 .scale         = d.slot_scale + s,
                 .weight        = d.confidence_weight,
                 .bias          = d.confidence_bias,
                 .rows          = n,
                 .width         = H,
                 .rank          = rank,
                 .low           = b.low_bf16,
                 .confidence    = static_cast<float*>(d.d_confidence.p) + std::int64_t(s) * n},
                stream);
            project_f32(d.correction_output, b.low_bf16, n, b.logits);
            kernels::add_base_logits(b.logits, b.base + std::int64_t(s) * vocab,
                                     std::int64_t(drafts) * vocab, n, vocab, stream);
            Tensor next(chain + std::int64_t(s + 1) * n, DType::I32, {n});
            const Tensor logits(b.logits, DType::FP32, {vocab, n});
            if (!sampled) {
                ops::argmax(logits, next, d.domain, stream);
                continue;
            }
            const auto* samplers = static_cast<const ops::SamplingConfig*>(d.d_samplers.p);
            auto* first_keys     = reinterpret_cast<std::int32_t*>(
                static_cast<std::byte*>(d.d_samplers.p) +
                std::size_t(d.sequences) * sizeof(ops::SamplingConfig));
            auto scope = d.sampling->scope();
            ops::sample(logits, next, d.domain, samplers, Tensor(first_keys, DType::I32, {n}),
                        ops::kSamplePurposeDecode, *d.sampling, stream, s);
        }
    }

    void run_draft_pass(int n, bool sampled) {
        if (!options.cuda_graphs) {
            draft_pass(n, sampled);
            return;
        }
        GraphEntry& entry = drafter->graphs[sampled ? -n : n];
        if (entry.eager) {
            settle_graph();
            draft_pass(n, sampled);
            return;
        }
        if (!entry.exec.ready()) {
            settle_graph();
            const auto capture = [&] {
                entry.def.capture(stream, [&] { draft_pass(n, sampled); });
            };
            if (!entry.exec.install(entry.def, options.allow_eager_on_oom, capture)) {
                entry.def.reset();
                entry.eager = true;
                draft_pass(n, sampled);
                return;
            }
        }
        entry.exec.launch(stream);
    }

    // The pass of one sequence once, on zeros, so that its kernels are loaded and its graph is
    // built before the first request. It reads the first cached position of the target's layers.
    void warm_up_drafter() {
        if (!drafter) { return; }
        Drafter& d = *drafter;
        device.activate_rank(0);
        for (const DeviceBuffer* b : {&d.selections, &d.hidden, &d.d_inputs, &d.d_ids}) {
            check_cuda(cudaMemsetAsync(b->p, 0, b->bytes, stream), "draft warm-up");
        }
        back(0, 1);
        for (const DraftLayer& dl : d.layers) {
            check_cuda(cudaMemsetAsync(sparse_caches[dl.target].p, 0,
                                       std::size_t(lat_dim) * sizeof(__half), stream),
                       "draft warm-up");
        }
        run_draft_pass(1, false);
        if (options.sampled_drafts) {
            ops::SamplingConfig config;
            config.temperature = 1.0F;
            auto* host         = static_cast<std::byte*>(d.h_samplers->data());
            std::memset(host, 0, d.d_samplers.bytes);
            std::memcpy(host, &config, sizeof(config));
            check_cuda(cudaMemcpyAsync(d.d_samplers.p, host, d.d_samplers.bytes,
                                       cudaMemcpyHostToDevice, stream),
                       "draft warm-up");
            run_draft_pass(1, true);
        }
        d.copied->record(stream);
        d.copied->synchronize();
        trim_pages(0, 0);
    }

    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
               std::uint32_t count, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers) {
        if (!drafter) { throw std::logic_error("Hy4-Flash draft: no draft model"); }
        Drafter& d           = *drafter;
        const std::size_t n = sequences.size(), k = d.cfg.drafts, rows = n * k;
        if (n == 0 || n > std::size_t(d.sequences) || tokens.size() != n || count == 0 ||
            count > k || drafts.size() != n * count || confidence.size() != n * count ||
            (!samplers.empty() && samplers.size() != n)) {
            throw std::invalid_argument("Hy4-Flash draft: invalid call");
        }
        device.activate_rank(0);
        auto* in = static_cast<std::int32_t*>(d.h_inputs->data());
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t s = sequences[i], p = positions.at(s);
            if (d.at[s] != p || p == 0) {
                throw std::logic_error("Hy4-Flash draft: the sequence's last call kept no state");
            }
            for (std::size_t j = 0; j < k; ++j) {
                const std::size_t row = i * k + j;
                in[row]               = j == 0 ? tokens[i] : d.cfg.mask_token;
                in[rows + row]        = std::int32_t(p + j);
                in[2 * rows + row]    = std::int32_t(p) - 1;
                in[3 * rows + row]    = std::int32_t(s);
                in[4 * rows + row]    = std::int32_t(row);
            }
            in[5 * rows + i]     = std::int32_t(s);
            in[5 * rows + n + i] = tokens[i];
        }
        const auto upload = [&](const DeviceBuffer& to, const std::int32_t* from, std::size_t count) {
            check_cuda(cudaMemcpyAsync(to.p, from, count * 4, cudaMemcpyHostToDevice, stream),
                       "draft inputs");
        };
        upload(d.d_inputs, in, 5 * rows + n);
        upload(d.d_ids, in + 5 * rows + n, n);
        if (tower) {
            std::vector<std::uint32_t> of_row(rows);
            for (std::size_t row = 0; row < rows; ++row) { of_row[row] = sequences[row / k]; }
            stage_axes(of_row, in + rows, int(rows), h_draft_axes.get(), d_draft_axes.p);
        }
        const bool sampled =
            options.sampled_drafts &&
            std::ranges::any_of(samplers, [](const auto& c) { return c.temperature > 0.0F; });
        if (sampled) {
            auto* host = static_cast<std::byte*>(d.h_samplers->data());
            auto* keys = host + std::size_t(d.sequences) * sizeof(ops::SamplingConfig);
            for (std::size_t i = 0; i < n; ++i) {
                const auto first = std::int32_t(positions[sequences[i]] + 1);
                std::memcpy(host + i * sizeof(ops::SamplingConfig), &samplers[i],
                            sizeof(ops::SamplingConfig));
                std::memcpy(keys + i * 4, &first, 4);
            }
            check_cuda(cudaMemcpyAsync(d.d_samplers.p, host, d.d_samplers.bytes,
                                       cudaMemcpyHostToDevice, stream),
                       "draft samplers");
        }
        run_draft_pass(int(n), sampled);
        auto* ids   = static_cast<std::int32_t*>(d.h_outputs->data());
        auto* right = reinterpret_cast<float*>(ids + rows);
        check_cuda(cudaMemcpyAsync(ids, static_cast<const std::int32_t*>(d.d_ids.p) + n, rows * 4,
                                   cudaMemcpyDeviceToHost, stream),
                   "drafts");
        check_cuda(cudaMemcpyAsync(right, d.d_confidence.p, rows * 4, cudaMemcpyDeviceToHost, stream),
                   "draft confidence");
        d.copied->record(stream);
        d.copied->synchronize();
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t s = 0; s < count; ++s) {
                drafts[i * count + s]     = ids[s * n + i];
                confidence[i * count + s] = right[s * n + i];
            }
        }
    }

    // The blocks an image at `position` starts with: none where a block would end inside a pool.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks && kImageBlockTokens % cfg.index_kpool == 0
                   ? whole_image_blocks(position)
                   : 0;
    }

    // The sparse layers' latent and pool rows of `tokens` positions.
    [[nodiscard]] std::uint64_t sparse_row_bytes(std::uint32_t tokens) const {
        return std::uint64_t(sparse_caches.size()) *
               (std::uint64_t(tokens) * lat_dim * sizeof(__half) +
                std::uint64_t(tokens / cfg.index_kpool) * cfg.index_dim * sizeof(__half));
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on:
    // its blocks, the windowed layers' rings, then each sparse layer's rows past the blocks below
    // `position` and its tails (rings and tails from its checkpoint with `checkpoint`).
    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                    bool checkpoint, std::size_t first_page = 0) {
        std::size_t at  = 0;
        const auto copy = [&](const auto& buffer, std::size_t offset, std::size_t bytes) {
            auto* state = static_cast<std::byte*>(buffer.p) + offset;
            while (bytes > 0) {
                const std::size_t piece = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host         = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes < first_page) {
                    // held already
                } else {
                    copy_image_run(state, host, piece, save, stream);
                }
                state += piece;
                at += piece;
                bytes -= piece;
            }
        };
        const std::size_t row_b  = lat_dim * sizeof(__half);
        const std::size_t pool_b = cfg.index_dim * sizeof(__half);
        // Sparse layer i's latent and pool rows of positions [begin, end).
        const auto rows = [&](std::size_t i, std::size_t begin, std::size_t end) {
            copy(sparse_caches[i], (sequence * std::size_t(options.max_context) + begin) * row_b,
                 (end - begin) * row_b);
            const std::size_t first = begin / cfg.index_kpool;
            copy(pool_caches[i], (sequence * std::size_t(max_pools) + first) * pool_b,
                 (end / cfg.index_kpool - first) * pool_b);
        };
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (std::size_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
                rows(i, begin, begin + kImageBlockTokens);
            }
        }
        const std::size_t swa_b  = std::size_t(swa_ring) * row_b;
        const std::size_t tail_b = std::size_t(tail_ring) * cfg.index_dim * 4;
        for (const auto& ring : checkpoint ? swa_checkpoints : swa_caches) {
            copy(ring, sequence * swa_b, swa_b);
        }
        for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
            rows(i, whole, position);
            copy((checkpoint ? cp_tail_iv : tail_iv)[i], sequence * tail_b, tail_b);
            copy((checkpoint ? cp_tail_ig : tail_ig)[i], sequence * tail_b, tail_b);
        }
    }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, std::move(options))) {}

Executor::~Executor() = default;

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    ExecutorMemory m = rank_memory(0);
    for (std::size_t r = 1; r < impl_->device.size(); ++r) {
        const ExecutorMemory own = rank_memory(r);
        m.workspace_bytes += own.workspace_bytes;
        m.experts.cache_bytes += own.experts.cache_bytes;
        m.experts.bank_bytes += own.experts.bank_bytes;
        m.experts.metadata_bytes += own.experts.metadata_bytes;
        m.experts.pinned_bytes += own.experts.pinned_bytes;
        m.experts.cache_slots += own.experts.cache_slots;
        m.experts.banks += own.experts.banks;
        m.experts.lent_slots += own.experts.lent_slots;
        m.experts.experts += own.experts.experts;
    }
    return m;
}

ExecutorMemory Executor::rank_memory(std::size_t rank) const noexcept {
    ExecutorMemory m;
    if (rank == 0) {
        m.kv_bytes              = impl_->kv_bytes_total;
        m.kv_backed_bytes       = impl_->kv_bytes_total;
        m.workspace_bytes       = impl_->workspace_bytes_total;
        m.drafter_bytes         = impl_->drafter_bytes;
        m.vision_bytes          = impl_->vision_bytes();
        m.engram_resident_bytes = impl_->engram_reader ? impl_->engram_reader->resident_bytes() : 0;
        if (impl_->pages) {
            m.kv_pages          = impl_->pages->pages();
            m.kv_page_bytes     = impl_->pages->page_bytes();
            m.kv_page_positions = impl_->pages->positions(0);
        }
    } else {
        if (impl_->expert_exchange) {
            m.workspace_bytes = impl_->expert_exchange->device_bytes(rank);
        }
        for (const auto* scratch : {&impl_->rank_act, &impl_->rank_route, &impl_->rank_gu,
                                    &impl_->rank_mid, &impl_->rank_dn}) {
            if (rank < scratch->size()) { m.workspace_bytes += (*scratch)[rank].bytes; }
        }
        if (rank < impl_->expert_peers.size()) {
            m.workspace_bytes += impl_->expert_peers[rank].cpu_input.bytes;
        }
    }
    impl_->for_deliveries([&](std::size_t r, const ExpertDelivery& from, auto, auto) {
        if (r == rank) { m.experts = from.memory(); }
    });
    return m;
}

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    impl_->positions.at(sequence)     = 0;
    impl_->rewind_floors.at(sequence) = 0;
    impl_->image_floors.lower(sequence, 0);
    impl_->histories.at(sequence)     = {};
    impl_->ledgers.at(sequence).start(0, {});
    impl_->forget_state(sequence);
    if (impl_->tower) { impl_->image_positions.at(sequence) = {}; }
    if (!keep_pages) { impl_->trim_pages(sequence, 0); }
}

bool Executor::paged_kv() const noexcept { return impl_->pages != nullptr; }

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return impl_->pages ? impl_->pages->pages() : 0;
}

std::uint32_t Executor::pages_for(std::uint32_t sequence, std::uint32_t tokens) const {
    return impl_->pages->pages_for(sequence, tokens);
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return impl_->pages ? impl_->pages->held(sequence) : 0;
}

bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->pages->reserve(sequence, tokens, impl_->stream);
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    impl_->trim_pages(sequence, tokens);
}


std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::warm_up() {
    warm_up_calls();
    const auto& profile = impl_->options.expert_profile;
    impl_->for_deliveries(
        [&](std::size_t rank, ExpertDelivery& from, std::uint32_t first, std::uint32_t last) {
            RankBinding bind(impl_->device, rank);
            ExpertRouteCounts own;
            if (profile) {
                for (const auto& block : *profile) {
                    own.emplace_back(block.begin() + first, block.begin() + last);
                }
            }
            // Drained, so that the cache starts from the routing profile and the warm-up's
            // deliveries stay out of the request counters.
            from.drain();
            from.prime(profile ? &own : nullptr);
        });
    impl_->warm_up_drafter();
    // The graphs lie in the memory that the caches keep free: a cache that lent memory takes it
    // back down to what is free now.
    impl_->for_deliveries([&](std::size_t rank, ExpertDelivery& from, auto, auto) {
        RankBinding bind(impl_->device, rank);
        std::size_t free_bytes = 0, total_bytes = 0;
        check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory after the warm-up");
        from.set_keep_free_bytes(std::min<std::uint64_t>(Impl::kKeepFree, free_bytes));
    });
    impl_->startup_stats = {};
    impl_->startup_stats = expert_stats();
}

// A short prompt, then the calls of up to kMaxDecodeGraphT rows that requests can make, decode
// batches of up to every sequence and verifications of up to every draft, each without its graph
// and then from it: their kernels and graphs load before the first request.
void Executor::warm_up_calls() {
    constexpr std::int32_t token = 1;
    const auto& options          = impl_->options;
    const auto graph_rows        = std::uint32_t(kMaxDecodeGraphT);
    const auto prompt_tokens =
        std::min({16U, options.prefill_chunk, (options.max_context + 1) / 2});
    std::vector<std::uint32_t> sequences;
    const auto back_to_prompt = [&] {
        for (const std::uint32_t s : sequences) {
            impl_->positions[s] = s == 0 ? prompt_tokens : 1;
        }
    };
    for (std::uint32_t s = 0; s < std::min(options.sequences, graph_rows); ++s) {
        // With the KV page pool, only as many sequences as it holds at once.
        if (paged_kv() && !reserve_pages(s, prompt_tokens + graph_rows)) { break; }
        const std::vector<std::int32_t> prompt(s == 0 ? prompt_tokens : 1, token);
        forward(s, prompt, 1);
        sequences.push_back(s);
        const std::vector<std::int32_t> next(sequences.size(), token);
        for (int pass = 0; pass < 2; ++pass) {
            decode(sequences, next);
            back_to_prompt();
        }
    }
    const auto widest = std::min(verify_tokens() + 1, graph_rows);
    for (auto rows = std::uint32_t(sequences.size()) + 1; !sequences.empty() && rows <= widest;
         ++rows) {
        if (prompt_tokens + rows > options.max_context) { break; }
        const std::vector<std::int32_t> row(rows, token);
        for (int pass = 0; pass < 2; ++pass) {
            const std::uint32_t one = 1;
            verify({&sequences[0], 1}, row);
            commit({&sequences[0], 1}, {&one, 1});
            back_to_prompt();
        }
    }
    impl_->settle_graph();
    for (const std::uint32_t s : sequences) { reset(s); }
}

void Executor::check_experts() const {
    impl_->for_deliveries([](auto, const ExpertDelivery& from, auto, auto) { from.check(); });
}

void Executor::recover() {
    impl_->device.synchronize();
    impl_->for_deliveries([&](std::size_t rank, ExpertDelivery& from, auto, auto) {
        RankBinding bind(impl_->device, rank);
        from.recover();
    });
}

ExpertDeliveryStats Executor::expert_stats() const {
    ExpertDeliveryStats sum;
    impl_->for_deliveries(
        [&](auto, const ExpertDelivery& from, auto, auto) { sum = sum + from.stats(); });
    return sum - impl_->startup_stats;
}

ExpertRouteCounts Executor::expert_totals() const {
    ExpertRouteCounts all;
    impl_->for_deliveries([&](auto, const ExpertDelivery& from, auto, auto) {
        const auto own = from.totals();
        all.resize(own.size());
        for (std::size_t block = 0; block < own.size(); ++block) {
            all[block].insert(all[block].end(), own[block].begin(), own[block].end());
        }
    });
    return all;
}

std::optional<NgramTableStats> Executor::engram_stats() const {
    if (!impl_->engram_reader) { return std::nullopt; }
    return impl_->engram_reader->counters();
}

std::string Executor::engram_description() const {
    if (!impl_->engram_reader) { return "disabled"; }
    return std::string(impl_->engram_reader->io_backend());
}

std::string Executor::expert_cpu_description() const {
    std::string all;
    impl_->for_deliveries([&](auto, const ExpertDelivery& from, auto, auto) {
        const std::string own = from.cpu_description();
        if (!own.empty()) { all += (all.empty() ? "" : " and ") + own; }
    });
    return all;
}

std::vector<std::uint32_t> Executor::expert_ends() const {
    std::vector<std::uint32_t> ends;
    for (const auto& range : impl_->expert_ranges) { ends.push_back(range.second); }
    return ends;
}

std::uint32_t Executor::prompt_step() const noexcept {
    return impl_->span_tokens != 0 ? impl_->span_tokens : impl_->options.prefill_chunk;
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    const ScoreRows rows{.take = &take, .first = first_row};
    const std::size_t step = impl_->span_tokens != 0 ? impl_->span_tokens : tokens.size();
    for (std::size_t at = 0; at < tokens.size(); at += step) {
        const auto part = tokens.subspan(at, std::min(step, tokens.size() - at));
        if (impl_->span_tokens != 0) {
            impl_->forward_span(sequence, part, 0, rows.from(at));
        } else {
            impl_->score_chunk_rows(sequence, part, rows.from(at));
        }
    }
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::span<const ImageRows> images,
                       std::uint32_t, const Between* between) {
    impl_->forward_into(sequence, tokens, logit_rows, 0, images, between);
}

std::uint32_t Executor::kept_tokens() const {
    return std::min<std::uint32_t>(impl_->options.prefill_chunk, 2048);
}

std::size_t Executor::back_bytes(std::uint32_t, std::uint32_t) const {
    // Fixed KV caches (no growing caches), so no bytes need mapping at a pause boundary.
    return 0;
}

bool Executor::can_map(std::size_t) const { return true; }

bool Executor::vision() const noexcept { return impl_->tower != nullptr; }

void Executor::set_images(std::uint32_t sequence, std::vector<ImageSpan> spans) {
    if (!impl_->tower) {
        throw std::invalid_argument("Hy4-Flash set_images: images need the vision tower");
    }
    impl_->image_positions.at(sequence) = ImagePositions(std::move(spans));
}

std::uint32_t Executor::encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                                     std::span<std::uint16_t> rows) {
    return impl_->encode_image(patches, grid_w, grid_h, rows);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    if (lengths.empty() || lengths.size() > kMaxLogitRows) {
        throw std::invalid_argument("Hy4-Flash forward_branches: invalid branch count");
    }
    // A branch, at most a prompt chunk, overwrites no window row that the prompt's end still
    // reads (swa_ring), only its tails.
    const SequenceSnapshot at{impl_->positions.at(sequence), impl_->histories.at(sequence)};
    impl_->copy_branch_tails(sequence, true);
    std::size_t off = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        impl_->forward_into(sequence, tokens.subspan(off, lengths[b]), 1, int(b));
        impl_->copy_branch_tails(sequence, false);
        impl_->return_to(sequence, at);
        off += lengths[b];
    }
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    if (!prompt.empty()) { forward(sequence, prompt, 0); }
    forward_branches(sequence, tokens, lengths);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    if (pieces.empty()) { return; }
    int out_i = 0;
    for (const auto& p : pieces) {
        impl_->forward_into(p.sequence, p.tokens, p.logits ? 1U : 0U, p.logits ? out_i++ : 0);
    }
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    if (sequences.empty() || sequences.size() != tokens.size()) {
        throw std::invalid_argument("Hy4-Flash decode: mismatched sequences/tokens");
    }
    impl_->device.activate_rank(0);
    const int T = int(sequences.size());
    impl_->staged->synchronize();
    auto* h_tok = static_cast<std::int32_t*>(impl_->h_meta->data());
    auto* h_pos = h_tok + impl_->max_t;
    auto* h_seq = h_pos + impl_->max_t;
    std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
    for (int i = 0; i < T; ++i) {
        const std::uint32_t s = sequences[i];
        const std::uint32_t p = impl_->positions.at(s);
        if (p >= impl_->options.max_context) {
            throw std::invalid_argument("Hy4-Flash decode exceeds max_context");
        }
        impl_->back(s, p + 1);
        h_pos[i] = int(p);
        h_seq[i] = int(s);
    }
    check_cuda(cudaMemcpyAsync(impl_->d_tokens.p, h_tok, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode tokens");
    check_cuda(cudaMemcpyAsync(impl_->d_positions.p, h_pos, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode pos");
    check_cuda(cudaMemcpyAsync(impl_->d_sequences.p, h_seq, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode seqs");
    impl_->stage_axes(sequences, h_pos, T, impl_->h_axes.get(), impl_->d_axes.p);
    impl_->prepare_engram(sequences, tokens, true);
    impl_->staged->record(impl_->stream);

    impl_->run_rows(T);
    for (int i = 0; i < T; ++i) {
        ++impl_->positions[sequences[i]];
        impl_->keep_state(sequences[i], i, i);
    }
}

Tensor Executor::logits(std::uint32_t rows) const {
    return Tensor{impl_->d_logits_bf16.p, DType::BF16,
                  {std::int32_t(impl_->cfg.vocab_size), std::int32_t(rows)}};
}

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

std::uint32_t Executor::verify_tokens() const noexcept { return impl_->verify_drafts(); }

std::uint32_t Executor::model_drafts() const noexcept {
    return impl_->drafter ? impl_->drafter->cfg.drafts : 0;
}

bool Executor::can_draft(std::uint32_t sequence) const {
    return impl_->drafter && impl_->drafter->at.at(sequence) == impl_->positions.at(sequence);
}

void Executor::draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                     std::uint32_t count, std::span<std::int32_t> drafts,
                     std::span<float> confidence, std::span<const ops::SamplingConfig> samplers) {
    impl_->draft(sequences, tokens, count, drafts, confidence, samplers);
}

Executor::DraftState Executor::draft_state(std::uint32_t sequence) const {
    if (!can_draft(sequence)) { throw std::logic_error("Hy4-Flash: no state to draft from"); }
    const Impl& m          = *impl_;
    const Impl::Drafter& d = *m.drafter;
    m.device.activate_rank(0);
    check_cuda(cudaStreamSynchronize(m.stream), "draft state");
    const auto fetch = []<class T>(const T* from, std::size_t count) {
        std::vector<T> out(count);
        check_cuda(cudaMemcpy(out.data(), from, count * sizeof(T), cudaMemcpyDeviceToHost),
                   "draft state");
        return out;
    };
    DraftState state;
    const std::size_t h = m.cfg.hidden_size;
    for (const __nv_bfloat16 v :
         fetch(static_cast<const __nv_bfloat16*>(d.hidden.p) + sequence * h, h)) {
        state.hidden.push_back(__bfloat162float(v));
    }
    const auto chosen = fetch(static_cast<const std::int32_t*>(d.selections.p) + sequence * d.select,
                              std::size_t(d.select));
    for (const Impl::DraftLayer& dl : d.layers) {
        const auto at = chosen.begin() + std::ptrdiff_t(dl.place) * d.choice;
        DraftState::Layer layer{.positions = {at + 1, at + 1 + *at}, .rows = {}};
        if (layer.positions.empty()) { // every position so far
            layer.positions.resize(m.positions.at(sequence));
            std::iota(layer.positions.begin(), layer.positions.end(), 0);
        }
        for (const std::int32_t position : layer.positions) {
            const std::size_t row =
                std::size_t(sequence) * m.options.max_context + std::size_t(position);
            for (const __half v :
                 fetch(static_cast<const __half*>(m.sparse_caches[dl.target].p) + row * m.lat_dim,
                       std::size_t(m.lat_dim))) {
                layer.rows.push_back(__half2float(v));
            }
        }
        state.layers.push_back(std::move(layer));
    }
    return state;
}

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens,
                      std::span<const std::uint32_t> widths) {
    if (sequences.empty() || tokens.empty()) {
        throw std::invalid_argument("Hy4-Flash verify: empty input");
    }
    impl_->device.activate_rank(0);
    const int T = int(tokens.size());
    std::vector<std::uint32_t> w(sequences.size());
    if (widths.empty()) {
        const std::uint32_t each = std::uint32_t(T / sequences.size());
        std::fill(w.begin(), w.end(), each);
    } else {
        w.assign(widths.begin(), widths.end());
    }
    impl_->verify_seqs.assign(sequences.begin(), sequences.end());
    impl_->verify_widths = w;
    impl_->verify_tokens.assign(tokens.begin(), tokens.end());
    impl_->verify_histories.clear();
    for (std::uint32_t s : sequences) { impl_->verify_histories.push_back(impl_->histories.at(s)); }

    impl_->staged->synchronize();
    auto* h_tok = static_cast<std::int32_t*>(impl_->h_meta->data());
    auto* h_pos = h_tok + impl_->max_t;
    auto* h_seq = h_pos + impl_->max_t;
    std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
    std::vector<std::uint32_t> seqs_u32(static_cast<std::size_t>(T));
    int row = 0;
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        const std::uint32_t s  = sequences[j];
        const std::uint32_t p0 = impl_->positions.at(s);
        impl_->back(s, p0 + w[j]);
        for (std::uint32_t k = 0; k < w[j]; ++k) {
            h_pos[row]    = int(p0 + k);
            h_seq[row]    = int(s);
            seqs_u32[row] = s;
            ++row;
        }
    }
    check_cuda(cudaMemcpyAsync(impl_->d_tokens.p, h_tok, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify tokens");
    check_cuda(cudaMemcpyAsync(impl_->d_positions.p, h_pos, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify pos");
    check_cuda(cudaMemcpyAsync(impl_->d_sequences.p, h_seq, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify seqs");
    impl_->stage_axes(seqs_u32, h_pos, T, impl_->h_axes.get(), impl_->d_axes.p);
    // Advance temporary histories for the verify rows without mutating the ledgers;
    // commit() restores and advances only accepted.
    std::vector<std::size_t> ledger_sizes(sequences.size());
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        ledger_sizes[j] = impl_->ledgers[sequences[j]].ids.size();
    }
    impl_->prepare_engram(seqs_u32, tokens, true);
    impl_->staged->record(impl_->stream);
    impl_->run_rows(T);
    // Restore histories & ledgers to pre-verify; commit() will finalize.
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        impl_->histories[sequences[j]] = impl_->verify_histories[j];
        impl_->ledgers[sequences[j]].ids.resize(ledger_sizes[j]);
    }
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> accepted) {
    if (sequences.size() != accepted.size()) {
        throw std::invalid_argument("Hy4-Flash commit: size mismatch");
    }
    std::size_t off = 0, row = 0;
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        const std::uint32_t seq = sequences[i];
        impl_->positions.at(seq) += accepted[i];
        if (accepted[i] > 0) {
            const int last = int(row + accepted[i]) - 1;
            impl_->keep_state(seq, last, last);
        }
        if (i < impl_->verify_widths.size()) { row += impl_->verify_widths[i]; }
        if (impl_->hasher != nullptr && i < impl_->verify_widths.size()) {
            const std::uint32_t keep = impl_->cfg.engram.ngram_size - 1;
            for (std::uint32_t k = 0; k < accepted[i] && off + k < impl_->verify_tokens.size(); ++k) {
                const std::int32_t cid = impl_->hasher->compressed(impl_->verify_tokens[off + k]);
                impl_->histories.at(seq).push(cid, keep);
                impl_->ledgers.at(seq).ids.push_back(cid);
            }
            off += impl_->verify_widths[i];
        }
    }
}

SequenceSnapshot Executor::snapshot(std::uint32_t sequence) {
    SequenceSnapshot out;
    snapshot(sequence, out);
    return out;
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Hy4-Flash checkpoints are disabled");
    }
    impl_->device.activate_rank(0);
    const std::size_t swa_bytes  = std::size_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::size_t tail_bytes = std::size_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    for (std::size_t i = 0; i < impl_->swa_caches.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->swa_checkpoints[i].p) + sequence * swa_bytes,
                       static_cast<const std::byte*>(impl_->swa_caches[i].p) + sequence * swa_bytes,
                       swa_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "snapshot swa");
    }
    for (std::size_t i = 0; i < impl_->tail_iv.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->cp_tail_iv[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->tail_iv[i].p) + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "snapshot tail_iv");
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->cp_tail_ig[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->tail_ig[i].p) + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "snapshot tail_ig");
    }
    out = {impl_->positions.at(sequence), impl_->histories.at(sequence)};
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& snap) {
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Hy4-Flash checkpoints are disabled");
    }
    impl_->device.activate_rank(0);
    const std::size_t swa_bytes  = std::size_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::size_t tail_bytes = std::size_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    for (std::size_t i = 0; i < impl_->swa_caches.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->swa_caches[i].p) + sequence * swa_bytes,
                       static_cast<const std::byte*>(impl_->swa_checkpoints[i].p) +
                           sequence * swa_bytes,
                       swa_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "restore swa");
    }
    for (std::size_t i = 0; i < impl_->tail_iv.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->tail_iv[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->cp_tail_iv[i].p) +
                           sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "restore tail_iv");
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->tail_ig[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->cp_tail_ig[i].p) +
                           sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "restore tail_ig");
    }
    impl_->return_to(sequence, snap);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    if (position < impl_->rewind_floors.at(sequence) || position > impl_->positions.at(sequence)) {
        return 0;
    }
    const auto slack = [&](int ring, std::uint32_t window) {
        const std::uint32_t used = window + impl_->verify_drafts();
        return std::uint32_t(ring) > used ? std::uint32_t(ring) - used : 0;
    };
    return std::min(slack(impl_->swa_ring, impl_->cfg.sliding_window),
                    slack(impl_->tail_ring, impl_->cfg.index_kpool));
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    const std::uint32_t pos = impl_->positions.at(sequence);
    if (tokens == 0) { return true; }
    if (tokens > pos) { return false; }
    const std::uint32_t target = pos - tokens;
    if (tokens > rewind_reach(sequence, target)) { return false; }
    if (impl_->hasher != nullptr) {
        impl_->histories.at(sequence) =
            impl_->ledgers.at(sequence).rewind(target, impl_->cfg.engram.ngram_size - 1);
    }
    impl_->positions.at(sequence) = target;
    impl_->forget_state(sequence);
    impl_->image_floors.lower(sequence, target);
    return true;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    const std::uint64_t swa_b  = std::uint64_t(impl_->swa_caches.size()) *
                                 std::uint64_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::uint64_t tail_b = std::uint64_t(impl_->sparse_caches.size()) * 2 *
                                 std::uint64_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    return swa_b + tail_b + impl_->sparse_row_bytes(position);
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return impl_->sparse_row_bytes(impl_->image_blocks(position) * kImageBlockTokens);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    const std::uint32_t pos = at != nullptr ? at->position : impl_->positions.at(sequence);
    if (page_bytes == 0 || std::uint64_t(pages.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Hy4-Flash save_image: insufficient page storage");
    }
    impl_->device.activate_rank(0);
    impl_->copy_image(sequence, pos, pages, page_bytes, true, at != nullptr, first_page);
    return {pos, at != nullptr ? at->history : impl_->histories.at(sequence)};
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first_page) {
    const std::uint32_t pos = image.position;
    if (page_bytes == 0 || std::uint64_t(pages.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Hy4-Flash load_image: truncated page storage");
    }
    impl_->device.activate_rank(0);
    impl_->back(sequence, pos);
    impl_->copy_image(sequence, pos, pages, page_bytes, false, false, first_page);
    impl_->positions.at(sequence)     = pos;
    impl_->forget_state(sequence);
    impl_->rewind_floors.at(sequence) = pos;
    impl_->image_floors.loaded(sequence);
    impl_->histories.at(sequence) = image.history;
    impl_->ledgers.at(sequence).start(pos, image.history);
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

} // namespace ninfer::models::hy4_flash

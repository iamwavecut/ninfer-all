#include "models/eagle3/drafter.h"

#include "core/device_launch.h"
#include "models/dflash/kernels.h"
#include "models/eagle3/kernels.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::eagle3 {
namespace {

constexpr std::size_t kAlign = 256; // per arena allocation

std::int32_t dim(std::uint64_t value) { return static_cast<std::int32_t>(value); }

std::size_t aligned(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

std::size_t plane(std::uint64_t rows, std::uint64_t columns, std::size_t element) {
    return aligned(rows * columns * element) + kAlign;
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument("EAGLE-3 drafter: " + message); }
}

using ProjectionInto = std::pair<const ops::SingleProjectionWeight*, Tensor*>;

void project(std::initializer_list<ProjectionInto> list, const Tensor& x, WorkspaceArena& work,
             cudaStream_t stream) {
    std::vector<ops::LinearInto> into;
    into.reserve(list.size());
    for (const auto& [w, out] : list) {
        into.push_back({.weight = &w->weight, .out = out, .policy = w->policy});
    }
    ops::linear_together(x, into, work, stream);
}

std::size_t linear_bytes(const ops::SingleProjectionWeight& w, std::int32_t columns) {
    return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k, w.policy, 1,
                                                std::max(columns, 1));
}

const float* fp32(const Tensor& t) { return static_cast<const float*>(t.data); }

const __nv_bfloat16* bf16(const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); }

const std::int32_t* i32(const Tensor& t) { return static_cast<const std::int32_t*>(t.data); }

// The memory of a proposal's passes: the last hidden states, the tokens and each layer's own rows.
struct Passes {
    __nv_bfloat16* residual = nullptr; // [B][H]
    std::int32_t* tokens    = nullptr; // [B]
    std::size_t rows_at = 0, plane = 0;
    std::size_t bytes = 0;

    Passes(const Config& c, std::int32_t batch, std::int32_t drafts, void* memory) {
        const std::size_t states = aligned(std::size_t(batch) * c.hidden_size * 2);
        rows_at                  = states + aligned(std::size_t(batch) * 4);
        plane = aligned(std::size_t(batch) * std::size_t(drafts) * c.key_width() * sizeof(float));
        bytes = rows_at + 2 * plane * c.num_hidden_layers;
        base  = static_cast<std::byte*>(memory);
        if (base == nullptr) { return; }
        residual = reinterpret_cast<__nv_bfloat16*>(base);
        tokens   = reinterpret_cast<std::int32_t*>(base + states);
    }

    [[nodiscard]] float* keys(std::size_t layer) const {
        return reinterpret_cast<float*>(base + rows_at + 2 * layer * plane);
    }

    [[nodiscard]] float* values(std::size_t layer) const {
        return reinterpret_cast<float*>(base + rows_at + (2 * layer + 1) * plane);
    }

private:
    std::byte* base = nullptr;
};

} // namespace

Drafter::Drafter(const Config& config, Operands operands, Target target, std::int32_t max_batch,
                 std::int32_t max_drafts)
    : config_(config), p_(std::move(operands)), target_(std::move(target)), max_batch_(max_batch),
      max_drafts_(max_drafts) {
    const Config& c = config_;
    require(target_.hidden == c.hidden_size && target_.vocab == c.vocab_size,
            "the target's width and token rows must be the drafter's");
    require(target_.domain >= 1 && std::uint32_t(target_.domain) <= c.vocab_size,
            "the drafts' vocabulary must lie within the token rows");
    require(target_.embed != nullptr && target_.head != nullptr, "the target's rows and head");
    require(target_.logits == DType::FP32, "the head writes FP32 logits");
    require(p_.layers.size() == c.num_hidden_layers, "one operand set per layer");
    require(max_batch_ >= 1 && max_batch_ <= 8, "at most eight rows a call");
    require(max_drafts_ >= 1 && std::uint32_t(max_drafts_) <= kMaximumDrafts,
            "1 to 15 drafts a proposal");
}

void Drafter::materialize(const ContextCall& call, std::span<const CyclicKVCacheLayerView> ring,
                          const Tensor& inputs, WorkspaceArena& work, cudaStream_t stream) const {
    const Config& c      = config_;
    const std::int32_t h = dim(c.hidden_size), kv = dim(c.key_width());
    const std::int32_t w = call.features.ne[1], b = call.features.ne[2];
    require(call.features.dtype == DType::BF16 &&
                call.features.ne[0] == dim(std::uint64_t(c.taps()) * c.hidden_size) && w > 0 &&
                b > 0 && b <= 8 && call.positions.ne[0] == w && call.positions.ne[1] == b &&
                call.counts.ne[0] == b && call.lanes.ne[0] == b &&
                call.max_count <= std::uint32_t(w) && call.min_count <= call.max_count,
            "the context call's geometry");
    require(ring.size() == p_.layers.size() && inputs.ne[0] == h, "one ring layer per layer");
    kernels::MixArgs mix;
    mix.features  = bf16(call.features);
    mix.tap_norms = fp32(p_.tap_norms);
    mix.fusion    = fp32(p_.fusion);
    mix.norms     = fp32(p_.context_norms);
    mix.taps      = dim(c.taps());
    mix.hidden    = h;
    mix.eps       = c.rms_norm_eps;
    mix.row       = dim(p_.layers.size());
    kernels::mix_last(mix, fp32(p_.target_gate), i32(call.counts), i32(call.lanes), w, b,
                      static_cast<float*>(inputs.data), stream);
    for (std::size_t l = 0; l < p_.layers.size(); ++l) {
        const auto scope  = work.scope();
        const auto& layer = p_.layers[l];
        // A single row of known count: its last columns, as many as the ring holds.
        const bool known         = b == 1 && call.min_count == call.max_count;
        const std::int32_t live  = known ? dim(call.max_count) : w;
        const std::int32_t first = known ? std::max(live - dim(ring[l].capacity), 0) : 0;
        const std::int32_t width = live - first, columns = width * b;
        if (columns == 0) { continue; }
        mix.row        = dim(l);
        Tensor context = work.alloc(DType::BF16, {h, columns});
        kernels::mix_columns(mix, first, columns, static_cast<__nv_bfloat16*>(context.data),
                             stream);
        Tensor key   = work.alloc(DType::BF16, {kv, columns});
        Tensor value = work.alloc(DType::BF16, {kv, columns});
        project({{&layer.context_key, &key}, {&layer.context_value, &value}}, context, work,
                stream);
        const std::int32_t* counts = i32(call.counts);
        if (known) {
            Tensor count = work.alloc(DType::I32, {1});
            ops::set_i32_scalar(count, width, stream);
            counts = i32(count);
        }
        kernels::store_context(bf16(key), bf16(value), bf16(layer.context_key_norm), c.rms_norm_eps,
                               c.rope_theta, i32(call.positions) + first, counts, i32(call.lanes),
                               width, b, ring[l], stream);
    }
}

void Drafter::pass(const ProposalCall& call, std::int32_t step,
                   std::span<const CyclicKVCacheLayerView> ring, const Tensor& inputs, void* passes,
                   WorkspaceArena& work, cudaStream_t stream) const {
    const Config& c      = config_;
    const std::int32_t h = dim(c.hidden_size), b = call.batch, k = call.width - 1;
    const std::int32_t q = dim(c.query_width()), kv = dim(c.key_width());
    const std::int32_t inner = dim(c.intermediate_size);
    const float eps          = c.rms_norm_eps;
    require(b >= 1 && b <= max_batch_ && k >= 1 && k <= max_drafts_ && step >= 0 && step < k &&
                passes != nullptr && ring.size() == p_.layers.size(),
            "the pass's geometry");
    const Passes own(c, max_batch_, max_drafts_, passes);
    const auto scope = work.scope();
    Tensor residual(own.residual, DType::BF16, {h, b});
    {
        const auto part = work.scope();
        const Tensor ids(step == 0 ? call.anchors.data : own.tokens, DType::I32, {b});
        Tensor rows = work.alloc(DType::BF16, {h, b});
        target_.embed(ids, rows, stream);
        kernels::InputArgs in;
        in.rows   = bf16(rows);
        in.bias   = fp32(p_.step_bias);
        in.state  = fp32(inputs);
        in.lanes  = i32(call.lanes);
        in.parent = step == 0 ? nullptr : own.residual;
        in.gate   = fp32(p_.draft_gate);
        in.norm   = fp32(p_.draft_norm);
        in.hidden = h;
        in.batch  = b;
        in.eps    = eps;
        kernels::pass_input(in, own.residual, stream);
    }
    for (std::size_t l = 0; l < p_.layers.size(); ++l) {
        const auto& layer = p_.layers[l];
        {
            const auto branch = work.scope();
            Tensor x          = work.alloc(DType::BF16, {h, b});
            ops::rmsnorm(residual, layer.input_norm, eps, false, x, stream);
            Tensor queries = work.alloc(DType::FP32, {q, b});
            Tensor keys    = work.alloc(DType::FP32, {kv, b});
            Tensor values  = work.alloc(DType::FP32, {kv, b});
            project({{&layer.query, &queries}, {&layer.key, &keys}, {&layer.value, &values}}, x,
                    work, stream);
            Tensor attended = work.alloc(DType::BF16, {q, b});
            kernels::AttentionArgs a;
            a.q          = static_cast<float*>(queries.data);
            a.k          = fp32(keys);
            a.v          = fp32(values);
            a.query_norm = bf16(layer.query_norm);
            a.key_norm   = bf16(layer.key_norm);
            a.own_k      = own.keys(l);
            a.own_v      = own.values(l);
            a.frontiers  = i32(call.frontiers);
            a.lanes      = i32(call.lanes);
            a.ring       = ring[l];
            a.out        = static_cast<__nv_bfloat16*>(attended.data);
            a.heads      = dim(c.num_attention_heads);
            a.kv_heads   = dim(c.num_key_value_heads);
            a.batch      = b;
            a.slots      = max_drafts_;
            a.step       = step;
            a.eps        = eps;
            a.theta      = c.rope_theta;
            a.partial =
                static_cast<float*>(work.alloc_bytes(kernels::attention_partial_floats(
                                                         a.heads, b, ring[l].capacity, a.slots) *
                                                     sizeof(float))
                                        .data);
            kernels::attention(a, stream);
            Tensor output = work.alloc(DType::FP32, {h, b});
            project({{&layer.output, &output}}, attended, work, stream);
            ops::residual_add(output, residual, stream);
        }
        {
            const auto branch = work.scope();
            Tensor x          = work.alloc(DType::BF16, {h, b});
            ops::rmsnorm(residual, layer.post_attention_norm, eps, false, x, stream);
            Tensor gate = work.alloc(DType::FP32, {inner, b});
            Tensor up   = work.alloc(DType::FP32, {inner, b});
            project({{&layer.gate, &gate}, {&layer.up, &up}}, x, work, stream);
            Tensor product = work.alloc(DType::BF16, {inner, b});
            ops::silu_mul(gate, up, product, stream);
            Tensor down = work.alloc(DType::FP32, {h, b});
            project({{&layer.down, &down}}, product, work, stream);
            ops::residual_add(down, residual, stream);
        }
    }
    Tensor hidden = work.alloc(DType::BF16, {h, b});
    ops::rmsnorm(residual, p_.final_norm, eps, false, hidden, stream);
    Tensor logits = work.alloc(DType::FP32, {dim(target_.vocab), b});
    {
        const auto part = work.scope();
        target_.head(hidden, logits, work, stream);
    }
    kernels::PickArgs pick;
    pick.logits       = fp32(logits);
    pick.stride       = target_.vocab;
    pick.domain       = target_.domain;
    pick.batch        = b;
    pick.draft_stride = k;
    pick.cap          = c.logit_softcap;
    pick.drafts       = static_cast<std::int32_t*>(call.drafts.data) + step;
    pick.confidence   = static_cast<float*>(call.confidence.data) + step;
    pick.tokens       = own.tokens;
    if (call.coupled) {
        // The row's draw of the position the draft fills, step + 1 past the anchor's, under the
        // target's key there. The cap is part of the target's law.
        if (pick.cap > 0) { dflash::kernels::softcap(logits, pick.cap, stream); }
        pick.cap        = 0;
        Tensor drawn    = work.alloc(DType::I32, {b});
        const auto part = work.scope();
        ops::sample(logits, drawn, target_.domain, call.configs, call.frontiers,
                    ops::kSamplePurposeDecode, work, stream, step + 1);
        pick.drawn = i32(drawn);
    }
    pick.scratch = work.alloc_bytes(kernels::pick_scratch_bytes(b)).data;
    kernels::pick(pick, stream);
}

std::size_t Drafter::passes_bytes(const Config& config, std::int32_t batch, std::int32_t drafts) {
    return Passes(config, batch, drafts, nullptr).bytes;
}

std::size_t Drafter::context_workspace_bytes(const Config& c, const Operands& p, std::int32_t width,
                                             std::int32_t batch) {
    const std::int32_t columns = std::max(width, 1) * batch;
    std::size_t linear         = 0;
    for (const auto& layer : p.layers) {
        linear = std::max({linear, linear_bytes(layer.context_key, columns),
                           linear_bytes(layer.context_value, columns)});
    }
    return plane(c.hidden_size, columns, 2) + 2 * plane(c.key_width(), columns, 2) +
           plane(1, 1, 4) + linear;
}

std::size_t Drafter::pass_workspace_bytes(const Config& c, const Operands& p,
                                          std::uint32_t max_context, std::int32_t batch,
                                          std::int32_t drafts, std::size_t head_bytes) {
    const std::uint64_t h = c.hidden_size, q = c.query_width(), kv = c.key_width();
    const std::uint64_t inner = c.intermediate_size;
    std::size_t linear        = 0;
    for (const auto& layer : p.layers) {
        for (const auto* w : {&layer.query, &layer.key, &layer.value, &layer.output, &layer.gate,
                              &layer.up, &layer.down}) {
            linear = std::max(linear, linear_bytes(*w, batch));
        }
    }
    std::uint32_t capacity = 0;
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        capacity = std::max(capacity, layer_capacity(c, l, max_context));
    }
    const std::size_t attention =
        plane(h, batch, 2) + plane(q, batch, 4) + 2 * plane(kv, batch, 4) + plane(q, batch, 2) +
        plane(
            kernels::attention_partial_floats(dim(c.num_attention_heads), batch, capacity, drafts),
            1, 4) +
        plane(h, batch, 4) + linear;
    const std::size_t mlp = plane(h, batch, 2) + 2 * plane(inner, batch, 4) +
                            plane(inner, batch, 2) + plane(h, batch, 4) + linear;
    const std::size_t tail =
        plane(h, batch, 2) + plane(c.vocab_size, batch, 4) + plane(1, batch, 4) +
        plane(kernels::pick_scratch_bytes(batch), 1, 1) +
        std::max(head_bytes, ops::sampling_workspace_capacity_bytes(dim(c.vocab_size), 1, batch));
    return std::max({attention, mlp, tail}) + kAlign;
}

} // namespace ninfer::models::eagle3

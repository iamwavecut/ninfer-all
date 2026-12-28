#include "models/inkling2/rotated.h"

#include "core/device_wait.h"
#include "core/tensor_parallel.h"
#include "core/weight_view.h"
#include "models/inkling2/kernels.h"
#include "ninfer/ops/linear.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

constexpr std::size_t kAlign = 256;

std::size_t aligned(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

const void* values(const Model& model, WeightId id, std::int32_t count, DType dtype) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {count});
    if (tensor.dtype != dtype) {
        throw std::invalid_argument(model.weight(id).name + ": another number format");
    }
    return tensor.data;
}

const float* fp32(const Model& model, WeightId id, std::int32_t count) {
    return static_cast<const float*>(values(model, id, count, DType::FP32));
}

ops::HadamardMix basis(const Model& model, const BasisWeights& w, int k, int blocks) {
    ops::HadamardMix out;
    out.signs  = fp32(model, w.signs, k);
    out.k      = k;
    out.blocks = blocks;
    CUDA_CHECK(cudaMemcpy(out.mix, fp32(model, w.mix, blocks * blocks),
                          std::size_t(blocks) * std::size_t(blocks) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return out;
}

// Rows of a call that multiplies the attention's stored codes: as many as requests decode at once,
// so that a request's rows do not depend on how many run beside it.
constexpr int kNarrowRows = 64;

// The products of n columns, ops::kNfColumns a launch.
void multiply(std::span<ops::NfProduct> products, int n, cudaStream_t stream) {
    for (int at = 0; at < n; at += ops::kNfColumns) {
        const int columns = std::min(ops::kNfColumns, n - at);
        ops::nf_rows(products, columns, stream);
        for (ops::NfProduct& p : products) {
            p.x += std::int64_t(columns) * p.matrix.k;
            p.out += columns * p.out_stride;
            if (p.rank != 0) { p.y += std::int64_t(columns) * p.rank; }
        }
    }
}

struct StoredRows {
    WeightRowPlanes planes;
    QType format;
};

StoredRows stored_rows(const Model& model, WeightId id) {
    const WeightRegion region = contiguous_weight_region(model.weight(id).view);
    return {weight_row_planes(region), region.parent->geometry.format};
}

ops::NfMatrix nf_matrix(const Model& model, WeightId id, int rows, int k) {
    const StoredRows w = stored_rows(model, id);
    if (!is_nf(w.format)) {
        throw std::invalid_argument(model.weight(id).name + ": a rotated matrix in NF rows");
    }
    return {w.planes.codes, w.planes.scales, w.format, rows, k};
}

// The BF16 matrix [n][k] at `data`.
Weight dense_weight(const void* data, int n, int k) {
    const std::array<std::uint64_t, 2> shape{std::uint64_t(n), std::uint64_t(k)};
    WeightParent parent;
    parent.geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
    parent.data     = static_cast<const std::byte*>(data);
    const WeightView view{{shape.begin(), shape.end()}, {{&parent, 0, parent.geometry.elements}}};
    return native_weight(view);
}

template <class T>
T* take(WorkspaceArena& work, std::size_t count) {
    return static_cast<T*>(work.alloc_bytes(count * sizeof(T)).data);
}

} // namespace

RotatedWeights::RotatedWeights(const Model& model, DeviceContext& device)
    : model_(model), device_(device) {
    const TextConfig& c  = model.config();
    const TextWeights& w = model.weights();
    if (!w.rotated) { throw std::invalid_argument("inkling2: a model without rotated weights"); }
    hidden_   = int(c.hidden_size);
    width_    = int(c.moe_intermediate_size);
    query_    = int(c.num_attention_heads * c.head_dim);
    relative_ = int(c.num_attention_heads * c.relative_width);
    kv_       = int(c.num_key_value_heads * c.head_dim);
    vocab_    = int(c.vocab_size);
    top_k_    = int(c.top_k_experts);
    const std::array<int, kMatrices> rows{query_, query_, relative_, kv_, kv_, hidden_};
    // R is orthogonal: a product of plain rows with x is one of their rotated rows with R x.
    const auto rotated = [&](const auto* plain, int n, const ops::HadamardMix& basis) {
        DeviceBuffer& out =
            rotated_.emplace_back(std::size_t(n) * std::size_t(basis.k) * sizeof(float));
        ops::hadamard_mix_rows(plain, n, basis, static_cast<float*>(out.p), nullptr);
        return static_cast<const float*>(out.p);
    };
    for (const LayerWeights& lw : w.layers) {
        const RotatedLayerWeights& r = lw.rotated.value();
        const AttentionWeights& a    = lw.attention;
        Layer layer;
        layer.input  = basis(model, r.input, hidden_, 9);
        layer.output = basis(model, r.output, query_, 3);
        const std::array<WeightId, kMatrices> ids{a.query, a.gate,  a.relative,
                                                  a.key,   a.value, a.output};
        for (std::size_t i = 0; i < kMatrices; ++i) {
            const int k = i == kOutput ? query_ : hidden_;
            Matrix& m   = layer.matrices[i];
            m.rows      = nf_matrix(model, ids[i], rows[i], k);
            if (const auto& low = r.low_rank[i]) {
                m.rank  = int(low->rank);
                m.left  = fp32(model, low->left, rows[i] * m.rank);
                m.right = fp32(model, low->right, m.rank * k);
                if (i == kOutput) { m.right = rotated(m.right, m.rank, layer.output); }
            }
        }
        layers_.push_back(layer);
        auto& experts = experts_.emplace_back();
        for (std::size_t rank = 0; rank < device.size(); ++rank) {
            experts.emplace_back();
            experts.back().gate_up = basis(model, r.gate_up, hidden_, 9);
            experts.back().down    = basis(model, r.down, width_, 9);
        }
    }
    const RotatedTextWeights& t = *w.rotated;
    constexpr int kCodes        = 4096;
    first_expert_codes_         = values(model, t.expert_codes, kCodes, DType::I8);
    const void* vocabulary      = values(model, t.vocabulary_codes, kCodes, DType::I8);
    expert_codes_.resize(device.size());
    std::vector<std::int8_t> codes(kCodes);
    CUDA_CHECK(cudaMemcpy(codes.data(), first_expert_codes_, kCodes, cudaMemcpyDeviceToHost));
    for (std::size_t rank = 1; rank < device.size(); ++rank) {
        RankBinding bind(device, rank);
        expert_codes_[rank] = DeviceBuffer(kCodes);
        expert_codes_[rank].copy_from_host(codes.data(), kCodes);
    }
    // Each table's INT32 list names every row or token once.
    const auto places = [&](WeightId id) {
        const auto* on_device =
            static_cast<const std::int32_t*>(values(model, id, vocab_, DType::I32));
        std::vector<std::int32_t> host(static_cast<std::size_t>(vocab_));
        CUDA_CHECK(cudaMemcpy(host.data(), on_device, host.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<bool> seen(host.size(), false);
        for (const std::int32_t at : host) {
            if (at < 0 || at >= vocab_ || seen[std::size_t(at)]) {
                throw std::invalid_argument(model.weight(id).name +
                                            ": not a permutation of the vocabulary");
            }
            seen[std::size_t(at)] = true;
        }
        return std::pair{on_device, std::move(host)};
    };
    tokens_.basis         = basis(model, t.token_embedding_basis, hidden_, 9);
    tokens_.rows          = places(t.token_embedding_rows).first;
    tokens_.trellis_codes = vocabulary;
    for (std::size_t i = 0; i < t.token_embedding.size(); ++i) {
        const StoredRows part          = stored_rows(model, t.token_embedding[i]);
        tokens_.parts[tokens_.count++] = {part.planes.codes, part.planes.scales, part.format,
                                          int(c.token_embedding_rows[i].rows)};
    }
    head_basis_             = basis(model, t.output_head_basis, hidden_, 9);
    const auto [ids, order] = places(t.output_head_tokens);
    int first               = 0;
    for (std::size_t i = 0; i < t.output_head.size(); ++i) {
        const StoredRows stored = stored_rows(model, t.output_head[i]);
        HeadPart part;
        part.rows   = int(c.output_head_rows[i].rows);
        part.tokens = ids + first;
        part.first  = order[std::size_t(first)];
        if (is_nf(stored.format)) {
            part.nf = {stored.planes.codes, stored.planes.scales, stored.format, part.rows,
                       hidden_};
        } else if (is_tcq(stored.format)) {
            part.tcq = {stored.planes.codes, stored.planes.scales,
                        vocabulary,          stored.format,
                        part.rows,           hidden_};
        } else {
            bool run = stored.format == QType::BF16;
            for (int r = 0; r < part.rows; ++r) {
                run = run && order[std::size_t(first + r)] == part.first + r;
            }
            if (!run) {
                throw std::invalid_argument(model.weight(t.output_head[i]).name +
                                            ": BF16 rows of consecutive tokens");
            }
            part.f32 = rotated(reinterpret_cast<const __nv_bfloat16*>(stored.planes.codes),
                               part.rows, head_basis_);
        }
        head_.push_back(part);
        first += part.rows;
    }
    CUDA_CHECK(ninfer::wait_for_device());
}

std::size_t RotatedWeights::workspace_bytes(int tokens, int head_rows) const {
    const std::size_t t = std::size_t(tokens), h = std::size_t(hidden_), q = std::size_t(query_);
    std::size_t rank = 0;
    for (const Layer& layer : layers_) {
        for (const Matrix& m : layer.matrices) { rank = std::max(rank, std::size_t(m.rank)); }
    }
    // Narrow calls hold the rotated inputs, wider ones the matrices written out.
    const std::size_t narrow = std::min(t, std::size_t(kNarrowRows));
    const bool wide          = tokens > kNarrowRows;
    const std::size_t low    = aligned(t * rank * 4);
    const std::size_t written =
        !wide ? 0
              : std::max(aligned((2 * q + std::size_t(relative_)) * h * 2),
                         aligned(2 * std::size_t(kv_) * h * 2) + aligned(t * std::size_t(kv_) * 4));
    const std::size_t inputs = 5 * low + std::max(aligned(3 * narrow * h * 4), written);
    const std::size_t output = low + aligned(t * q * 4) + (wide ? aligned(q * h * 2) : 0);
    const std::size_t head =
        aligned(std::size_t(head_rows) * h * 4) + ops::split_rows_bytes(head_rows, hidden_);
    return std::max({inputs, output, head});
}

std::size_t RotatedWeights::expert_workspace_bytes(int tokens, int pairs) const {
    return ops::split_rows_bytes(tokens, hidden_) + ops::split_rows_bytes(pairs, width_);
}

void RotatedWeights::token_rows(const std::int32_t* ids, int n, float* out, std::int64_t ld,
                                cudaStream_t stream) const {
    ops::rotated_table_rows(tokens_, ids, n, out, ld, stream);
}

const float* RotatedWeights::low_rank_rows(const Matrix& m, const float* x, int t, float* split,
                                           WorkspaceArena& work, cudaStream_t stream) const {
    auto* y = take<float>(work, std::size_t(t) * std::size_t(m.rank));
    kernels::gemm_f32(m.rank, t, m.rows.k, m.right, x, y, split, stream);
    return y;
}

void RotatedWeights::project(std::size_t layer, const Inputs& in, float* qgr, float* kv,
                             WorkspaceArena& work, cudaStream_t stream) const {
    const Layer& l           = layers_.at(layer);
    const auto scope         = work.scope();
    const int t              = in.tokens;
    const bool narrow        = t <= kNarrowRows;
    const std::int64_t row   = std::int64_t(2) * query_ + relative_,
                       plane = std::int64_t(t) * hidden_;
    const std::array<int, 5> offsets{0, query_, 2 * query_, 0, kv_};
    // K reads input 1 and V input 2 of three.
    const auto input = [&](std::size_t i) {
        return in.distinct == 3 && i >= kKey ? int(i) - 2 : 0;
    };
    const auto out   = [&](std::size_t i) { return (i < kKey ? qgr : kv) + offsets[i]; };
    const auto pitch = [&](std::size_t i) { return i < kKey ? row : std::int64_t(2) * kv_; };
    const float* x   = nullptr;
    if (narrow) {
        auto* rotated = take<float>(work, std::size_t(in.distinct) * std::size_t(plane));
        ops::hadamard_mix_rows(in.f32, in.distinct * t, l.input, rotated, stream);
        x = rotated;
    }
    std::array<ops::NfProduct, 5> products;
    for (std::size_t i = 0; i < products.size(); ++i) {
        const Matrix& m   = l.matrices[i];
        ops::NfProduct& p = products[i];
        p.matrix          = m.rows;
        p.x               = x != nullptr ? x + input(i) * plane : nullptr;
        p.out             = out(i);
        p.out_stride      = pitch(i);
        if (m.rank != 0) {
            p.left = m.left;
            p.rank = m.rank;
            p.y    = low_rank_rows(m, in.f32 + input(i) * plane, t, in.split, work, stream);
        }
    }
    if (narrow) {
        multiply(products, t, stream);
        return;
    }
    const auto bf16 = [&](int i) {
        return Tensor(const_cast<__nv_bfloat16*>(in.bf16) + i * plane, DType::BF16, {hidden_, t});
    };
    {
        // One matrix [Q; gate; relative], whose rows are a row of qgr.
        const auto part = work.scope();
        auto* plain     = take<__nv_bfloat16>(work, std::size_t(row) * std::size_t(hidden_));
        for (std::size_t i = kQuery; i <= kRelative; ++i) {
            ops::nf_expand(l.matrices[i].rows, l.input, plain + std::int64_t(offsets[i]) * hidden_,
                           stream);
        }
        Tensor y(qgr, DType::FP32, {int(row), t});
        ops::linear(bf16(0), dense_weight(plain, int(row), hidden_), y, stream);
    }
    {
        const auto part = work.scope();
        auto* plain =
            take<__nv_bfloat16>(work, std::size_t(2) * std::size_t(kv_) * std::size_t(hidden_));
        for (const std::size_t i : {kKey, kValue}) {
            ops::nf_expand(l.matrices[i].rows, l.input, plain + std::int64_t(offsets[i]) * hidden_,
                           stream);
        }
        if (in.distinct == 1) {
            Tensor y(kv, DType::FP32, {2 * kv_, t});
            ops::linear(bf16(0), dense_weight(plain, 2 * kv_, hidden_), y, stream);
        } else {
            auto* rows = take<float>(work, std::size_t(t) * std::size_t(kv_));
            for (const std::size_t i : {kKey, kValue}) {
                Tensor y(rows, DType::FP32, {kv_, t});
                ops::linear(bf16(input(i)),
                            dense_weight(plain + std::int64_t(offsets[i]) * hidden_, kv_, hidden_),
                            y, stream);
                CUDA_CHECK(cudaMemcpy2DAsync(out(i), std::size_t(pitch(i)) * 4, rows,
                                             std::size_t(kv_) * 4, std::size_t(kv_) * 4,
                                             std::size_t(t), cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
    for (const ops::NfProduct& p : products) {
        if (p.rank == 0) { continue; }
        ops::add_low_rank(p.left, p.y, p.matrix.rows, p.rank, t, p.out, p.out_stride, stream);
    }
}

void RotatedWeights::output(std::size_t layer, const __nv_bfloat16* x, int t, float* split,
                            float* y, WorkspaceArena& work, cudaStream_t stream) const {
    const Layer& l    = layers_.at(layer);
    const Matrix& m   = l.matrices[kOutput];
    const auto scope  = work.scope();
    const bool narrow = t <= kNarrowRows;
    ops::NfProduct p;
    p.matrix     = m.rows;
    p.out        = y;
    p.out_stride = hidden_;
    if (narrow || m.rank != 0) {
        auto* rotated = take<float>(work, std::size_t(t) * std::size_t(query_));
        ops::hadamard_mix_rows(x, t, l.output, rotated, stream);
        p.x = rotated;
        if (m.rank != 0) {
            p.left = m.left;
            p.rank = m.rank;
            p.y    = low_rank_rows(m, rotated, t, split, work, stream);
        }
    }
    if (narrow) {
        multiply({&p, 1}, t, stream);
        return;
    }
    auto* plain = take<__nv_bfloat16>(work, std::size_t(hidden_) * std::size_t(query_));
    ops::nf_expand(m.rows, l.output, plain, stream);
    Tensor out(y, DType::FP32, {hidden_, t});
    ops::linear(Tensor(const_cast<__nv_bfloat16*>(x), DType::BF16, {query_, t}),
                dense_weight(plain, hidden_, query_), out, stream);
    if (m.rank != 0) { ops::add_low_rank(p.left, p.y, hidden_, p.rank, t, y, hidden_, stream); }
}

void RotatedWeights::head(const __nv_bfloat16* x, int n, float* out, std::int64_t stride,
                          float* split, WorkspaceArena& work, cudaStream_t stream) const {
    const auto scope = work.scope();
    auto* rotated    = take<float>(work, std::size_t(n) * std::size_t(hidden_));
    ops::hadamard_mix_rows(x, n, head_basis_, rotated, stream);
    std::vector<ops::NfProduct> products;
    for (const HeadPart& part : head_) {
        if (part.f32 != nullptr) {
            kernels::gemm_f32(part.rows, n, hidden_, part.f32, rotated, out + part.first, split,
                              stream, 0, stride);
        } else if (part.tcq.codes != nullptr) {
            const ops::SplitRows q =
                ops::tcq_input_at(work.alloc_bytes(ops::split_rows_bytes(n, hidden_)).data, n,
                                  hidden_, ops::tcq_matrix_route(n));
            ops::hadamard_mix_split(x, n, head_basis_, q, stream);
            ops::tcq_rows(part.tcq, q, n, out, stride, part.tokens, stream);
        } else {
            ops::NfProduct& p = products.emplace_back();
            p.matrix          = part.nf;
            p.x               = rotated;
            p.out             = out;
            p.out_stride      = stride;
            p.places          = part.tokens;
        }
    }
    multiply(products, n, stream);
}

void RotatedWeights::set_experts(std::size_t layer, std::size_t rank,
                                 std::span<const QType> gate_up, std::span<const QType> down) {
    Experts& e      = experts_.at(layer).at(rank);
    e.gate_up_rates = ops::TcqExpertRates(gate_up);
    e.down_rates    = ops::TcqExpertRates(down);
    if (rank == 0) { return; }
    const auto copy = [&](ops::HadamardMix& basis, DeviceBuffer& signs) {
        std::vector<float> host(static_cast<std::size_t>(basis.k));
        CUDA_CHECK(cudaMemcpy(host.data(), basis.signs, host.size() * 4, cudaMemcpyDeviceToHost));
        signs = DeviceBuffer(host.size() * 4);
        signs.copy_from_host(host.data(), host.size() * 4);
        basis.signs = static_cast<const float*>(signs.p);
    };
    copy(e.gate_up, e.gate_up_signs);
    copy(e.down, e.down_signs);
}

void RotatedWeights::expert_input(std::size_t layer, const float* x, int t,
                                  const ops::SplitRows& out, cudaStream_t stream) const {
    ops::hadamard_mix_split(x, t, experts_.at(layer).front().gate_up, out, stream);
}

void RotatedWeights::experts(std::size_t layer, std::size_t rank, const ExpertCall& call,
                             WorkspaceArena& work, cudaStream_t stream) const {
    const Experts& own  = experts_.at(layer).at(rank);
    const TextConfig& c = model_.config();
    const std::size_t e = c.num_experts;
    const void* table   = rank == 0 ? first_expert_codes_ : expert_codes_[rank].p;
    const auto scope    = work.scope();
    ops::tcq_expert_rows({call.tables + 2 * e, call.tables, &own.gate_up_rates, table}, 2 * width_,
                         hidden_, *call.routing, call.max_active, call.pairs, call.x, top_k_,
                         call.gate_up, stream);
    kernels::situ_rows(call.gate_up, 2 * std::int64_t(width_), call.pairs, width_, call.pair_scale,
                       c.gate_cap, c.up_cap, call.middle, stream);
    const ops::SplitRows middle =
        ops::tcq_input_at(work.alloc_bytes(ops::split_rows_bytes(call.pairs, width_)).data,
                          call.pairs, width_, ops::tcq_rows_route(call.pairs));
    ops::hadamard_mix_split(call.middle, call.pairs, own.down, middle, stream);
    ops::tcq_expert_rows({call.tables + 3 * e, call.tables + e, &own.down_rates, table}, hidden_,
                         width_, *call.routing, call.max_active, call.pairs, middle, 1, call.rows,
                         stream);
}

} // namespace ninfer::models::inkling2

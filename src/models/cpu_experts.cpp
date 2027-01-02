#include "models/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
// After the bridge, which brings the CUDA host definitions fixed_point.cuh's qualifiers need.
#include "ops/common/fixed_point.cuh"
#include "ops/common/situ.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>

namespace ninfer::models {
namespace {

namespace gguf = ops::gguf;
using Kind     = ops::StqActivation::Kind;

// Rows per task are a multiple of 16 (64 bytes of FP32 outputs). A [gate; up] task takes rows of
// one expert's gate or up, a down task the same rows of every CPU expert, so that no two tasks add
// to the same sums.
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

bool stq(const CpuExpertLayer& layer) { return is_stq(layer.gate_up); }

} // namespace

CpuExpertLayer::CpuExpertLayer(const ExpertBanks& bank)
    : gate_up(bank.gate_up_type), down(bank.down_type),
      gate_up_row_bytes(std::int64_t(bank.gate_up_row_bytes)),
      down_row_bytes(std::int64_t(bank.down_row_bytes)), split(bank.split), up(bank.up_type),
      up_row_bytes(std::int64_t(bank.up_row_bytes)) {}

CpuExpertLayer CpuExpertLayer::part(std::size_t first, std::size_t last) const {
    CpuExpertLayer out = *this;
    const auto take    = [&](auto& values, std::size_t each) {
        if (values.empty()) { return; }
        values = {values.begin() + std::ptrdiff_t(first * each),
                  values.begin() + std::ptrdiff_t(last * each)};
    };
    take(out.factors, 2);
    take(out.stq.gate_up, 1);
    take(out.stq.down, 1);
    return out;
}

CpuExperts::CpuExperts(std::vector<CpuExpertLayer> layers, CpuExpertShape shape,
                       CpuExpertActivation activation, ops::GgufCpuBackend backend)
    : layers_(std::move(layers)), shape_(shape), activation_(std::move(activation)),
      backend_(ops::gguf_cpu_backend_selected(backend)) {
    const auto& [hidden, width, top_k] = shape_;
    const bool clamped = activation_.formula.kind == Kind::ClampedSwiglu ||
                         activation_.formula.kind == Kind::ClampedSwigluBf16;
    if (hidden <= 0 || width <= 0 || hidden % kRowQuantum != 0 || width % kRowQuantum != 0 ||
        top_k <= 0 ||
        activation_.formula.kind == Kind::ClampedRelu2 ||
        (clamped && !(activation_.formula.limit > 0))) {
        throw std::invalid_argument("CPU experts: invalid expert geometry or activation");
    }
}

bool CpuExperts::computes(const CpuExpertLayer& layer, CpuExpertShape shape) noexcept {
    if (is_stq(layer.gate_up) || is_stq(layer.down)) {
        return is_stq(layer.gate_up) && is_stq(layer.down) && !layer.split &&
               layer.stq.down_basis != nullptr;
    }
    const auto fits = [](QType format, int k) {
        return ops::gguf_cpu_supported(format) && k % gguf_block_shape(format).elements == 0;
    };
    return fits(layer.gate_up, shape.hidden) && fits(layer.down, shape.width) &&
           (!layer.split || fits(layer.up, shape.hidden));
}

void CpuExperts::serve(ExpertCpuOptions& delivery, std::optional<float> dma_share,
                       std::uint32_t threads) {
    delivery.products      = this;
    delivery.input_bytes   = input_bytes();
    delivery.product_bytes = product_bytes();
    delivery.share         = 1.0 - double(dma_share.value_or(0.0F));
    delivery.balance       = !dma_share;
    delivery.threads       = threads;
}

std::size_t CpuExperts::activation_bytes(const CpuExpertLayer& layer, int tokens) const {
    // The INT8 codes [tokens][hidden] of STQ rows' input, then its FP32 scales [tokens].
    return stq(layer) ? std::size_t(tokens) * (std::size_t(shape_.hidden) + sizeof(float))
                      : gguf::vector_activation_bytes(shape_.hidden, tokens);
}
std::size_t CpuExperts::weight_bytes(int tokens) const {
    return std::size_t(tokens) * shape_.top_k * sizeof(float);
}

bool CpuExperts::scaled(const CpuExpertLayer& layer) const {
    return stq(layer) ? activation_.stq_token_scales : activation_.token_scales;
}

std::vector<ExpertDelivery::Input> CpuExperts::inputs(std::size_t layer, int tokens,
                                                      const Call& call) const {
    std::vector<ExpertDelivery::Input> out;
    const CpuExpertLayer& own = layers_.at(layer);
    if (stq(own)) {
        out.push_back({call.stq.codes, std::size_t(tokens) * shape_.hidden});
        out.push_back({call.stq.scales, std::size_t(tokens) * sizeof(float)});
    } else {
        out.push_back({call.activation, activation_bytes(own, tokens)});
    }
    out.push_back({call.weights, weight_bytes(tokens)});
    if (scaled(own)) {
        out.push_back({call.scales, std::size_t(tokens) * sizeof(float)});
    }
    return out;
}

std::size_t CpuExperts::input_bytes() const {
    std::size_t activation = 0;
    for (const auto& layer : layers_) {
        activation = std::max(activation, activation_bytes(layer, kMaxTokens));
    }
    return activation + weight_bytes(kMaxTokens) +
           (activation_.token_scales || activation_.stq_token_scales ? kMaxTokens * sizeof(float)
                                                                     : 0);
}
std::size_t CpuExperts::product_bytes() const {
    return std::size_t(kMaxTokens) * shape_.hidden * sizeof(std::uint64_t);
}

bool CpuExperts::supports(std::size_t layer) const {
    return layer < layers_.size() && computes(layers_[layer], shape_);
}

void CpuExperts::open(const CpuExpertLayer& layer, const Work& work, std::size_t index,
                      int tokens) {
    const auto& [hidden, width, top_k] = shape_;
    const auto& blobs                  = work.blobs[index];
    Job& job                           = jobs_[index];
    job.expert                         = work.experts[index];
    job.pairs.clear();
    job.tokens.clear();
    for (int p = 0; p < int(work.ids.size()); ++p) {
        if (work.ids[std::size_t(p)] != job.expert) { continue; }
        job.pairs.push_back(p);
        job.tokens.push_back(p / top_k);
    }
    if (job.pairs.empty() || blobs.size() < (stq(layer) ? 4U : layer.split ? 3U : 2U)) {
        throw std::invalid_argument("CPU experts: an expert without pairs or blobs");
    }
    const auto bytes = [&](std::size_t blob) {
        return reinterpret_cast<const std::uint8_t*>(blobs[blob]);
    };
    const auto* input = reinterpret_cast<const std::uint8_t*>(work.inputs);
    const auto* codes = reinterpret_cast<const std::int8_t*>(input);
    const int n       = int(job.pairs.size());
    job.gate_up       = bytes(0);
    job.down          = bytes(layer.split ? 2 : 1);
    if (stq(layer)) {
        const auto& rows = layer.stq.gate_up.at(std::size_t(job.expert));
        job.up_rows = job.gate_up + std::size_t(width) * stq_row_bytes(rows.format, hidden);
        job.gate_up_norms = reinterpret_cast<const std::uint16_t*>(bytes(2));
        job.down_norms    = reinterpret_cast<const std::uint16_t*>(bytes(3));
        const auto* scales = reinterpret_cast<const float*>(input + std::size_t(tokens) * hidden);
        job.stq_input.fit(n, hidden);
        job.stq_middle.fit(n, width);
        for (int j = 0; j < n; ++j) {
            const int token = job.tokens[std::size_t(j)];
            job.stq_input.set(j, codes + std::size_t(token) * hidden, scales[token]);
        }
    } else {
        job.up_rows = layer.split ? bytes(1)
                                  : job.gate_up + std::size_t(width) * layer.gate_up_row_bytes;
        const auto* ds = reinterpret_cast<const std::uint16_t*>(
            input + gguf::vector_activation_scales_offset(hidden, tokens));
        job.input.fit(n, hidden);
        job.middle.fit(n, width);
        job.input.load_q8_1(layer.gate_up, codes, ds, job.tokens);
        if (layer.split) {
            job.up_input.fit(n, hidden);
            job.up_input.load_q8_1(layer.up, codes, ds, job.tokens);
        }
        job.middle.reset(layer.down, n);
    }
    job.gate.resize(std::size_t(n) * width);
    job.up.resize(std::size_t(n) * width);
    job.middle_bf16.resize(std::size_t(n) * width);
    job.rows.resize(std::size_t(n) * hidden);
    job.exponent.assign(std::size_t(n), 0);
}

void CpuExperts::gate_rows(const CpuExpertLayer& layer, Job& job, bool up, int begin,
                           int end) const {
    const auto width          = std::size_t(shape_.width);
    float* const out          = (up ? job.up : job.gate).data();
    const std::uint8_t* const rows = up ? job.up_rows : job.gate_up;
    if (stq(layer)) {
        const auto& own = layer.stq.gate_up[std::size_t(job.expert)];
        return ops::stq_cpu_rows(
            own.matrix(rows, job.gate_up_norms + (up ? width : 0), shape_.hidden), job.stq_input,
            begin, end, out, width, backend_);
    }
    const bool own = up && layer.split;
    const ops::GgufCpuMatrix w{own ? layer.up : layer.gate_up, rows,
                               own ? layer.up_row_bytes : layer.gate_up_row_bytes, shape_.width,
                               shape_.hidden};
    ops::gguf_cpu_rows(w, own ? job.up_input : job.input, begin, end, out, width, backend_);
}

void CpuExperts::down_rows(const CpuExpertLayer& layer, Job& job, int begin, int end) const {
    const auto hidden = std::size_t(shape_.hidden);
    if (stq(layer)) {
        const auto& own = layer.stq.down[std::size_t(job.expert)];
        return ops::stq_cpu_rows(own.matrix(job.down, job.down_norms, shape_.width),
                                 job.stq_middle, begin, end, job.rows.data(), hidden, backend_);
    }
    const ops::GgufCpuMatrix w{layer.down, job.down, layer.down_row_bytes, shape_.hidden,
                               shape_.width};
    ops::gguf_cpu_rows(w, job.middle, begin, end, job.rows.data(), hidden, backend_);
}

void CpuExperts::activate(const CpuExpertLayer& layer, Job& job, int j, float scale) const {
    const auto width          = std::size_t(shape_.width);
    float* const gate         = job.gate.data() + std::size_t(j) * width;
    float* const up           = job.up.data() + std::size_t(j) * width;
    std::uint16_t* const middle = job.middle_bf16.data() + std::size_t(j) * width;
    if (!layer.factors.empty()) {
        const float* factor = layer.factors.data() + 2 * std::size_t(job.expert);
        for (std::size_t r = 0; r < width; ++r) {
            gate[r] = ops::silu_detail::mul(gate[r], factor[0]);
            up[r]   = ops::silu_detail::mul(up[r], factor[1]);
        }
    }
    const ops::StqActivation& f = activation_.formula;
    switch (f.kind) {
    case Kind::Swiglu: ops::gguf_cpu_swiglu_bf16(gate, up, width, middle, backend_); break;
    case Kind::Geglu: ops::gguf_cpu_geglu_bf16(gate, up, width, middle, backend_); break;
    case Kind::ClampedSwiglu:
    case Kind::ClampedSwigluBf16:
        ops::gguf_cpu_clamped_swiglu_bf16(gate, up, width, scale, f.limit,
                                          f.kind == Kind::ClampedSwigluBf16, middle, backend_);
        break;
    case Kind::Situ:
        for (std::size_t r = 0; r < width; ++r) {
            middle[r] = ops::gguf_cpu_detail::float_to_bf16(
                ops::situ(gate[r], up[r], f.limit, f.up_limit));
        }
        break;
    case Kind::ClampedRelu2: break; // the constructor refuses it
    }
    if (stq(layer)) {
        thread_local std::vector<std::int8_t> column;
        thread_local std::vector<float> space;
        column.resize(width);
        const float step = layer.stq.down_basis->quantize(middle, column.data(), space);
        job.stq_middle.set(j, column.data(), step);
        return;
    }
    if (activation_.guard &&
        gguf::vector_activation_f16_sums(ops::detail::gguf_type(layer.down))) {
        job.exponent[std::size_t(j)] = activation_.guard(middle);
    }
    job.middle.quantize_bf16(j, middle, 0, job.middle.groups());
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock                        = std::chrono::steady_clock;
    const auto started                 = Clock::now();
    const CpuExpertLayer& layer        = layers_.at(work.layer);
    const auto& [hidden, width, top_k] = shape_;
    const int pairs                    = int(work.ids.size());
    const int tokens                   = pairs / top_k;
    if (pairs % top_k != 0 || tokens < 1 || tokens > kMaxTokens) {
        throw std::invalid_argument("CPU experts: a call of 1 to 64 tokens");
    }
    const auto* weights =
        reinterpret_cast<const float*>(work.inputs + activation_bytes(layer, tokens));
    const auto* scales = weights + pairs;
    auto* sums         = reinterpret_cast<std::uint64_t*>(work.products);
    std::memset(sums, 0, std::size_t(tokens) * hidden * sizeof(std::uint64_t));

    const std::size_t count = work.experts.size();
    if (jobs_.size() < count) { jobs_.resize(count); }
    // Gate and up rows: the stored [gate; up] matrix's first and second `width` rows.
    std::vector<RowPart> parts;
    std::vector<std::pair<std::uint32_t, int>> columns;
    double cost = 0;
    for (std::size_t i = 0; i < count; ++i) {
        open(layer, work, i, tokens);
        const int own    = int(jobs_[i].pairs.size());
        const double one = ExpertSplit::cpu_work(1.0, own);
        parts.push_back({width, one});
        parts.push_back({width, one});
        cost += one;
        for (int j = 0; j < own; ++j) { columns.emplace_back(std::uint32_t(i), j); }
    }
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    auto tasks                  = row_tasks(parts, threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        gate_rows(layer, jobs_[task.part / 2], (task.part & 1U) != 0, task.begin, task.end);
    });
    const auto rows_done = work.pool ? work.pool->finished() : Clock::now();
    const auto middle    = Clock::now();
    // The BF16 middle, as the GPU forms it before quantizing it for the down rows, a pair a task.
    run(work.pool, columns.size(), [&](std::size_t index) {
        const auto [i, j] = columns[index];
        Job& job          = jobs_[i];
        activate(layer, job, j,
                 scaled(layer) ? scales[job.tokens[std::size_t(j)]] : 1.0F);
    });
    const RowPart down{hidden, cost};
    tasks = row_tasks(std::span(&down, 1), threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const int begin = tasks[index].begin;
        const int end   = tasks[index].end;
        for (std::size_t i = 0; i < count; ++i) {
            Job& job = jobs_[i];
            down_rows(layer, job, begin, end);
            for (std::size_t j = 0; j < job.pairs.size(); ++j) {
                const float weight = std::ldexp(weights[job.pairs[j]], job.exponent[j]);
                const float* row   = job.rows.data() + j * hidden;
                std::uint64_t* sum = sums + std::size_t(job.tokens[j]) * hidden;
                // Two's complement: the GPU's unsigned atomic additions, modulo 2^64.
                for (int r = begin; r < end; ++r) {
                    sum[r] += static_cast<std::uint64_t>(ops::fixed_product(row[r], weight));
                }
            }
        }
    });
    const auto done = Clock::now();
    return {
        std::size_t(tokens) * hidden * sizeof(std::uint64_t),
        std::chrono::duration<double, std::micro>(rows_done - started + (done - middle)).count()};
}

} // namespace ninfer::models

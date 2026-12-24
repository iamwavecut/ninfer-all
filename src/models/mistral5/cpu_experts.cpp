#include "models/mistral5/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/cpu_rows.h"
#include "models/mistral5/model.h"
#include "models/mistral5/weights.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::mistral5 {
namespace {

// Rows per task are a multiple of 16: 64 bytes of FP32 outputs.
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

void rows(const CpuRowsCall& call, ops::GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (backend == ops::GgufCpuBackend::Avx512Vnni) { return cpu_rows_avx512(call); }
    if (ops::gguf_cpu_backend_avx2(backend)) { return cpu_rows_avx2(call); }
#endif
    (void)backend;
    cpu_rows_scalar(call);
}

void tiles(const CpuRowsCall& call, ops::GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (backend == ops::GgufCpuBackend::Avx512Vnni) { return cpu_tiles_avx512(call); }
    if (ops::gguf_cpu_backend_avx2(backend)) { return cpu_tiles_avx2(call); }
#endif
    (void)backend;
    cpu_tiles_scalar(call);
}

// The kernels here multiply FP32 values: where the processor has AVX-512, its sixteen lanes run
// before the AVX2 kernels that the GGUF products' AVX-VNNI choice would give.
ops::GgufCpuBackend chosen(ops::GgufCpuBackend backend) {
    if (backend == ops::GgufCpuBackend::Automatic &&
        ops::gguf_cpu_backend_available(ops::GgufCpuBackend::Avx512Vnni)) {
        return ops::GgufCpuBackend::Avx512Vnni;
    }
    return ops::gguf_cpu_backend_selected(backend);
}

constexpr float kValues[16] = {0.F,  .5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                               -0.F, -.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};

// The power of two of a block's exponent byte; byte 0 is the subnormal 2^-127.
float block_scale(std::uint8_t exponent) {
    return exponent ? std::bit_cast<float>(std::uint32_t(exponent) << 23) : 0x1p-127F;
}

// The sum of a row's 32 lanes, activated and rounded to BF16: they fold on their halves first,
// then neighbour by neighbour.
float row_sum(float (&lane)[32], bool activate) {
    for (int n = 16; n; n /= 2) {
        for (int j = 0; j < n; ++j) {
            lane[j] = n == 16 ? lane[j] + lane[j + 16] : lane[2 * j] + lane[2 * j + 1];
        }
    }
    const float sum = activate ? expert_relu2(lane[0]) : lane[0];
    const auto bits = std::bit_cast<std::uint32_t>(sum);
    return std::bit_cast<float>((bits + 0x7FFFU + (bits >> 16 & 1U)) & 0xFFFF0000U);
}

} // namespace

void cpu_tiles_scalar(const CpuRowsCall& call) {
    // cpu_rows_scalar's sums by column: lane j takes column j of every block whose input is not
    // zero, for all the rows of a tile.
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int c = 0; c < call.columns; ++c) {
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* block = call.weights + first * stride;
            float sums[kDownTile][32] = {};
            for (int at = 0; at < call.k; ++at) {
                if (at != 0 && at % 32 == 0) { block += kDownTile * kMxfp4Block; }
                const float x = call.x[c][at];
                if (x == 0) { continue; }
                const std::uint8_t* codes = block + kDownTile + at % 32 * (kDownTile / 2);
                for (int r = 0; r < kDownTile; ++r) {
                    const unsigned byte = codes[r / 8 * 4 + r % 4];
                    const unsigned code = r & 4 ? byte >> 4 : byte & 15U;
                    float& sum          = sums[r][at % 32];
                    sum = std::fma(kValues[code] * block_scale(block[r]), x, sum);
                }
            }
            for (int r = 0; r < kDownTile; ++r) {
                call.out[c][first + r] = row_sum(sums[r], call.activate);
            }
        }
    }
}

void cpu_rows_scalar(const CpuRowsCall& call) {
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int c = 0; c < call.columns; ++c) {
        for (int r = call.begin; r < call.end; ++r) {
            const std::uint8_t* w = call.weights + r * stride;
            float lane[32]        = {};
            for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
                const float scale = block_scale(w[0]);
                for (int j = 0; j < 32; ++j) {
                    const unsigned code = unsigned(w[1 + j % 16]) >> (j / 16 * 4) & 15U;
                    lane[j] = std::fma(kValues[code] * scale, call.x[c][at + j], lane[j]);
                }
            }
            call.out[c][r] = row_sum(lane, call.activate);
        }
    }
}

CpuExperts::CpuExperts(int latent, int width, int routes, bool tiled, std::vector<Formats> formats,
                       ops::GgufCpuBackend backend)
    : latent_(latent), width_(width), routes_(routes), backend_(chosen(backend)),
      blocks_backend_(ops::gguf_cpu_backend_selected(backend)), tiled_(tiled),
      formats_(std::move(formats)) {}

bool CpuExperts::blocks(std::size_t layer) const {
    return layer < formats_.size() &&
           (formats_[layer].up != QType::GGUF_MXFP4 || formats_[layer].down != QType::GGUF_MXFP4);
}

bool CpuExperts::supports(std::size_t layer) const {
    return !blocks(layer) || (ops::gguf_cpu_supported(formats_[layer].up) &&
                              ops::gguf_cpu_supported(formats_[layer].down));
}

ExpertCpuProducts::Done CpuExperts::compute_blocks(const Work& work) {
    using Clock          = std::chrono::steady_clock;
    const auto started   = Clock::now();
    const Formats format = formats_[work.layer];
    const int pairs = int(work.ids.size()), latent = latent_, width = width_;
    const auto* values   = reinterpret_cast<const std::uint16_t*>(work.inputs);
    const auto row_bytes = [](QType type, int k) {
        const auto shape = gguf_block_shape(type);
        return std::int64_t(k) / shape.elements * shape.bytes;
    };
    const std::size_t count = work.experts.size();
    if (jobs_.size() < count) { jobs_.resize(count); }
    std::vector<RowPart> parts;
    for (std::size_t i = 0; i < count; ++i) {
        Job& job = jobs_[i];
        if (work.blobs[i].size() < 2) {
            throw std::invalid_argument("Mistral 5 CPU experts: an expert without its blobs");
        }
        job.up   = reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]);
        job.down = reinterpret_cast<const std::uint8_t*>(work.blobs[i][1]);
        job.pairs.clear();
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] == work.experts[i]) { job.pairs.push_back(p); }
        }
        const int columns = int(job.pairs.size());
        job.input.fit(columns, latent);
        job.middle.fit(columns, width);
        job.input.reset(format.up, columns);
        for (int c = 0; c < columns; ++c) {
            job.input.quantize_bf16(c, values + std::size_t(job.pairs[c] / routes_) * latent, 0,
                                    job.input.groups());
        }
        job.middle.reset(format.down, columns);
        job.rows.resize(std::size_t(columns) * std::max(width, latent));
        job.activated.resize(std::size_t(columns) * width);
        parts.push_back({width, ExpertSplit::cpu_work(1.0, columns)});
    }
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    // Quanta of 32 rows: the middles' quantization groups lie in one task.
    auto tasks = row_tasks(parts, threads, 32);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs_[task.part];
        const ops::GgufCpuMatrix w{format.up, job.up, row_bytes(format.up, latent), width, latent};
        ops::gguf_cpu_rows(w, job.input, task.begin, task.end, job.rows.data(), std::size_t(width),
                           blocks_backend_);
        for (std::size_t c = 0; c < job.pairs.size(); ++c) {
            const float* row = job.rows.data() + c * width;
            auto* out        = job.activated.data() + c * width;
            for (int r = task.begin; r < task.end; ++r) {
                out[r] = std::uint16_t(
                    std::bit_cast<std::uint32_t>(bf16_value(expert_relu2(row[r]))) >> 16);
            }
            job.middle.quantize_bf16(int(c), out, task.begin / 32, task.end / 32);
        }
    });
    parts.clear();
    for (std::size_t i = 0; i < count; ++i) {
        parts.push_back({latent, ExpertSplit::cpu_work(1.0, int(jobs_[i].pairs.size()))});
    }
    tasks = row_tasks(parts, threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs_[task.part];
        const ops::GgufCpuMatrix w{format.down, job.down, row_bytes(format.down, width), latent,
                                   width};
        ops::gguf_cpu_rows(w, job.middle, task.begin, task.end, job.rows.data(),
                           std::size_t(latent), blocks_backend_);
        for (std::size_t c = 0; c < job.pairs.size(); ++c) {
            const float* row = job.rows.data() + c * latent;
            auto* out        = reinterpret_cast<std::uint16_t*>(work.products) +
                               std::size_t(job.pairs[c]) * latent;
            for (int r = task.begin; r < task.end; ++r) {
                out[r] = std::uint16_t(std::bit_cast<std::uint32_t>(bf16_value(row[r])) >> 16);
            }
        }
    });
    const auto done = work.pool ? work.pool->finished() : Clock::now();
    return {product_bytes(latent, pairs / routes_, routes_),
            std::chrono::duration<double, std::micro>(done - started).count()};
}

std::size_t CpuExperts::input_bytes(int latent, int tokens) {
    return std::size_t(tokens) * latent * 2;
}

std::size_t CpuExperts::product_bytes(int latent, int tokens, int routes) {
    return std::size_t(routes) * input_bytes(latent, tokens);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int pairs    = int(work.ids.size());
    if (pairs == 0 || pairs % routes_ != 0) {
        throw std::invalid_argument("Mistral 5 CPU experts: a call of whole tokens");
    }
    if (blocks(work.layer)) { return compute_blocks(work); }
    const int latent = latent_, width = width_;
    const auto* values = reinterpret_cast<const std::uint16_t*>(work.inputs);
    inputs_.resize(std::size_t(pairs / routes_) * latent);
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
        inputs_[i] = std::bit_cast<float>(std::uint32_t(values[i]) << 16);
    }
    groups_.clear();
    std::size_t columns = 0;
    for (std::size_t i = 0; i < work.experts.size(); ++i) {
        if (work.blobs[i].size() < 2) {
            throw std::invalid_argument("Mistral 5 CPU experts: an expert without its blobs");
        }
        bool open = false;
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != work.experts[i]) { continue; }
            if (!open || groups_.back().size == kCpuColumns) {
                groups_.push_back({reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]),
                                   reinterpret_cast<const std::uint8_t*>(work.blobs[i][1]),
                                   {},
                                   0,
                                   columns});
                open = true;
            }
            groups_.back().pairs[groups_.back().size++] = p;
            ++columns;
        }
    }
    middle_.resize(columns * width);
    rows_.resize(columns * latent);
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    const auto phase            = [&](bool up) {
        const int k = up ? latent : width, n = up ? width : latent;
        const bool in_tiles = !up && tiled_;
        const int quantum   = in_tiles ? kDownTile : kRowQuantum;
        const auto product = [&](const RowTask& task) {
            const Group& g      = groups_[task.part];
            CpuRowsCall call;
            call.weights  = up ? g.up : g.down;
            call.k        = k;
            call.begin    = task.begin;
            call.end      = task.end;
            call.columns  = g.size;
            call.activate = up;
            for (int c = 0; c < g.size; ++c) {
                call.x[c]   = up ? inputs_.data() + std::size_t(g.pairs[c] / routes_) * latent
                                            : middle_.data() + (g.at + c) * width;
                call.out[c] = (up ? middle_.data() : rows_.data()) + (g.at + c) * n;
            }
            if (in_tiles) {
                tiles(call, backend_);
            } else {
                rows(call, backend_);
            }
            if (up) { return; }
            for (int c = 0; c < g.size; ++c) {
                auto* to = reinterpret_cast<std::uint16_t*>(work.products) +
                           std::size_t(g.pairs[c]) * latent;
                for (int r = task.begin; r < task.end; ++r) {
                    to[r] = std::uint16_t(std::bit_cast<std::uint32_t>(call.out[c][r]) >> 16);
                }
            }
        };
        // At decode each selected expert costs the same. Divide all their rows together so
        // a worker can finish one expert and start the next in the same task.
        // On AVX-512, Flash's larger expert sets run faster with several tasks per worker.
        const bool large_flash = backend_ == ops::GgufCpuBackend::Avx512Vnni &&
                                 latent_ == 1536 && columns >= (threads == 12 ? 6 : 7);
        if (!large_flash && pairs == routes_ && columns == groups_.size() &&
            (threads == 12 || threads == 16)) {
            const std::size_t units = columns * (n / quantum);
            const auto tasks = std::min<std::size_t>(threads, units);
            run(work.pool, tasks, [&](std::size_t i) {
                auto at = (i * units / tasks) * quantum;
                const auto end = ((i + 1) * units / tasks) * quantum;
                while (at < end) {
                    const auto group = at / n;
                    const auto stop  = std::min(end, (group + 1) * n);
                    product({std::uint32_t(group), int(at % n), int(stop - group * n)});
                    at = stop;
                }
            });
            return;
        }
        std::vector<RowPart> parts;
        for (const Group& g : groups_) { parts.push_back({n, ExpertSplit::cpu_work(1.0, g.size)}); }
        const auto tasks = row_tasks(parts, threads, quantum);
        run(work.pool, tasks.size(), [&](std::size_t i) { product(tasks[i]); });
    };
    phase(true);
    phase(false);
    const auto done = work.pool ? work.pool->finished() : Clock::now();
    return {product_bytes(latent, pairs / routes_, routes_),
            std::chrono::duration<double, std::micro>(done - started).count()};
}

} // namespace ninfer::models::mistral5

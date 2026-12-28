#pragma once

// The schedules of drafter runtime calls (models/dspine/runtime.h) that the runtime_check.py beside
// each driver writes: little-endian 32-bit words. After what a driver reads for itself (its weights
// and the target's BF16 token rows and head, both [vocab, hidden]) stand each sequence's position
// count and FP32 features [positions, taps, hidden], then the calls, each a code and its operands:
//
//   1 store  seq first n tap bf16 column       tap `tap` of the sequence's positions
//                                              [first, first + n), as FP32 or as BF16 rows
//   2 commit lane position column count
//   3 rows   n column, then n x (lane position)  commit_rows
//   4 copy   from to                            copy_lane
//   5 save   lane position                      the lane's context-cache image to host memory
//   6 load   lane position                      the saved image into the lane
//   7 draft  b k, then b x (lane anchor position)
//   8 round  n, then n x (lane position column count)  commit_round
//   9 drawn  as draft, every other row drawing by Gumbel from its best candidate alone
//
// The output receives each draft or drawn call's drafts (I32 [b, k], row after row), then its
// confidences (FP32 [b, k]).

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "cuda_availability.h"
#include "models/dspine/runtime.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::test::drafter_schedule {

namespace dspine = ninfer::models::dspine;

class Input {
public:
    explicit Input(const char* path) : in_(path, std::ios::binary) {
        if (!in_) { throw std::runtime_error(std::string("cannot read ") + path); }
        in_.exceptions(std::ios::badbit | std::ios::failbit);
    }

    std::uint32_t word() {
        std::uint32_t value = 0;
        in_.read(reinterpret_cast<char*>(&value), sizeof(value));
        return value;
    }

    template <class T>
    std::vector<T> array(std::size_t count) {
        std::vector<T> values(count);
        in_.read(reinterpret_cast<char*>(values.data()),
                 static_cast<std::streamsize>(count * sizeof(T)));
        return values;
    }

    // A byte count, then text padded to whole words.
    std::string text() {
        const std::uint32_t bytes = word();
        const auto words          = array<std::uint32_t>((bytes + 3) / 4);
        return {reinterpret_cast<const char*>(words.data()), bytes};
    }

private:
    std::ifstream in_;
};

inline std::int32_t extent(std::uint64_t value) {
    if (value == 0 || value > 1U << 30U) {
        throw std::runtime_error("schedule: extent out of range");
    }
    return static_cast<std::int32_t>(value);
}

// The drafter's and the target's device weights, read in the schedule's order.
class Weights {
public:
    explicit Weights(Input& in) : in_(in) {}

    DeviceBuffer& read(std::uint64_t elements) {
        const auto host      = in_.array<std::uint16_t>(elements);
        DeviceBuffer& buffer = buffers_.emplace_back(elements * 2);
        buffer.copy_from_host(host.data(), elements * 2);
        return buffer;
    }

    Tensor vector(std::uint64_t n) { return Tensor(read(n).p, DType::BF16, {extent(n)}); }

    // FP32 values, the first extent the innermost.
    Tensor values(std::initializer_list<std::uint64_t> extents) {
        std::int32_t ne[3] = {1, 1, 1};
        std::size_t count = 1, axis = 0;
        for (const std::uint64_t n : extents) {
            ne[axis++] = extent(n);
            count *= n;
        }
        const auto host      = in_.array<float>(count);
        DeviceBuffer& buffer = buffers_.emplace_back(count * 4);
        buffer.copy_from_host(host.data(), count * 4);
        return Tensor(buffer.p, DType::FP32, {ne[0], ne[1], ne[2]});
    }

    // A row-major [rows, columns] table as a Tensor [columns, rows].
    Tensor table(std::uint64_t rows, std::uint64_t columns) {
        return Tensor(read(rows * columns).p, DType::BF16, {extent(columns), extent(rows)});
    }

    Weight matrix(std::uint64_t rows, std::uint64_t columns) {
        const DeviceBuffer& data = read(rows * columns);
        Weight weight{};
        weight.qtype           = QType::BF16;
        weight.layout          = QuantLayout::Contiguous;
        weight.payload         = data.p;
        weight.payload_bytes   = data.bytes;
        weight.qdata           = data.p;
        weight.ndim            = 2;
        weight.shape[0]        = extent(rows);
        weight.shape[1]        = extent(columns);
        weight.padded_shape[0] = extent(rows);
        weight.padded_shape[1] = extent(columns);
        weight.n               = extent(rows);
        weight.k               = extent(columns);
        return weight;
    }

    ops::SingleProjectionWeight projection(std::uint64_t rows, std::uint64_t columns) {
        return {matrix(rows, columns), ops::LinearPolicy::A16Only, {}};
    }

private:
    Input& in_;
    std::deque<DeviceBuffer> buffers_;
};

inline std::uint16_t to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16U) & 1U); // nearest, ties to even (finite inputs)
    return static_cast<std::uint16_t>(bits >> 16U);
}

inline dspine::RuntimeOptions read_options(Input& in) {
    dspine::RuntimeOptions options;
    options.sequences       = in.word();
    options.kept_states     = in.word();
    options.max_context     = in.word();
    options.draft_tokens    = in.word();
    options.draft_rows      = in.word();
    options.commit_rows     = in.word();
    options.feature_columns = in.word();
    options.piece_columns   = in.word();
    return options;
}

inline std::vector<std::vector<float>> read_features(Input& in, std::uint32_t sequences,
                                                     std::uint64_t taps, std::uint64_t h) {
    std::vector<std::vector<float>> features(sequences);
    for (auto& sequence : features) {
        sequence = in.array<float>(std::size_t(in.word()) * taps * h);
    }
    return features;
}

// A target that embeds by copying BF16 rows and projects by a BF16 linear head to `logits`; the
// options get the head's workspace.
inline dspine::Target make_target(const Weight& table, const Weight& head, std::uint32_t layers,
                                  std::uint32_t domain, DType logits,
                                  dspine::RuntimeOptions& options) {
    options.head_bytes = ops::linear_workspace_capacity_bytes(
        QType::BF16, head.n, head.k, ops::LinearPolicy::A16Only, 1,
        extent(std::uint64_t(options.draft_tokens) * options.draft_rows));
    return {.hidden = static_cast<std::uint32_t>(head.k),
            .vocab  = static_cast<std::uint32_t>(head.n),
            .layers = layers,
            .domain = static_cast<std::int32_t>(domain),
            .logits = logits,
            .embed  = [table](const Tensor& ids, Tensor& rows,
                              cudaStream_t s) { ops::embedding(ids, table, rows, s); },
            .head =
                [head](const Tensor& x, Tensor& scores, WorkspaceArena& work, cudaStream_t s) {
                    ops::linear(x, head, scores, ops::LinearPolicy::A16Only, work, s);
                }};
}

// Runs the schedule's calls; returns their number.
inline std::uint32_t run_calls(Input& in, dspine::Runtime& runtime,
                               const std::vector<std::vector<float>>& features, std::uint64_t taps,
                               std::uint64_t h, const char* output_path, cudaStream_t stream) {
    std::ofstream out(output_path, std::ios::binary);
    if (!out) { throw std::runtime_error(std::string("cannot write ") + output_path); }
    out.exceptions(std::ios::badbit | std::ios::failbit);
    std::unique_ptr<PinnedHostBuffer> image;
    std::uint64_t image_size  = 0;
    const std::uint32_t calls = in.word();
    for (std::uint32_t call = 0; call < calls; ++call) {
        const std::uint32_t code = in.word();
        switch (code) {
        case 1: {
            const std::uint32_t seq = in.word(), first = in.word(), n = in.word();
            const std::uint32_t tap = in.word(), as_bf16 = in.word(), column = in.word();
            const auto& source = features.at(seq);
            if ((std::size_t(first) + n) * taps * h > source.size() || tap >= taps) {
                throw std::runtime_error("schedule: a store outside the sequence's features");
            }
            std::vector<float> rows(std::size_t(n) * h);
            for (std::uint32_t p = 0; p < n; ++p) {
                std::memcpy(rows.data() + std::size_t(p) * h,
                            source.data() + ((std::size_t(first) + p) * taps + tap) * h,
                            std::size_t(h) * sizeof(float));
            }
            DeviceBuffer staged(rows.size() * (as_bf16 != 0 ? 2 : 4));
            if (as_bf16 != 0) {
                std::vector<std::uint16_t> half(rows.size());
                for (std::size_t i = 0; i < rows.size(); ++i) { half[i] = to_bf16(rows[i]); }
                staged.copy_from_host(half.data(), half.size() * 2);
            } else {
                staged.copy_from_host(rows.data(), rows.size() * 4);
            }
            const Tensor tensor(staged.p, as_bf16 != 0 ? DType::BF16 : DType::FP32,
                                {extent(h), extent(n)});
            runtime.store_tap(tap, tensor, column, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream)); // before `staged` is freed
            break;
        }
        case 2: {
            const std::uint32_t lane = in.word(), position = in.word(), column = in.word();
            runtime.commit(lane, position, column, in.word(), stream);
            break;
        }
        case 3: {
            const std::uint32_t n = in.word(), column = in.word();
            std::vector<std::int32_t> lanes(n), positions(n);
            for (std::uint32_t i = 0; i < n; ++i) {
                lanes[i]     = static_cast<std::int32_t>(in.word());
                positions[i] = static_cast<std::int32_t>(in.word());
            }
            DeviceBuffer d_lanes(std::size_t(n) * 4), d_positions(std::size_t(n) * 4);
            d_lanes.copy_from_host(lanes.data(), lanes.size() * 4);
            d_positions.copy_from_host(positions.data(), positions.size() * 4);
            runtime.commit_rows(Tensor(d_lanes.p, DType::I32, {extent(n)}),
                                Tensor(d_positions.p, DType::I32, {extent(n)}), column, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream)); // before the operands are freed
            break;
        }
        case 4: {
            const std::uint32_t from = in.word();
            runtime.copy_lane(from, in.word(), stream);
            break;
        }
        case 5:
        case 6: {
            const bool save          = code == 5;
            const std::uint32_t lane = in.word(), position = in.word();
            const std::uint64_t bytes = runtime.image_bytes(position);
            if (save) {
                image      = std::make_unique<PinnedHostBuffer>(bytes);
                image_size = bytes;
            } else if (image == nullptr || bytes != image_size) {
                throw std::runtime_error("schedule: a load without a saved image of its size");
            }
            auto* host          = static_cast<std::uint8_t*>(image->data());
            std::uint64_t moved = 0;
            runtime.copy_image(lane, position, [&](auto* region, std::size_t size) {
                if (moved + size > image_size) {
                    throw std::runtime_error("image regions exceed image_bytes()");
                }
                if (save) {
                    CUDA_CHECK(cudaMemcpyAsync(host + moved, region, size, cudaMemcpyDeviceToHost,
                                               stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(region, host + moved, size, cudaMemcpyHostToDevice,
                                               stream));
                }
                moved += size;
            });
            if (moved != image_size) {
                throw std::runtime_error("image regions fall short of image_bytes()");
            }
            break;
        }
        case 7:
        case 9: {
            const std::uint32_t b = in.word(), k = in.word();
            std::vector<std::uint32_t> lanes(b), positions(b);
            std::vector<std::int32_t> anchors(b);
            for (std::uint32_t j = 0; j < b; ++j) {
                lanes[j]     = in.word();
                anchors[j]   = static_cast<std::int32_t>(in.word());
                positions[j] = in.word();
            }
            std::vector<std::int32_t> drafts(std::size_t(b) * k);
            std::vector<float> confidence(std::size_t(b) * k);
            std::vector<ops::SamplingConfig> samplers(code == 9 ? b : 0);
            for (std::uint32_t j = 0; j < samplers.size(); ++j) {
                samplers[j].temperature = j % 2 == 0 ? 1.0F : 0.0F;
                samplers[j].top_k       = 1;
                samplers[j].draw        = ops::kSampleDrawGumbel;
            }
            runtime.draft(lanes, anchors, positions, k, drafts, confidence, stream, samplers);
            out.write(reinterpret_cast<const char*>(drafts.data()),
                      static_cast<std::streamsize>(drafts.size() * 4));
            out.write(reinterpret_cast<const char*>(confidence.data()),
                      static_cast<std::streamsize>(confidence.size() * 4));
            break;
        }
        case 8: {
            std::vector<dspine::Runtime::Kept> rows(in.word());
            for (auto& row : rows) {
                row.lane     = in.word();
                row.position = in.word();
                row.column   = in.word();
                row.count    = in.word();
            }
            runtime.commit_round(rows, stream);
            break;
        }
        default:
            throw std::runtime_error("schedule: unknown call");
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return calls;
}

// The driver's main: --check-cuda exits 77 without a device; other arguments, `expected` of them,
// go to `run`.
template <class Run>
int drafter_main(int argc, char** argv, int expected, const char* usage, Run&& run) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--check-cuda") {
            int count           = 0;
            const cudaError_t e = cudaGetDeviceCount(&count);
            if (e == cudaSuccess) { return count == 0 ? 77 : 0; }
            if (cuda_unavailable(e)) { return 77; }
            std::cerr << "FAIL: cudaGetDeviceCount: " << cudaGetErrorString(e) << '\n';
            return 1;
        }
        if (argc != expected + 1) {
            std::cerr << "usage: " << usage << '\n';
            return 2;
        }
        return run();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

} // namespace ninfer::test::drafter_schedule

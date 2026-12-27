#include "models/mistral5/verify_head.h"
#include "ops/coded_bf16.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer {
void cuda_check(cudaError_t error, const char* expression, const char* file, int line) {
    if (error == cudaSuccess) { return; }
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expression +
                             ": " + cudaGetErrorString(error));
}
} // namespace ninfer

namespace ninfer::models::mistral5::kernels {
namespace {
// Match the production project() contract: the descriptor is copied by value into the kernel
// parameter. Passing a host Projection* here would dereference host memory on the device.
__global__ void oracle_project_kernel(Projection part, const B* x, int cols, int n) {
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int column = static_cast<int>(blockIdx.y);
    if (row >= part.rows || column >= n) { return; }
    const auto* weights = static_cast<const B*>(part.weights.data);
    float sum = 0.0F;
    for (int k = 0; k < cols; ++k) {
        sum += __bfloat162float(weights[std::int64_t(row) * cols + k]) *
               __bfloat162float(x[std::int64_t(column) * cols + k]);
    }
    if (part.fp32) {
        static_cast<float*>(part.out)[std::int64_t(column) * part.rows + row] = sum;
    } else {
        static_cast<B*>(part.out)[std::int64_t(column) * part.rows + row] =
            __float2bfloat16_rn(sum);
    }
}
} // namespace

// The test supplies a small, independent plain-BF16 projection. The production module is tested
// without pulling in the engine's full projection and cuBLAS dependency graph.
void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    for (int i = 0; i < count; ++i) {
        const dim3 grid((list[i].rows + 255) / 256, static_cast<unsigned>(n));
        oracle_project_kernel<<<grid, 256, 0, stream>>>(list[i], x, cols, n);
        ninfer::cuda_check(cudaGetLastError(), "oracle projection", __FILE__, __LINE__);
    }
}
} // namespace ninfer::models::mistral5::kernels

namespace {
using namespace ninfer::models::mistral5;
using namespace ninfer::models::mistral5::kernels;

void check(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Buffer {
    void* p = nullptr;
    std::size_t bytes = 0;
    Buffer() = default;
    explicit Buffer(std::size_t size) : bytes(size) { ninfer::cuda_check(cudaMalloc(&p, size), "cudaMalloc", __FILE__, __LINE__); }
    ~Buffer() { if (p) { (void)cudaFree(p); } }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const void* source) {
        ninfer::cuda_check(cudaMemcpy(p, source, bytes, cudaMemcpyHostToDevice), "upload", __FILE__, __LINE__);
    }
    void download(void* destination) {
        ninfer::cuda_check(cudaMemcpy(destination, p, bytes, cudaMemcpyDeviceToHost), "download", __FILE__, __LINE__);
    }
};

std::vector<B> words_for(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % 256 != 0) {
        throw std::invalid_argument("test fixture requires whole 256-value C12 blocks");
    }
    std::vector<B> words(std::size_t(rows) * cols);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            float value = ((row * 13 + col * 7) % 9 - 4) * 0.25F;
            // C12 permits at most seven exceptions below a block's base. Keep the other rows
            // free of zeros; the first row below supplies an entirely zero, valid C12 block.
            if (value == 0.0F && row != 0) { value = 0.25F; }
            words[std::int64_t(row) * cols + col] = __float2bfloat16_rn(value);
        }
    }
    std::fill_n(words.begin(), cols, B(0.0F));
    return words;
}

std::vector<B> hidden_for(int columns, int cols) {
    std::vector<B> hidden(std::size_t(columns) * cols);
    for (int column = 0; column < columns; ++column) {
        for (int col = 0; col < cols; ++col) {
            hidden[std::int64_t(column) * cols + col] = __float2bfloat16_rn(float((col * 5 + column * 3) % 5));
        }
    }
    return hidden;
}

float represented_scale(float most) {
    return __half2float(__float2half_rn(std::min(most, 65504.0F)));
}

int reference_code(float value, float scale) {
    if (scale == 0.0F || value == 0.0F || std::fabs(value) < scale * 0.5F) { return 0; }
    return value < 0.0F ? -1 : 1;
}

struct Reference {
    std::vector<float> approximate, exact;
    std::vector<B> logits;
};

Reference reference(const std::vector<B>& words, const std::vector<B>& hidden, int rows, int cols,
                    int columns) {
    Reference out;
    out.approximate.assign(std::size_t(rows) * columns, 0.0F);
    out.exact.assign(std::size_t(rows) * columns, 0.0F);
    for (int column = 0; column < columns; ++column) {
        for (int row = 0; row < rows; ++row) {
            float approximate = 0.0F, exact = 0.0F;
            for (int group = 0; group < cols / 128; ++group) {
                float most = 0.0F;
                for (int j = 0; j < 128; ++j) {
                    most = std::max(most, std::fabs(float(words[std::int64_t(row) * cols + group * 128 + j])));
                }
                const float scale = represented_scale(most);
                float approximate_group = 0.0F, exact_group = 0.0F;
                for (int j = 0; j < 128; ++j) {
                    const int at = group * 128 + j;
                    const float weight = float(words[std::int64_t(row) * cols + at]);
                    const float input = float(hidden[std::int64_t(column) * cols + at]);
                    approximate_group += reference_code(weight, scale) * input;
                    exact_group += weight * input;
                }
                approximate += scale * approximate_group;
                exact += exact_group;
            }
            out.approximate[std::int64_t(column) * rows + row] = approximate;
            out.exact[std::int64_t(column) * rows + row] = exact;
        }
    }
    out.logits.resize(std::size_t(rows) * columns);
    for (int column = 0; column < columns; ++column) {
        std::vector<std::pair<float, int>> candidates;
        for (int row = 0; row < rows; ++row) {
            const float score = out.approximate[std::int64_t(column) * rows + row];
            if (score == score) { candidates.emplace_back(score, row); }
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        if (candidates.size() > fused_verify_candidates) { candidates.resize(fused_verify_candidates); }
        for (int row = 0; row < rows; ++row) {
            out.logits[std::int64_t(column) * rows + row] =
                __float2bfloat16_rn(out.approximate[std::int64_t(column) * rows + row]);
        }
        for (const auto& [score, id] : candidates) {
            out.logits[std::int64_t(column) * rows + id] =
                __float2bfloat16_rn(out.exact[std::int64_t(column) * rows + id]);
        }
    }
    return out;
}

std::uint8_t mxfp8_code(float value) {
    const std::uint8_t sign = value < 0.0F ? 0x80 : 0;
    const float magnitude = std::fabs(value);
    if (magnitude == 0.0F) { return 0; }
    if (magnitude == 1.0F) { return sign | 0x38; }
    if (magnitude == 0.75F) { return sign | 0x34; }
    if (magnitude == 0.5F) { return sign | 0x30; }
    if (magnitude == 0.25F) { return sign | 0x28; }
    throw std::runtime_error("test value is not exactly representable in the MXFP8 oracle");
}

void run_case(const std::vector<B>& words, const std::vector<B>& hidden, int rows, int cols,
              int columns, int form, const Reference& expected) {
    if (form < 0 || form > 2) { throw std::invalid_argument("unsupported verify head test form"); }
    const std::size_t values = std::size_t(rows) * cols;
    Buffer plain(values * sizeof(B));
    plain.upload(words.data());
    std::unique_ptr<Buffer> encoded, mxfp8;
    Matrix matrix{plain.p, false, std::int64_t(values), nullptr};
    if (form == 1) {
        std::vector<std::uint16_t> bits(values);
        std::memcpy(bits.data(), words.data(), values * sizeof(B));
        const auto bytes = ninfer::test::encode_coded_bf16(bits, 256);
        encoded = std::make_unique<Buffer>(bytes.size());
        encoded->upload(bytes.data());
        matrix = Matrix{encoded->p, true, std::int64_t(values), nullptr};
    } else if (form == 2) {
        std::vector<std::uint8_t> bytes(values + values / 32);
        for (std::size_t i = 0; i < values; ++i) { bytes[i] = mxfp8_code(float(words[i])); }
        for (std::size_t i = 0; i < values / 32; ++i) { bytes[values + i] = 127; }
        mxfp8 = std::make_unique<Buffer>(bytes.size());
        mxfp8->upload(bytes.data());
        matrix = Matrix{mxfp8->p, false, std::int64_t(values), static_cast<std::uint8_t*>(mxfp8->p) + values};
    }

    Buffer word_device(values * sizeof(B)), codes(values / 4), scales(values / 128 * sizeof(std::uint16_t));
    Buffer exact_rows(std::size_t(columns) * fused_verify_candidates * cols * sizeof(B));
    Buffer ids(std::size_t(columns) * fused_verify_candidates * sizeof(std::int32_t));
    Buffer scores(std::size_t(columns) * fused_verify_candidates * sizeof(B));
    Buffer hidden_device(hidden.size() * sizeof(B)),
        logits(std::size_t(rows) * columns * sizeof(B));
    word_device.upload(words.data());
    hidden_device.upload(hidden.data());
    quantize_t2(static_cast<const B*>(word_device.p), rows, cols,
                static_cast<std::uint8_t*>(codes.p), static_cast<std::uint16_t*>(scales.p), nullptr);
    const FusedVerifyWorkspace work{
        .codes = static_cast<const std::uint8_t*>(codes.p),
        .scales = static_cast<const std::uint16_t*>(scales.p),
        .exact_rows = static_cast<B*>(exact_rows.p),
        .candidate_ids = static_cast<std::int32_t*>(ids.p),
        .candidate_scores = static_cast<B*>(scores.p),
        .capacity = columns,
    };
    fused_verify(matrix, rows, cols, static_cast<const B*>(hidden_device.p), columns, work,
                 static_cast<B*>(logits.p), nullptr);
    ninfer::cuda_check(cudaDeviceSynchronize(), "fused verify synchronization", __FILE__, __LINE__);
    std::vector<B> actual(logits.bytes / sizeof(B));
    logits.download(actual.data());
    if (std::memcmp(actual.data(), expected.logits.data(), logits.bytes) != 0) {
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (std::memcmp(&actual[i], &expected.logits[i], sizeof(B)) != 0) {
                throw std::runtime_error("fused verify mismatch at " + std::to_string(i) + " form " +
                                         std::to_string(form));
            }
        }
    }
}

void selection_case() {
    constexpr int rows = 128;
    std::vector<B> logits(rows, B(0.0F));
    logits[5] = __float2bfloat16_rn(NAN);
    logits[7] = __float2bfloat16_rn(INFINITY);
    logits[9] = __float2bfloat16_rn(-INFINITY);
    logits[10] = logits[11] = B(1.0F);
    logits[12] = B(0.5F);
    Buffer device(rows * sizeof(B)), ids(fused_verify_candidates * sizeof(std::int32_t));
    device.upload(logits.data());
    select_verify_candidates(static_cast<const B*>(device.p), rows, 1,
                             static_cast<std::int32_t*>(ids.p), nullptr);
    ninfer::cuda_check(cudaDeviceSynchronize(), "selection synchronization", __FILE__, __LINE__);
    std::vector<std::int32_t> actual(fused_verify_candidates);
    ids.download(actual.data());
    std::vector<std::pair<float, int>> expected;
    for (int row = 0; row < rows; ++row) {
        const float value = float(logits[row]);
        if (value == value) { expected.emplace_back(value, row); }
    }
    std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    expected.resize(fused_verify_candidates);
    for (int i = 0; i < fused_verify_candidates; ++i) {
        check(actual[i] == expected[i].second, "candidate order, NaN or tie handling");
    }
}

void invalid_case(const std::vector<B>& words, const std::vector<B>& hidden,
                  const Reference& expected) {
    constexpr int rows = 128, cols = 256, columns = 2;
    const std::size_t values = std::size_t(rows) * cols;
    Buffer plain(values * sizeof(B)), codes(values / 4), scales(values / 128 * sizeof(std::uint16_t));
    Buffer rows_device(std::size_t(columns) * fused_verify_candidates * cols * sizeof(B));
    Buffer ids(std::size_t(columns) * fused_verify_candidates * sizeof(std::int32_t));
    Buffer scores(std::size_t(columns) * fused_verify_candidates * sizeof(B));
    Buffer hidden_device(hidden.size() * sizeof(B)), logits(std::size_t(rows) * columns * sizeof(B));
    plain.upload(words.data());
    hidden_device.upload(hidden.data());
    const Matrix matrix{plain.p, false, std::int64_t(values), nullptr};
    const FusedVerifyWorkspace work{
        .codes = static_cast<const std::uint8_t*>(codes.p),
        .scales = static_cast<const std::uint16_t*>(scales.p),
        .exact_rows = static_cast<B*>(rows_device.p),
        .candidate_ids = static_cast<std::int32_t*>(ids.p),
        .candidate_scores = static_cast<B*>(scores.p),
        .capacity = columns,
    };
    bool refused = false;
    try {
        fused_verify(matrix, rows, cols, static_cast<const B*>(hidden_device.p), columns + 1, work,
                     static_cast<B*>(logits.p), nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "column capacity was not refused");
    refused = false;
    try {
        const Matrix ambiguous{plain.p, true, std::int64_t(values), plain.p};
        fused_verify(ambiguous, rows, cols, static_cast<const B*>(hidden_device.p), columns, work,
                     static_cast<B*>(logits.p), nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "ambiguous encoded head was not refused");
    refused = false;
    try {
        quantize_t2(static_cast<const B*>(plain.p), rows, 100,
                    static_cast<std::uint8_t*>(codes.p), static_cast<std::uint16_t*>(scales.p), nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "invalid T2 width was not refused");
    refused = false;
    try {
        run_case(words, hidden, rows, cols, columns, 3, expected);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "unsupported head form was not refused");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--host-only") {
            check(fused_verify_sampling(0.0F, 64), "greedy sampling was refused");
            check(fused_verify_sampling(1.0F, 0), "capped top_k was refused");
            check(!fused_verify_sampling(1.0F, 65), "top_k above the cap was accepted");
            check(!fused_verify_sampling(1.0F, -1), "negative top_k was accepted");
            constexpr int rows = 128, cols = 256, columns = 2;
            const auto words = words_for(rows, cols);
            const auto hidden = hidden_for(columns, cols);
            const auto expected = reference(words, hidden, rows, cols, columns);
            std::vector<std::uint16_t> bits(words.size());
            std::memcpy(bits.data(), words.data(), words.size() * sizeof(B));
            (void)ninfer::test::encode_coded_bf16(bits, 256);
            check(expected.logits.size() == std::size_t(rows) * columns,
                  "host reference output shape");
            check(expected.approximate[0] == 0.0F, "zero T2 group in host reference");
            std::puts("PASS Mistral 5 fused verify head host reference");
            return 0;
        }
        check(fused_verify_sampling(0.0F, 64), "greedy sampling was refused");
        check(fused_verify_sampling(1.0F, 0), "capped top_k was refused");
        check(!fused_verify_sampling(1.0F, 65), "top_k above the cap was accepted");
        check(!fused_verify_sampling(1.0F, -1), "negative top_k was accepted");
        constexpr int rows = 128, cols = 256, columns = 2;
        const auto words = words_for(rows, cols);
        const auto hidden = hidden_for(columns, cols);
        const auto expected = reference(words, hidden, rows, cols, columns);
        for (int form = 0; form < 3; ++form) { run_case(words, hidden, rows, cols, columns, form, expected); }
        selection_case();
        invalid_case(words, hidden, expected);
        std::puts("PASS Mistral 5 fused verify head");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL Mistral 5 fused verify head: %s\n", error.what());
        return 1;
    }
}

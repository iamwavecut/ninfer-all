// Two threads with streams of their own on one device, as two Engines or two ranks of one card run.
//
// They share the device's cuBLAS handle, and a handle has one stream. A thread that set its stream
// and then launched could have the other one's stream under its product. Here one thread rewrites
// its input behind a long fill and multiplies it, while the other opens calls on an idle stream
// without a pause: a product that slips onto that stream runs at once and reads the input of the
// round before, as 918 of 2,000 did on an RTX 3090 without the lock.
//
// And BF16 rows out of a product are its FP32 sums rounded once, however cuBLAS divides the work.

#include "core/device_buffer.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ops/common/cublas_call.h"
#include "ops/common/device_tier.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::test;

class Stream {
public:
    Stream() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
    }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

int fail(const std::string& what) {
    std::cerr << "FAIL: " << what << '\n';
    return 1;
}

// A call keeps the handle on its stream until it ends, and leaves none of its modes to the next.
int exclusive_call() {
    const Stream mine, other;
    int failures = 0;
    std::atomic<bool> taken{false};
    std::thread second;
    {
        const ops::detail::CublasCall call(
            mine, {.scalars = CUBLAS_POINTER_MODE_DEVICE, .math = CUBLAS_PEDANTIC_MATH});
        second = std::thread([&] {
            const ops::detail::CublasCall late(other);
            taken = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (taken) { failures += fail("a second call took the handle under the first one"); }
        cudaStream_t stream = nullptr;
        cublasGetStream(call.handle(), &stream);
        if (stream != mine) { failures += fail("the handle left the call's stream"); }
    }
    second.join();
    const ops::detail::CublasCall call(mine);
    cublasPointerMode_t scalars = CUBLAS_POINTER_MODE_DEVICE;
    cublasMath_t math           = CUBLAS_PEDANTIC_MATH;
    cublasGetPointerMode(call.handle(), &scalars);
    cublasGetMathMode(call.handle(), &math);
    if (scalars != CUBLAS_POINTER_MODE_HOST || math != ops::detail::kFullSums) {
        failures += fail("a call left its modes to the next one");
    }
    return failures;
}

constexpr int kRounds = 400;

// The rounds whose product was not that of the input written just before it.
int multiply_behind_fills() {
    constexpr std::int32_t rows = 256, inputs = 1024, tokens = 128; // a width that takes cuBLAS
    const Stream stream;
    direct_bf16_weight::HostWeight ones;
    ones.n = rows;
    ones.k = inputs;
    ones.bits.assign(std::size_t(rows) * inputs, f32_to_bf16(1.0F));
    const direct_bf16_weight::DeviceWeight weight(std::move(ones));
    const std::size_t count = std::size_t(inputs) * tokens;
    std::array<DeviceBuffer, 2> values{DeviceBuffer(count * 2), DeviceBuffer(count * 2)};
    for (int i = 0; i < 2; ++i) {
        const std::vector<std::uint16_t> bits(count, f32_to_bf16(float(i + 1)));
        values[i].copy_from_host(bits.data(), count * 2);
    }
    std::vector<float> got(std::size_t(rows) * tokens);
    DeviceBuffer x(count * 2), y(got.size() * sizeof(float)), work(std::size_t(64) << 20);
    x.fill(0);
    const Tensor input(x.p, DType::BF16, {inputs, tokens});
    Tensor output(y.p, DType::FP32, {rows, tokens});
    int wrong = 0;
    for (int round = 0; round < kRounds; ++round) {
        const int which = round % 2;
        cuda_check(cudaMemsetAsync(work.p, round & 0xff, work.bytes, stream), "work");
        cuda_check(cudaMemcpyAsync(x.p, values[which].p, x.bytes, cudaMemcpyDeviceToDevice, stream),
                   "input");
        ops::linear(input, weight.view(), output, stream);
        cuda_check(cudaDeviceSynchronize(), "product");
        y.copy_to_host(got.data(), y.bytes);
        const float expected = float(inputs * (which + 1));
        wrong += std::any_of(got.begin(), got.end(), [&](float v) { return v != expected; });
    }
    return wrong;
}

int concurrent_products() {
    std::atomic<bool> stop{false};
    std::string error;
    std::thread other([&] {
        try {
            const Stream stream;
            while (!stop) { const ops::detail::CublasCall call(stream); }
        } catch (const std::exception& e) { error = e.what(); }
    });
    int wrong = 0;
    try {
        wrong = multiply_behind_fills();
    } catch (...) {
        stop = true;
        other.join();
        throw;
    }
    stop = true;
    other.join();
    if (!error.empty()) { return fail(error); }
    if (wrong == 0) { return 0; }
    return fail(std::to_string(wrong) + " of " + std::to_string(kRounds) +
                " products read the input of the round before");
}

// Whole numbers, whose sums FP32 holds exactly in any order: each value out is the exact sum's
// nearest BF16 value. cuBLAS splits both shapes over their inputs on an RTX 4090.
int rounded_once() {
    if (ops::current_device_pre_turing() || ops::current_device_turing()) { return 0; }
    const Stream stream;
    int failures = 0;
    for (const auto [rows, tokens, inputs] :
         {std::array{128, 150, 640}, std::array{1024, 150, 2048}}) {
        const auto whole = [](std::size_t count, unsigned seed) {
            std::vector<int> values(count);
            for (int& v : values) {
                seed = seed * 1664525U + 1013904223U;
                v    = int(seed >> 27) - 16;
            }
            return values;
        };
        const auto weights = whole(std::size_t(rows) * inputs, 7);
        const auto values  = whole(std::size_t(tokens) * inputs, 11);
        const auto upload  = [](const std::vector<int>& from) {
            std::vector<std::uint16_t> bits(from.size());
            std::ranges::transform(from, bits.begin(), [](int v) { return f32_to_bf16(float(v)); });
            DeviceBuffer to(bits.size() * 2);
            to.copy_from_host(bits.data(), to.bytes);
            return to;
        };
        const DeviceBuffer w = upload(weights), x = upload(values);
        std::vector<std::uint16_t> got(std::size_t(rows) * tokens);
        DeviceBuffer y(got.size() * 2);
        const float one = 1.0F, zero = 0.0F;
        {
            const ops::detail::CublasCall call(stream);
            const auto status =
                cublasGemmEx(call.handle(), CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, inputs, &one,
                             w.p, CUDA_R_16BF, inputs, x.p, CUDA_R_16BF, inputs, &zero, y.p,
                             CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS) { return fail("a product with BF16 rows out"); }
        }
        cuda_check(cudaStreamSynchronize(stream), "product");
        y.copy_to_host(got.data(), y.bytes);
        std::size_t wrong = 0;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < rows; ++r) {
                const int* a  = weights.data() + std::size_t(r) * inputs;
                const int* b  = values.data() + std::size_t(t) * inputs;
                const int sum = std::inner_product(a, a + inputs, b, 0);
                wrong += bf16_to_f32(got[std::size_t(t) * rows + r]) !=
                         bf16_to_f32(f32_to_bf16(float(sum)));
            }
        }
        if (wrong != 0) {
            failures += fail(std::to_string(wrong) + " of " + std::to_string(got.size()) +
                             " values of a product are not its sum rounded once");
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = concurrent_products() + exclusive_call() + rounded_once();
        if (failures == 0) { std::cout << "cuBLAS calls: OK\n"; }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

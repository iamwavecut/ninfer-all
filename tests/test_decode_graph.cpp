#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/work_observer.h"
#include "core/replay_observation.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <exception>
#include <iostream>

namespace {

using ninfer::test::cuda_unavailable;

int expect_value(void* device, std::uint32_t expected, const char* label) {
    std::uint32_t actual  = 0;
    const cudaError_t err = cudaMemcpy(&actual, device, sizeof(actual), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << label << " copy failed: " << cudaGetErrorString(err) << '\n';
        return 1;
    }
    if (actual == expected) { return 0; }
    std::cerr << label << " expected 0x" << std::hex << expected << ", got 0x" << actual << std::dec
              << '\n';
    return 1;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }

    try {
        ninfer::DeviceContext device(0);
        ninfer::DeviceArena storage(sizeof(std::uint32_t));
        CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x33, sizeof(std::uint32_t), device.stream));
        device.synchronize();

        struct Observer final : ninfer::WorkObserver {
            unsigned calls[3]{};
            int select(ninfer::WorkShape shape, unsigned count) noexcept override {
                if (count && !ninfer::observing_replay) { calls[0]++; }
                calls[shape.width] += count;
                return -1;
            }
        } observer;
        ninfer::WorkScope scope(&observer);
        ninfer::DecodeGraphDefinition first;
        first.capture(device.stream, [&] {
            ninfer::WorkObserver::choose({12, 4096, 2048, 1, false});
            ninfer::WorkObserver::choose({12, 4096, 2048, 1, false});
            CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x11, sizeof(std::uint32_t), device.stream));
        });
        ninfer::DecodeGraphDefinition second;
        second.capture(device.stream, [&] {
            ninfer::WorkObserver::choose({12, 4096, 2048, 2, false});
            CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x22, sizeof(std::uint32_t), device.stream));
        });

        int failures = 0;
        ninfer::DecodeGraphExecutable executable;
        try {
            ninfer::DecodeGraphDefinition empty;
            (void)executable.install(empty, true);
            std::cerr << "auto swallowed an invalid graph\n";
            return 1;
        } catch (const std::logic_error&) {}
        // A failed conditional body must leave the stream usable and discard the old binding.
        if (!executable.install(first, true)) { return 1; }
        ninfer::DecodeGraphDefinition interrupted;
        const auto fail = [&] {
            interrupted.capture(device.stream, [&] {
                CUDA_CHECK(
                    cudaMemsetAsync(storage.base(), 0x66, sizeof(std::uint32_t), device.stream));
                throw ninfer::GraphMemoryExhausted("capture exhausted");
            });
        };
        if (executable.install(interrupted, true, fail) || executable.ready() ||
            interrupted.ready()) {
            return 1;
        }
        try {
            (void)executable.install(interrupted, false, fail);
            return 1;
        } catch (const ninfer::GraphMemoryExhausted&) {}
        if (!executable.install(first, true)) { return 1; }
        executable.upload(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x33333333U, "initial graph upload");

        if (observer.calls[1] || observer.calls[2]) {
            std::cerr << "capture or upload counted as an execution\n";
            return 1;
        }
        executable.launch(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x11111111U, "first graph launch");

        if (!executable.install(second, true)) { return 1; }
        executable.upload(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x11111111U, "updated graph upload");

        executable.launch(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x22222222U, "updated graph launch");

        // A definition with other nodes than the executable's cannot be updated in place; the
        // executable takes it anyway, as a fresh instantiation.
        ninfer::DecodeGraphDefinition third;
        third.capture(device.stream, [&] {
            CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x44, sizeof(std::uint32_t), device.stream));
            CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x55, 2, device.stream));
        });
        if (!executable.install(third, false)) { return 1; }
        executable.upload(device.stream);
        executable.launch(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x44445555U, "graph of another topology");
        if (observer.calls[1] != 2 || observer.calls[2] != 1) {
            std::cerr << "replay did not track the installed definition\n";
            return 1;
        }
        // Reinstall the first definition after a topology change.
        if (!executable.install(first, false)) { return 1; }
        auto restored = std::move(executable);
        restored.launch(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x11111111U, "restored graph");
        if (observer.calls[0] || observer.calls[1] != 4 || observer.calls[2] != 1 ||
            ninfer::observing_replay) { return 1; }
        std::atomic<bool> recording{false};
        ninfer::replay_enabled = &recording;
        restored.launch(device.stream);
        device.synchronize();
        ninfer::replay_enabled = nullptr;
        failures += expect_value(storage.base(), 0x11111111U, "retired observer");
        if (observer.calls[1] != 4 || observer.calls[2] != 1) { return 1; }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "decode graph test failed: " << error.what() << '\n';
        return 1;
    }
}

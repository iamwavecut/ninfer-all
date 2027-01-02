#pragma once

// Copies of kept state (KV pages, recurrent states, context images) between a device and
// page-locked host memory, and the clearing of a state for a new sequence. Windows and WSL2 page
// device memory and charge page-locked memory against the same budget: a copy or memset whose
// memory the driver cannot make resident fails with cudaErrorMemoryAllocation, and the context
// stays usable.

#include "core/device_launch.h"
#include "core/device_wait.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <new>
#include <utility>

namespace ninfer {

// The driver refused a copy or a memset for want of memory. A failed allocation, so what recovers
// from those recovers from it: nothing of the refused copy ran, copies queued before it may still
// run on other streams.
class HostCopyRefused : public std::bad_alloc {
public:
    [[nodiscard]] const char* what() const noexcept override {
        return "the driver refused to copy or clear kept state: out of memory";
    }
};

// Queues a copy on `stream` by `queue()`, which returns the error of its CUDA call. A copy refused
// for want of memory is queued again once the stream has run empty, since the work ahead of it
// holds its own memory resident until then; refused again, it throws HostCopyRefused. Any other
// error, the wait's included, ends the process.
template <class Queue>
void queue_host_copy(cudaStream_t stream, Queue&& queue) {
    cudaError_t error = queue();
    if (error == cudaErrorMemoryAllocation) {
        // Kernel launches check the thread's last error, which must not stay this one.
        (void)cudaGetLastError();
        CUDA_CHECK(wait_for_stream(stream));
        error = queue();
        if (error == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw HostCopyRefused();
        }
    }
    CUDA_CHECK(error);
}

// Clears a run of a sequence's state on its device.
inline void clear_state(void* device, std::size_t bytes, cudaStream_t stream) {
    queue_host_copy(stream, [&] { return cudaMemsetAsync(device, 0, bytes, stream); });
}

// One run of a context image, to its pages with `save`, else from them.
inline void copy_image_run(void* device, void* host, std::size_t bytes, bool save,
                           cudaStream_t stream) {
    queue_host_copy(stream, [&] {
        return save ? cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream)
                    : cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream);
    });
}

} // namespace ninfer

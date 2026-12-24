#pragma once

// Copies of kept state (KV pages, recurrent states, context images) between a device and
// page-locked host memory. Windows and WSL2 page device memory and charge page-locked memory
// against the same budget: a copy whose memory the driver cannot make resident fails with
// cudaErrorMemoryAllocation, and the context stays usable.

#include "core/device_launch.h"
#include "core/device_wait.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ninfer {

// The driver refused a copy for want of memory. Copies queued before it may still run.
class HostCopyRefused : public std::runtime_error {
public:
    HostCopyRefused()
        : std::runtime_error("the driver refused a copy between the device and page-locked host "
                             "memory: out of memory") {}
};

// Queues a copy on `stream` by `queue()`, which returns the error of its CUDA call. A copy refused
// for want of memory is queued again once the stream has run empty, since the work ahead of it
// holds its own memory resident until then. Returns the last error.
template <class Queue>
[[nodiscard]] cudaError_t queue_host_copy(cudaStream_t stream, Queue&& queue) {
    cudaError_t error = queue();
    if (error != cudaErrorMemoryAllocation) { return error; }
    // Kernel launches check the thread's last error, which must not stay this one.
    (void)cudaGetLastError();
    error = wait_for_stream(stream);
    if (error != cudaSuccess) { return error; }
    error = queue();
    if (error == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); }
    return error;
}

// The same for state the run can do without, such as a stored prefix: throws HostCopyRefused where
// memory stays short, and any other error ends the process.
template <class Queue>
void queue_optional_host_copy(cudaStream_t stream, Queue&& queue) {
    const cudaError_t error = queue_host_copy(stream, std::forward<Queue>(queue));
    if (error == cudaErrorMemoryAllocation) { throw HostCopyRefused(); }
    CUDA_CHECK(error);
}

// One run of a context image, to its pages with `save`, else from them.
inline void copy_image_run(void* device, void* host, std::size_t bytes, bool save,
                           cudaStream_t stream) {
    queue_optional_host_copy(stream, [&] {
        return save ? cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream)
                    : cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream);
    });
}

} // namespace ninfer

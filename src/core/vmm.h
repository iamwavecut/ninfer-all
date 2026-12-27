#pragma once

#include "core/arena.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer {

// CUDA virtual memory management, shared by every owner of fixed-address device memory: the
// suspendable regions below and the eviction pools a Vision window borrows from. A reservation
// fixes the addresses that tensors, block tables and CUDA Graphs capture; the physical pieces
// mapped behind it can be unmapped, moved or released and recreated without any of those
// addresses changing.
namespace vmm {

void check(CUresult result, const char* expression);

// check() of a call that takes device memory: DeviceMemoryExhausted (core/device_buffer.h) when the
// device lacks it. cuMemCreate need not be the one that says so: a driver may accept a piece past
// what the device has free and refuse its mapping or the access to it. WDDM words its first refusal
// CUDA_ERROR_NOT_READY and the following ones CUDA_ERROR_OUT_OF_MEMORY.
void check_device_allocation(CUresult result, const char* expression);

void ensure_driver_initialized();

// Whether `device` supports cuMemCreate/cuMemMap. Pools and suspendable regions refuse to start on
// a device without it rather than silently falling back to an allocation that cannot be released.
[[nodiscard]] bool supported(int device);

// Minimum physical allocation granularity of `device`, or zero without virtual memory management.
[[nodiscard]] std::size_t granularity(int device);

[[nodiscard]] CUmemGenericAllocationHandle create(std::size_t bytes, int device);

// Pinned host memory that cuMemMap places in a device's address range, where kernels read and
// write it across the bus in place. Its granularity, or zero when the driver maps no host memory
// (no virtual memory management, or a driver before CUDA 12.2).
[[nodiscard]] std::size_t host_granularity(int device);
[[nodiscard]] CUmemGenericAllocationHandle create_host(std::size_t bytes);

// The host NUMA node nearest a CUDA device and the minimum granularity of pinned host
// allocations on that node. nullopt means that VMM, HOST_NUMA, a known node, or a granularity
// query is unavailable. The node is a driver NUMA id, not a CUDA device ordinal.
struct HostNumaAllocation {
    int node                = -1;
    std::size_t granularity = 0;

    [[nodiscard]] bool valid() const noexcept { return node >= 0 && granularity != 0; }
    [[nodiscard]] bool accepts(std::size_t bytes) const noexcept {
        return valid() && bytes != 0 && bytes % granularity == 0;
    }
};

[[nodiscard]] std::optional<HostNumaAllocation> host_numa(int device);

// A nonzero multiple of host.granularity bytes of pinned memory on host.node. Map the result
// with map_host_numa so both the CPU node and every device that reads it have access.
[[nodiscard]] CUmemGenericAllocationHandle create_host_numa(std::size_t bytes,
                                                            const HostNumaAllocation& host);

// Maps a nonzero granule multiple and grants read/write access to the host node and `devices`.
void map_host_numa(CUdeviceptr va, std::size_t bytes, CUmemGenericAllocationHandle handle,
                   std::span<const int> devices, const HostNumaAllocation& host);

// Grants read/write access to `[va, va + bytes)` for each device in `devices`. The first device is
// the one that owns the physical memory; the rest are peers that address it directly.
void set_access(CUdeviceptr va, std::size_t bytes, std::span<const int> devices);

void map(CUdeviceptr va, std::size_t bytes, CUmemGenericAllocationHandle handle,
         std::span<const int> devices);

// cuMemUnmap, which CUDA documents as synchronous for most uses: a device wait of the calling
// thread (core/device_wait.h), as is the cuMemSetAccess of set_access().
CUresult unmap(CUdeviceptr va, std::size_t bytes) noexcept;

// Memory that changes hands between owners on one device: while an exchange lives, the granules
// (granularity(device)) of its devices that growable regions and evictable KV pools release on its
// thread stay in it, and those that they create there come out of it before the device is asked.
// Its end gives the devices what nobody took. Under WDDM a cuMemCreate that follows work of the GPU
// can wait for seconds. An exchange inside another adds nothing on the devices of the outer one.
class GranuleExchange {
public:
    explicit GranuleExchange(int device);
    explicit GranuleExchange(std::span<const int> devices);
    ~GranuleExchange();

    GranuleExchange(const GranuleExchange&)            = delete;
    GranuleExchange& operator=(const GranuleExchange&) = delete;

    // Whether the calling thread has an exchange for `device`, and what that holds of it: memory
    // that is free for the next owner and that cudaMemGetInfo counts as used.
    [[nodiscard]] static bool open(int device) noexcept { return of(device) != nullptr; }

    [[nodiscard]] static std::uint64_t held_bytes(int device) noexcept;
    // Gives `device` at least `bytes` of what the exchange holds of it, or all, for an allocation
    // that is no granule.
    static void flush(int device, std::uint64_t bytes) noexcept;

private:
    friend CUmemGenericAllocationHandle create_granule(std::size_t granule, int device);
    friend void release_granule(CUmemGenericAllocationHandle handle, int device) noexcept;

    struct Share {
        int device            = 0;
        std::uint64_t granule = 0;
        std::vector<CUmemGenericAllocationHandle> held;
    };

    [[nodiscard]] static Share* of(int device) noexcept;

    std::vector<Share> shares_;
    GranuleExchange* outer_ = nullptr;
};

// One granule (granularity(device) bytes) of device memory, and its release (GranuleExchange).
[[nodiscard]] CUmemGenericAllocationHandle create_granule(std::size_t granule, int device);
void release_granule(CUmemGenericAllocationHandle handle, int device) noexcept;

} // namespace vmm

#define NINFER_CU_CHECK(expr) ::ninfer::vmm::check((expr), #expr)

// A host-NUMA allocation could not be reserved, created or mapped. Callers that offered the mode
// as an optimization can retry with their ordinary device-backed layout after this exception.
class HostNumaAllocationFailed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Pinned host memory on `host.node`, mapped for CPU access on that node and direct device access
// on `device`. The reservation has a fixed address for graphs and other captured pointers. The
// allocation is whole and resident; it is not a growable or suspendable device region.
class HostNumaRegion {
public:
    HostNumaRegion(std::size_t bytes, int device, const vmm::HostNumaAllocation& host);
    ~HostNumaRegion();

    HostNumaRegion(const HostNumaRegion&)            = delete;
    HostNumaRegion& operator=(const HostNumaRegion&) = delete;
    HostNumaRegion(HostNumaRegion&& other) noexcept;
    HostNumaRegion& operator=(HostNumaRegion&& other) noexcept;

    [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_; }
    [[nodiscard]] int node() const noexcept { return host_.node; }

private:
    void reset() noexcept;

    CUdeviceptr base_      = 0;
    std::size_t bytes_     = 0;
    std::size_t reserved_  = 0;
    vmm::HostNumaAllocation host_{};
    CUmemGenericAllocationHandle handle_{};
    bool created_ = false, mapped_ = false;
};

// Device memory at an address fixed for the region's lifetime whose physical backing can be released
// and recreated: suspending a model gives its memory back to the device without invalidating
// anything that captured an address inside it. Contents do not survive a release; an owner that
// needs them copies them out first.
class VmmRegion {
public:
    struct Options {
        int device = 0;
        // Further devices granted direct access, for memory a peer reads or writes across the bus.
        std::vector<int> peers;
        // Physical allocation unit, a multiple of the device granularity. Larger pieces map and
        // release faster; the last piece is shortened to the reservation. Zero picks 256 MiB.
        std::size_t piece_bytes = 0;
    };

    VmmRegion() noexcept = default;
    VmmRegion(std::size_t bytes, Options options);
    ~VmmRegion();

    VmmRegion(const VmmRegion&)            = delete;
    VmmRegion& operator=(const VmmRegion&) = delete;
    VmmRegion(VmmRegion&& other) noexcept;
    VmmRegion& operator=(VmmRegion&& other) noexcept;

    // The usable extent, `bytes` from the constructor; the reservation is rounded up past it.
    [[nodiscard]] DeviceSpan span() const noexcept;
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_; }
    [[nodiscard]] int device() const noexcept { return options_.device; }
    [[nodiscard]] bool backed() const noexcept { return backed_; }
    [[nodiscard]] explicit operator bool() const noexcept { return base_ != 0; }

    // Unmaps and frees every physical piece. The caller has drained all work that addresses the
    // region. Idempotent.
    void release_backing();

    // Maps fresh physical pieces at the same addresses; their contents are undefined. When the
    // device cannot supply them, every piece this call created is released again before it throws,
    // so the region stays unbacked and the caller may retry once memory is free. Idempotent.
    void restore_backing();

private:
    void reset() noexcept;

    CUdeviceptr base_      = 0;
    std::size_t bytes_     = 0;
    std::size_t reserved_  = 0;
    std::size_t piece_     = 0;
    Options options_{};
    std::vector<int> access_; // owner first, then peers
    std::vector<CUmemGenericAllocationHandle> handles_;
    bool backed_ = false;
};

} // namespace ninfer

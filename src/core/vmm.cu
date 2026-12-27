#include "core/vmm.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace vmm {

void check(CUresult result, const char* expression) {
    if (result == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    (void)cuGetErrorName(result, &name);
    throw std::runtime_error(std::string(expression) + " failed: " +
                             (name != nullptr ? name : "unknown CUresult"));
}

void check_device_allocation(CUresult result, const char* expression) {
    if (result == CUDA_ERROR_OUT_OF_MEMORY || result == CUDA_ERROR_NOT_READY) {
        throw DeviceMemoryExhausted(std::string(expression) +
                                    (result == CUDA_ERROR_NOT_READY
                                         ? " failed: CUDA_ERROR_NOT_READY"
                                         : " failed: CUDA_ERROR_OUT_OF_MEMORY"));
    }
    check(result, expression);
}

void ensure_driver_initialized() {
    static std::once_flag once;
    std::call_once(once, [] { NINFER_CU_CHECK(cuInit(0)); });
}

bool supported(int device) {
    ensure_driver_initialized();
    CUdevice handle = 0;
    if (cuDeviceGet(&handle, device) != CUDA_SUCCESS) { return false; }
    int value = 0;
    if (cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                             handle) != CUDA_SUCCESS) {
        return false;
    }
    return value != 0;
}

namespace {

CUmemAllocationProp allocation_properties(int device) {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    return prop;
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// These attribute numbers are part of the driver ABI. Using them directly keeps CUDA 12.x
// headers that predate the named attributes buildable; newer headers check the values below.
constexpr CUdevice_attribute kHostNumaIdAttribute = static_cast<CUdevice_attribute>(134);
constexpr CUdevice_attribute kHostNumaVmmAttribute = static_cast<CUdevice_attribute>(141);
#if CUDA_VERSION >= 13000
static_assert(kHostNumaIdAttribute == CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID);
static_assert(kHostNumaVmmAttribute ==
              CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED);
#endif

} // namespace

std::size_t granularity(int device) {
    if (!supported(device)) { return 0; }
    const CUmemAllocationProp prop = allocation_properties(device);
    std::size_t value              = 0;
    if (cuMemGetAllocationGranularity(&value, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
        CUDA_SUCCESS) {
        return 0;
    }
    return value;
}

CUmemGenericAllocationHandle create(std::size_t bytes, int device) {
    const CUmemAllocationProp prop = allocation_properties(device);
    CUmemGenericAllocationHandle handle{};
    check_device_allocation(cuMemCreate(&handle, bytes, &prop, 0), "cuMemCreate");
    return handle;
}

namespace {

// The calling thread's innermost exchange.
thread_local GranuleExchange* exchange = nullptr;

} // namespace

GranuleExchange::GranuleExchange(int device) : GranuleExchange(std::span(&device, 1)) {}

GranuleExchange::GranuleExchange(std::span<const int> devices) : outer_(exchange) {
    for (const int device : devices) {
        if (of(device) == nullptr) { shares_.push_back({device, granularity(device), {}}); }
    }
    exchange = this;
}

GranuleExchange::~GranuleExchange() {
    exchange = outer_;
    for (const Share& share : shares_) {
        for (const auto handle : share.held) { (void)cuMemRelease(handle); }
    }
}

GranuleExchange::Share* GranuleExchange::of(int device) noexcept {
    for (GranuleExchange* at = exchange; at != nullptr; at = at->outer_) {
        for (Share& share : at->shares_) {
            if (share.device == device) { return &share; }
        }
    }
    return nullptr;
}

std::uint64_t GranuleExchange::held_bytes(int device) noexcept {
    const Share* const share = of(device);
    return share == nullptr ? 0 : share->held.size() * share->granule;
}

void GranuleExchange::flush(int device, std::uint64_t bytes) noexcept {
    Share* const share = of(device);
    if (share == nullptr) { return; }
    for (std::uint64_t given = 0; given < bytes && !share->held.empty(); given += share->granule) {
        (void)cuMemRelease(share->held.back());
        share->held.pop_back();
    }
}

CUmemGenericAllocationHandle create_granule(std::size_t granule, int device) {
    if (GranuleExchange::Share* const share = GranuleExchange::of(device);
        share != nullptr && !share->held.empty()) {
        const auto handle = share->held.back();
        share->held.pop_back();
        return handle;
    }
    return create(granule, device);
}

void release_granule(CUmemGenericAllocationHandle handle, int device) noexcept {
    if (GranuleExchange::Share* const share = GranuleExchange::of(device)) {
        try {
            share->held.push_back(handle);
            return;
        } catch (const std::bad_alloc&) {} // the device takes it
    }
    (void)cuMemRelease(handle);
}

namespace {

CUmemAllocationProp host_allocation_properties() {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST;
    prop.location.id   = 0;
    return prop;
}

CUmemAllocationProp host_numa_allocation_properties(const HostNumaAllocation& host) {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id   = host.node;
    return prop;
}

void set_access_impl(CUdeviceptr va, std::size_t bytes, std::span<const int> devices,
                     const HostNumaAllocation* host) {
    std::vector<CUmemAccessDesc> access;
    access.reserve(devices.size() + (host != nullptr ? 1U : 0U));
    if (host != nullptr) {
        access.push_back({.location = {.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, .id = host->node},
                          .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
    }
    for (const int device : devices) {
        access.push_back({.location = {.type = CU_MEM_LOCATION_TYPE_DEVICE, .id = device},
                          .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
    }
    const DeviceWaitScope waiting("a change of memory access");
    check_device_allocation(cuMemSetAccess(va, bytes, access.data(), access.size()),
                            "cuMemSetAccess");
}

} // namespace

std::size_t host_granularity(int device) {
    if (!supported(device)) { return 0; }
    const CUmemAllocationProp prop = host_allocation_properties();
    std::size_t value              = 0;
    if (cuMemGetAllocationGranularity(&value, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
        CUDA_SUCCESS) {
        return 0;
    }
    return value;
}

CUmemGenericAllocationHandle create_host(std::size_t bytes) {
    const CUmemAllocationProp prop = host_allocation_properties();
    CUmemGenericAllocationHandle handle{};
    NINFER_CU_CHECK(cuMemCreate(&handle, bytes, &prop, 0));
    return handle;
}

std::optional<HostNumaAllocation> host_numa(int device) {
    if (!supported(device)) { return std::nullopt; }
    CUdevice handle = 0;
    if (cuDeviceGet(&handle, device) != CUDA_SUCCESS) { return std::nullopt; }
    int numa_supported = 0, node = -1;
    if (cuDeviceGetAttribute(&numa_supported, kHostNumaVmmAttribute, handle) != CUDA_SUCCESS ||
        !numa_supported) {
        return std::nullopt;
    }
    if (cuDeviceGetAttribute(&node, kHostNumaIdAttribute, handle) != CUDA_SUCCESS || node < 0) {
        return std::nullopt;
    }
    HostNumaAllocation result{node, 0};
    const CUmemAllocationProp prop = host_numa_allocation_properties(result);
    std::size_t value = 0;
    if (cuMemGetAllocationGranularity(&value, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            CUDA_SUCCESS ||
        value == 0) {
        return std::nullopt;
    }
    result.granularity = value;
    return result;
}

CUmemGenericAllocationHandle create_host_numa(std::size_t bytes,
                                              const HostNumaAllocation& host) {
    if (!host.valid()) {
        throw std::invalid_argument("a host NUMA allocation needs a known node and granularity");
    }
    if (!host.accepts(bytes)) {
        throw std::invalid_argument("a host NUMA allocation must be a nonzero granule multiple");
    }
    const CUmemAllocationProp prop = host_numa_allocation_properties(host);
    CUmemGenericAllocationHandle handle{};
    check_device_allocation(cuMemCreate(&handle, bytes, &prop, 0), "cuMemCreate");
    return handle;
}

void set_access(CUdeviceptr va, std::size_t bytes, std::span<const int> devices) {
    set_access_impl(va, bytes, devices, nullptr);
}

CUresult unmap(CUdeviceptr va, std::size_t bytes) noexcept {
    const DeviceWaitScope waiting("an unmap");
    return cuMemUnmap(va, bytes);
}

void map(CUdeviceptr va, std::size_t bytes, CUmemGenericAllocationHandle handle,
         std::span<const int> devices) {
    check_device_allocation(cuMemMap(va, bytes, 0, handle, 0), "cuMemMap");
    try {
        set_access(va, bytes, devices);
    } catch (...) {
        (void)vmm::unmap(va, bytes);
        throw;
    }
}

void map_host_numa(CUdeviceptr va, std::size_t bytes, CUmemGenericAllocationHandle handle,
                   std::span<const int> devices, const HostNumaAllocation& host) {
    if (!host.valid()) {
        throw std::invalid_argument("a host NUMA mapping needs a known node and granularity");
    }
    if (!host.accepts(bytes)) {
        throw std::invalid_argument("a host NUMA mapping must be a nonzero granule multiple");
    }
    check_device_allocation(cuMemMap(va, bytes, 0, handle, 0), "cuMemMap");
    try {
        set_access_impl(va, bytes, devices, &host);
    } catch (...) {
        (void)vmm::unmap(va, bytes);
        throw;
    }
}

} // namespace vmm

namespace {

constexpr std::size_t kDefaultPieceBytes = 256ULL * 1024ULL * 1024ULL;

} // namespace

HostNumaRegion::HostNumaRegion(std::size_t bytes, int device,
                               const vmm::HostNumaAllocation& host)
    : bytes_(bytes), host_(host) {
    if (bytes == 0) { throw std::invalid_argument("a host NUMA region must not be empty"); }
    if (device < 0) { throw std::invalid_argument("a host NUMA region needs a CUDA device"); }
    if (!host.valid()) {
        throw std::invalid_argument("a host NUMA region needs a known node and granularity");
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - (host.granularity - 1)) {
        throw HostNumaAllocationFailed("host NUMA region size overflows its granule alignment");
    }
    reserved_ = (bytes + host.granularity - 1) / host.granularity * host.granularity;
    try {
        vmm::ensure_driver_initialized();
        NINFER_CU_CHECK(cuMemAddressReserve(&base_, reserved_, host.granularity, 0, 0));
        handle_     = vmm::create_host_numa(reserved_, host_);
        created_    = true;
        vmm::map_host_numa(base_, reserved_, handle_, std::span(&device, 1), host_);
        mapped_ = true;
    } catch (const std::exception& error) {
        const std::string message = error.what();
        reset();
        throw HostNumaAllocationFailed("host NUMA allocation failed: " + message);
    }
}

HostNumaRegion::~HostNumaRegion() { reset(); }

HostNumaRegion::HostNumaRegion(HostNumaRegion&& other) noexcept
    : base_(std::exchange(other.base_, 0)), bytes_(std::exchange(other.bytes_, 0)),
      reserved_(std::exchange(other.reserved_, 0)), host_(std::exchange(other.host_, vmm::HostNumaAllocation{})),
      handle_(std::exchange(other.handle_, CUmemGenericAllocationHandle{})), created_(std::exchange(other.created_, false)),
      mapped_(std::exchange(other.mapped_, false)) {}

HostNumaRegion& HostNumaRegion::operator=(HostNumaRegion&& other) noexcept {
    if (this != &other) {
        reset();
        base_     = std::exchange(other.base_, 0);
        bytes_    = std::exchange(other.bytes_, 0);
        reserved_ = std::exchange(other.reserved_, 0);
        host_     = std::exchange(other.host_, vmm::HostNumaAllocation{});
        handle_   = std::exchange(other.handle_, CUmemGenericAllocationHandle{});
        created_  = std::exchange(other.created_, false);
        mapped_   = std::exchange(other.mapped_, false);
    }
    return *this;
}

void HostNumaRegion::reset() noexcept {
    if (mapped_) { (void)vmm::unmap(base_, reserved_); }
    if (created_) { (void)cuMemRelease(handle_); }
    if (base_ != 0) { (void)cuMemAddressFree(base_, reserved_); }
    base_     = 0;
    bytes_    = 0;
    reserved_ = 0;
    host_     = {};
    handle_   = {};
    created_  = false;
    mapped_   = false;
}

VmmRegion::VmmRegion(std::size_t bytes, Options options) : options_(std::move(options)) {
    if (bytes == 0) { throw std::invalid_argument("a suspendable region must not be empty"); }
    const std::size_t granule = vmm::granularity(options_.device);
    if (granule == 0) {
        throw std::invalid_argument(
            "model suspend requires CUDA virtual memory management on device " +
            std::to_string(options_.device));
    }
    piece_ = options_.piece_bytes == 0 ? kDefaultPieceBytes : options_.piece_bytes;
    piece_ = (piece_ + granule - 1) / granule * granule;
    bytes_ = bytes;
    // The reservation is rounded to whole granules only; the last piece is shortened to it, so a
    // small region does not hold a full piece of physical memory.
    reserved_ = (bytes + granule - 1) / granule * granule;
    access_.push_back(options_.device);
    for (const int peer : options_.peers) {
        if (std::find(access_.begin(), access_.end(), peer) == access_.end()) {
            access_.push_back(peer);
        }
    }
    vmm::ensure_driver_initialized();
    NINFER_CU_CHECK(cuMemAddressReserve(&base_, reserved_, granule, 0, 0));
    try {
        restore_backing();
    } catch (...) {
        (void)cuMemAddressFree(base_, reserved_);
        base_ = 0;
        throw;
    }
}

VmmRegion::~VmmRegion() { reset(); }

VmmRegion::VmmRegion(VmmRegion&& other) noexcept
    : base_(std::exchange(other.base_, 0)), bytes_(std::exchange(other.bytes_, 0)),
      reserved_(std::exchange(other.reserved_, 0)), piece_(std::exchange(other.piece_, 0)),
      options_(std::move(other.options_)), access_(std::move(other.access_)),
      handles_(std::move(other.handles_)), backed_(std::exchange(other.backed_, false)) {}

VmmRegion& VmmRegion::operator=(VmmRegion&& other) noexcept {
    if (this != &other) {
        reset();
        base_     = std::exchange(other.base_, 0);
        bytes_    = std::exchange(other.bytes_, 0);
        reserved_ = std::exchange(other.reserved_, 0);
        piece_    = std::exchange(other.piece_, 0);
        options_  = std::move(other.options_);
        access_   = std::move(other.access_);
        handles_  = std::move(other.handles_);
        backed_   = std::exchange(other.backed_, false);
    }
    return *this;
}

void VmmRegion::reset() noexcept {
    if (base_ == 0) { return; }
    try {
        release_backing();
    } catch (...) {}
    (void)cuMemAddressFree(base_, reserved_);
    base_   = 0;
    backed_ = false;
}

DeviceSpan VmmRegion::span() const noexcept {
    return DeviceSpan{reinterpret_cast<void*>(base_), bytes_};
}

void VmmRegion::release_backing() {
    if (!backed_) { return; }
    std::size_t offset = 0;
    for (const CUmemGenericAllocationHandle handle : handles_) {
        const std::size_t size = std::min(piece_, reserved_ - offset);
        (void)vmm::unmap(base_ + offset, size);
        (void)cuMemRelease(handle);
        offset += size;
    }
    handles_.clear();
    backed_ = false;
}

void VmmRegion::restore_backing() {
    if (backed_) { return; }
    handles_.clear();
    std::size_t offset = 0;
    try {
        while (offset < reserved_) {
            const std::size_t size = std::min(piece_, reserved_ - offset);
            const CUmemGenericAllocationHandle handle = vmm::create(size, options_.device);
            try {
                vmm::map(base_ + offset, size, handle, access_);
            } catch (...) {
                (void)cuMemRelease(handle);
                throw;
            }
            handles_.push_back(handle);
            offset += size;
        }
    } catch (...) {
        std::size_t undo = 0;
        for (const CUmemGenericAllocationHandle handle : handles_) {
            const std::size_t size = std::min(piece_, reserved_ - undo);
            (void)vmm::unmap(base_ + undo, size);
            (void)cuMemRelease(handle);
            undo += size;
        }
        handles_.clear();
        throw;
    }
    backed_ = true;
}

} // namespace ninfer

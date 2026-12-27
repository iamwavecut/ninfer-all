#include "artifact/file_io.h"

#include "artifact/framing.h"
#include "artifact/schema.h"
#include "core/windows_read.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#ifndef _WIN32
#    include <fcntl.h>
#    ifdef __linux__
#        include <sys/mman.h>
#    endif
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace ninfer::artifact {
namespace {

bool aligned_block(std::uint64_t offset, std::span<std::byte> destination) noexcept {
    return offset % kPayloadAlignment == 0 && destination.size() % kPayloadAlignment == 0 &&
           reinterpret_cast<std::uintptr_t>(destination.data()) % kPayloadAlignment == 0;
}

#ifdef _WIN32

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation, DWORD error) {
    throw ArtifactError(path.string() + ": " + operation + ": Win32 error " +
                        std::to_string(static_cast<unsigned long>(error)));
}

HANDLE handle(void* value) noexcept { return static_cast<HANDLE>(value); }

// POSIX open() does not stop another process or handle from replacing, renaming or deleting the
// file; share every access so a Reader behaves the same way on Windows.
constexpr DWORD kShareMode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

// The remote protocol's information exists only for a file of a network share.
bool on_network_share(HANDLE file) noexcept {
    FILE_REMOTE_PROTOCOL_INFO information{};
    return ::GetFileInformationByHandleEx(file, FileRemoteProtocolInfo, &information,
                                          sizeof(information)) != 0;
}

DWORD positional_read(HANDLE file, std::uint64_t offset, std::byte* destination, DWORD count,
                      const std::filesystem::path& path, const char* operation) {
    const auto read = read_overlapped(file, offset, destination, count);
    if (!read) { fail(path, operation, ::GetLastError()); }
    return static_cast<DWORD>(*read);
}

#else

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation) {
    throw ArtifactError(path.string() + ": " + operation + ": " + std::strerror(errno));
}

off_t file_offset(std::uint64_t offset) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
        throw ArtifactError("file offset exceeds positional I/O range");
    }
    return static_cast<off_t>(offset);
}

#endif

#ifdef __linux__
// Probe a staging block without faulting in any pages or touching the mapped bytes.
// A failed probe, a cold page or an unsupported page size keeps the direct path.
bool resident_block(int fd, std::uint64_t offset, std::size_t bytes) {
    static const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || offset % page != 0) { return false; }
    std::array<unsigned char, 2048> state; // 8 MiB with 4 KiB pages
    const auto pages = 1 + (bytes - 1) / std::size_t(page);
    if (pages > state.size()) { return false; }
    void* view = ::mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE, fd, file_offset(offset));
    if (view == MAP_FAILED) { return false; }
    const int result = ::mincore(view, bytes, state.data());
    ::munmap(view, bytes);
    return result == 0 && std::all_of(state.begin(), state.begin() + pages,
                                      [](unsigned char bit) { return (bit & 1) != 0; });
}
#endif

} // namespace

std::size_t InputFile::read_upload(std::uint64_t offset, std::span<std::byte> destination) const {
#ifdef __linux__
    if (can_probe_ && offset < bytes_ && !destination.empty() &&
        aligned_block(offset, destination)) {
        const auto count = std::min<std::uint64_t>(destination.size(), bytes_ - offset);
        if (resident_block(fd_, offset, count)) {
            read_exact(offset, destination.first(count));
            return count;
        }
    }
#endif
    return read_block(offset, destination);
}

#ifdef _WIN32

InputFile::InputFile(std::filesystem::path path, Access access, BlockReads blocks)
    : path_(std::move(path)), buffered_blocks_(blocks == BlockReads::Buffered) {
    const HANDLE file =
        ::CreateFileW(path_.c_str(), GENERIC_READ, kShareMode, nullptr, OPEN_EXISTING,
                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED |
                          (access == Access::Random ? FILE_FLAG_RANDOM_ACCESS : 0),
                      nullptr);
    if (file == INVALID_HANDLE_VALUE) { fail(path_, "CreateFileW", ::GetLastError()); }
    file_ = file;
    BY_HANDLE_FILE_INFORMATION information{};
    if (!::GetFileInformationByHandle(file, &information)) {
        const DWORD error = ::GetLastError();
        ::CloseHandle(file);
        file_ = nullptr;
        fail(path_, "GetFileInformationByHandle", error);
    }
    if ((information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        ::CloseHandle(file);
        file_ = nullptr;
        throw ArtifactError(path_.string() + ": expected a regular file");
    }
    bytes_ = (static_cast<std::uint64_t>(information.nFileSizeHigh) << 32U) |
             information.nFileSizeLow;
    if (blocks == BlockReads::Automatic) { buffered_blocks_ = on_network_share(file); }
}

InputFile::~InputFile() {
    if (block_file_ != nullptr) { ::CloseHandle(handle(block_file_)); }
    if (file_ != nullptr) { ::CloseHandle(handle(file_)); }
}

void InputFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset > bytes_ || destination.size() > bytes_ - offset) {
        throw ArtifactError(path_.string() + ": read exceeds file length");
    }
    while (!destination.empty()) {
        const auto count =
            static_cast<DWORD>(std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024));
        const DWORD read =
            positional_read(handle(file_), offset, destination.data(), count, path_, "ReadFile");
        if (read == 0) { throw ArtifactError(path_.string() + ": unexpected EOF"); }
        offset += read;
        destination = destination.subspan(read);
    }
}

std::size_t InputFile::read_block(std::uint64_t offset, std::span<std::byte> destination) const {
    if (!aligned_block(offset, destination)) {
        throw ArtifactError(path_.string() + ": unaligned block read");
    }
    if (destination.empty()) { return 0; }
    std::unique_lock lock(block_open_);
    if (block_file_ == nullptr) {
        // FILE_FLAG_NO_BUFFERING is the Windows O_DIRECT: sector-aligned offsets, sizes and
        // buffers, which the checks above already guarantee for the 4096-byte payload alignment.
        const HANDLE file =
            ::CreateFileW(path_.c_str(), GENERIC_READ, kShareMode, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN |
                              (buffered_blocks_ ? 0 : FILE_FLAG_NO_BUFFERING),
                          nullptr);
        if (file == INVALID_HANDLE_VALUE) { fail(path_, "CreateFileW blocks", ::GetLastError()); }
        block_file_ = file;
    }
    lock.unlock();
    // ReadFile takes a DWORD count; stay a whole number of aligned blocks below 4 GiB.
    constexpr std::size_t kMaximumRequest = 1ULL << 30U;
    std::size_t total                     = 0;
    while (total < destination.size()) {
        const auto count =
            static_cast<DWORD>(std::min<std::size_t>(destination.size() - total, kMaximumRequest));
        const DWORD read =
            positional_read(handle(block_file_), offset + total, destination.data() + total, count,
                            path_, "block ReadFile");
        total += read;
        if (read != count) { break; }
    }
    return total;
}

#else

InputFile::InputFile(std::filesystem::path path, Access access, BlockReads blocks)
    : path_(std::move(path)), buffered_blocks_(blocks == BlockReads::Buffered) {
    fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) { fail(path_, "open"); }

    struct stat status {};

    if (::fstat(fd_, &status) != 0) {
        const auto error = errno;
        ::close(fd_);
        fd_   = -1;
        errno = error;
        fail(path_, "fstat");
    }
    if (status.st_size < 0 || !S_ISREG(status.st_mode)) {
        ::close(fd_);
        fd_ = -1;
        throw ArtifactError(path_.string() + ": expected a regular file");
    }
#    ifdef POSIX_FADV_RANDOM
    if (access == Access::Random) { (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM); }
#    else
    (void)access;
#    endif
#    ifdef __linux__
    // Linux may report every page resident when the caller lacks permission to inspect it.
    can_probe_ = status.st_uid == ::geteuid();
#    endif
    bytes_ = static_cast<std::uint64_t>(status.st_size);
}

InputFile::~InputFile() {
    if (block_fd_ >= 0) { ::close(block_fd_); }
    if (fd_ >= 0) { ::close(fd_); }
}

void InputFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset > bytes_ || destination.size() > bytes_ - offset) {
        throw ArtifactError(path_.string() + ": read exceeds file length");
    }
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        const auto read  = ::pread(fd_, destination.data(), count, file_offset(offset));
        if (read < 0) {
            if (errno == EINTR) { continue; }
            fail(path_, "pread");
        }
        if (!read) { throw ArtifactError(path_.string() + ": unexpected EOF"); }
        offset += static_cast<std::uint64_t>(read);
        destination = destination.subspan(static_cast<std::size_t>(read));
    }
}

std::size_t InputFile::read_block(std::uint64_t offset, std::span<std::byte> destination) const {
    if (!aligned_block(offset, destination) ||
        destination.size() > static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())) {
        throw ArtifactError(path_.string() + ": unaligned or oversized block read");
    }
    if (destination.empty()) { return 0; }
    {
        const std::lock_guard lock(block_open_);
        if (block_fd_ < 0) {
            int fd =
                ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | (buffered_blocks_ ? 0 : O_DIRECT));
            // A filesystem without O_DIRECT (tmpfs, a RAM disk) reads the same bytes through the
            // page cache.
            if (fd < 0 && errno == EINVAL) { fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC); }
            if (fd < 0) { fail(path_, "open blocks"); }
            block_fd_ = fd;
        }
    }
    ssize_t read;
    do {
        read = ::pread(block_fd_, destination.data(), destination.size(), file_offset(offset));
    } while (read < 0 && errno == EINTR);
    if (read < 0) { fail(path_, "block pread"); }
    return static_cast<std::size_t>(read);
}

#endif

} // namespace ninfer::artifact

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>

namespace ninfer::artifact {

// How the blocks of a load are read. Direct reads go past the system's file cache, which would hold
// a second copy of the weights beside the memory they go to. Buffered reads go through it.
// Automatic is Direct, but Buffered for a file that Windows opens from a network share: a direct
// read there asks the server too to skip its cache, so every load would wait for the server's
// drives.
enum class BlockReads : std::uint8_t { Automatic, Direct, Buffered };

// Block reads require aligned offsets and buffers. A short final block is allowed;
// read_exact always requires the complete requested byte range. Both may run on several threads
// at once.
class InputFile {
public:
    enum class Access { Normal, Random };
    explicit InputFile(std::filesystem::path path, Access access = Access::Normal,
                       BlockReads blocks = BlockReads::Automatic);
    ~InputFile();
    InputFile(const InputFile&)            = delete;
    InputFile& operator=(const InputFile&) = delete;

    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;

    // Whether read_block() goes through the system's file cache.
    [[nodiscard]] bool buffered_blocks() const noexcept { return buffered_blocks_; }

    // Device uploads can reuse a fully resident block. Host staging stays on read_block().
    [[nodiscard]] std::size_t read_upload(std::uint64_t offset,
                                          std::span<std::byte> destination) const;
    [[nodiscard]] std::size_t read_block(std::uint64_t offset,
                                         std::span<std::byte> destination) const;

private:
    std::filesystem::path path_;
    bool buffered_blocks_ = false;
    mutable std::mutex block_open_; // the blocks' handle opens on the first block read
#ifdef _WIN32
    // Win32 HANDLEs, kept opaque so this header does not pull in <windows.h>.
    void* file_               = nullptr;
    mutable void* block_file_ = nullptr;
#else
#    ifdef __linux__
    bool can_probe_ = false;
#    endif
    int fd_               = -1;
    mutable int block_fd_ = -1;
#endif
    std::uint64_t bytes_ = 0;
};

} // namespace ninfer::artifact

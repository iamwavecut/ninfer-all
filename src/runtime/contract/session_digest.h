#pragma once

#include "ninfer/base.h"

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace ninfer::runtime {

// The slot protocol hashes each token id in little-endian order. A session and its
// checkpoints can take their digests from one pass over the token ledger.
class SessionDigest {
public:
    void append(std::span<const TokenId> tokens) noexcept {
        for (const TokenId token : tokens) {
            const auto value = static_cast<std::uint32_t>(token);
            for (int shift = 0; shift < 32; shift += 8) {
                hash_ ^= static_cast<std::uint8_t>(value >> shift);
                hash_ *= 1099511628211ULL;
            }
        }
    }

    [[nodiscard]] std::string hex() const {
        char text[17];
        std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash_));
        return text;
    }

private:
    std::uint64_t hash_ = 1469598103934665603ULL;
};

[[nodiscard]] inline std::string session_digest(std::span<const TokenId> tokens) {
    SessionDigest digest;
    digest.append(tokens);
    return digest.hex();
}

} // namespace ninfer::runtime

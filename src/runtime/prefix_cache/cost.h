#pragma once

#include "core/device_probe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::runtime::prefix_cache {

// Machine model used only to rank admission sources and to value snapshots for eviction. It never
// decides feasibility. The Program fills it from the calibrated prefill coefficients and the
// transfer bandwidth measured at startup.
struct CacheCostModel {
    double chunk_seconds          = 0.0;
    std::uint32_t chunk_tokens    = 2048;
    double token_seconds          = 1.0 / 4000.0;
    double attention_pair_seconds = 0.0;
    double h2d_bytes_per_second   = 50.0e9;
    double transfer_batch_seconds = 20.0e-6;
    double d2h_bytes_per_second   = 50.0e9;
    double write_batch_seconds    = 20.0e-6;

    [[nodiscard]] double write_seconds(std::uint64_t bytes) const noexcept {
        if (bytes == 0) { return 0.0; }
        return write_batch_seconds + static_cast<double>(bytes) / d2h_bytes_per_second;
    }

    // Prefill of `tokens` tokens appended after `base` reused tokens.
    [[nodiscard]] double prefill_seconds(std::uint32_t base, std::uint32_t tokens) const noexcept {
        if (tokens == 0) { return 0.0; }
        const double s            = static_cast<double>(tokens);
        const double pairs        = static_cast<double>(base) * s + s * (s + 1.0) / 2.0;
        const std::uint32_t chunk = std::max<std::uint32_t>(chunk_tokens, 1U);
        const double chunks       = static_cast<double>((tokens + chunk - 1U) / chunk);
        return chunks * chunk_seconds + s * token_seconds + pairs * attention_pair_seconds;
    }

    // Only the work beyond a resident checkpoint can pay for a disk read.
    // Leave time for the landing transfer. Bound the engine wait by one prompt chunk.
    [[nodiscard]] double disk_read_budget(std::uint32_t resident, std::uint32_t frontier,
                                          std::uint32_t end, std::uint64_t bytes) const noexcept {
        if (frontier <= resident || frontier >= end) { return 0.0; }
        const double saved = prefill_seconds(resident, end - resident) -
                             prefill_seconds(frontier, end - frontier);
        return std::max(0.0, std::min({saved - restore_seconds(bytes),
                                       prefill_seconds(resident, chunk_tokens), 0.5}));
    }

    [[nodiscard]] double restore_seconds(std::uint64_t bytes) const noexcept {
        if (bytes == 0) { return 0.0; }
        return transfer_batch_seconds + static_cast<double>(bytes) / h2d_bytes_per_second;
    }
};

// A speculative image must repay one save and one restore above the best known
// checkpoint. The two directions need not have the same bandwidth. Keep the
// original image-store estimates for a cold engine or an unavailable probe.
class ImageCost {
public:
    void set_transfer_rates(const DeviceRates& rates) noexcept {
        if (!(rates.spread >= 0 && rates.spread <= 0.30)) { return; }
        const auto valid = [](double gbps) { return gbps >= 0.01 && gbps <= 10000; };
        if (valid(rates.h2d)) { read_ = rates.h2d * 1e9; }
        if (valid(rates.d2h)) { write_ = rates.d2h * 1e9; }
    }

    void observe_prefill(std::uint32_t tokens, double seconds) noexcept {
        if (!tokens || !(seconds > 0) || !std::isfinite(seconds)) { return; }
        const double sample = seconds / tokens;
        per_token_ = learned_ ? (7 * per_token_ + sample) / 8 : sample;
        learned_ = true;
    }

    [[nodiscard]] bool pays(std::uint32_t at, std::uint32_t from,
                            std::uint64_t bytes, std::uint64_t already_saved = 0,
                            std::uint64_t already_read = 0) const noexcept {
        return savings(at, from, bytes, already_saved, already_read) > 0;
    }

    [[nodiscard]] double savings(std::uint32_t at, std::uint32_t from,
                                 std::uint64_t bytes, std::uint64_t already_saved = 0,
                                 std::uint64_t already_read = 0) const noexcept {
        if (at <= from) { return 0; }
        const auto write_bytes = bytes - std::min(bytes, already_saved);
        const auto read_bytes = bytes - std::min(bytes, already_read);
        return double(at - from) * per_token_ -
               (double(read_bytes) / read_ + double(write_bytes) / write_);
    }

private:
    double read_ = 12e9, write_ = 12e9;
    double per_token_ = 2e-4;
    bool learned_ = false;
};

} // namespace ninfer::runtime::prefix_cache

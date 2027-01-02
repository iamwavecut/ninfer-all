#pragma once

#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_route_lookup.h"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>

namespace ninfer::ops::detail {

// Only exact measured widths may replace a wave plan. Even the next token can add a
// whole wave. Keep the key on the stack, including during graph capture.
enum class WaveFormat { Fp8, Nvfp4 };

// The width whose measurement serves `tokens`: every NVFP4 tile covers up to 16 tokens with one
// block of tokens, so those widths launch the same blocks.
constexpr int wave_width(WaveFormat format, int tokens) {
    return format == WaveFormat::Nvfp4 && tokens < 16 ? 16 : tokens;
}

struct WaveKey {
    char data[64];
    std::size_t length;

    WaveKey(WaveFormat format, int n, int k, int tokens) {
        tokens = wave_width(format, tokens);
        const std::string_view prefix = format == WaveFormat::Fp8 ? "fp8_share/" : "nvfp4_share/";
        char* cursor = data;
        for (char c : prefix) *cursor++ = c;
        cursor = std::to_chars(cursor, data + sizeof(data), n).ptr;
        *cursor++ = 'x';
        cursor = std::to_chars(cursor, data + sizeof(data), k).ptr;
        *cursor++ = '/';
        cursor = std::to_chars(cursor, data + sizeof(data), tokens).ptr;
        length = static_cast<std::size_t>(cursor - data);
    }
    std::string_view view() const { return {data, length}; }
};

struct WaveCandidate {
    const char* name;
    int rows;
    int least_k = 0; // the K its stages fill

    bool takes(int n, int k) const { return n % rows == 0 && k >= least_k; }
};
inline constexpr WaveCandidate kFp8WaveCandidates[] = {
    {"32x64", 64}, {"64x64", 64}, {"64x128", 128}, {"128x64", 64}, {"128x128", 128}};
inline constexpr WaveCandidate kNvfp4WaveCandidates[] = {
    {"32x64", 64},    {"32x128", 128},  {"64x128", 128},
    {"128x128", 128}, {"256x128", 128}, {"16x32", 32, 1024}};

inline std::span<const WaveCandidate> wave_candidates(WaveFormat format) {
    if (format == WaveFormat::Fp8) return kFp8WaveCandidates;
    return kNvfp4WaveCandidates;
}

// A runtime-shape route's candidate tile: the tokens and rows one CTA covers, and the measured time
// of one wave of its CTAs, in a unit common to the candidates. Without a cost it runs only where a
// measurement chose it.
struct WaveTile {
    std::int32_t tokens;
    std::int32_t rows;
    std::int32_t wave_cost;
};

// The candidate whose CTAs over `rows` by `tokens` fill the fewest whole waves of the current
// device's multiprocessors, each wave weighted by its cost, and of those the one with the most
// CTAs; the earlier one on a full tie. A candidate whose rows do not divide `rows` is skipped.
inline std::size_t cheapest_wave_tile(std::span<const WaveTile> tiles, std::int32_t rows,
                                      std::int32_t tokens) {
    const std::int64_t multiprocessors = current_device_multiprocessors(1);
    std::size_t best                   = tiles.size();
    std::int64_t best_cost             = std::numeric_limits<std::int64_t>::max();
    std::int64_t best_ctas             = 0;
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        const WaveTile& tile = tiles[i];
        if (tile.wave_cost == 0 || rows % tile.rows != 0) continue;
        const std::int64_t ctas =
            static_cast<std::int64_t>((tokens + tile.tokens - 1) / tile.tokens) *
            (rows / tile.rows);
        const std::int64_t cost = (ctas + multiprocessors - 1) / multiprocessors * tile.wave_cost;
        if (cost < best_cost || (cost == best_cost && ctas > best_ctas)) {
            best      = i;
            best_cost = cost;
            best_ctas = ctas;
        }
    }
    if (best == tiles.size()) throw std::logic_error("wave tiles: no candidate divides the rows");
    return best;
}

inline std::size_t selected_wave_tile(WaveFormat format, std::span<const WaveTile> tiles,
                                      int rows, int k, int tokens) {
    const WaveKey key(format, rows, k, tokens);
    const auto schedule = device_route_schedule(key.view(), wave_width(format, tokens));
    if (!schedule.empty()) {
        const auto candidates = wave_candidates(format);
        for (std::size_t i = 0; i < candidates.size() && i < tiles.size(); ++i) {
            if (schedule == candidates[i].name && candidates[i].takes(rows, k)) return i;
        }
    }
    return cheapest_wave_tile(tiles, rows, tokens);
}

} // namespace ninfer::ops::detail

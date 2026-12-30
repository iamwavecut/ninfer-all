#pragma once

// The Engram table and n-gram hasher of Tencent Hy4-Flash. Reuses qwen4_exp::NgramTableReader
// for SSD/RAM/hot-row reads; ops::ngram_embed_rows decodes the rows in any format it supports, and
// ops::ngram_embed_step_rows those of unequal length (kEngramSteps, docs/hy4-flash.md).

#include "artifact/reader.h"
#include "core/qtype.h"
#include "models/hy4_flash/config.h"
#include "models/qwen4_exp/ngram_profile.h"
#include "models/qwen4_exp/ngram_table.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::hy4_flash {

// The stored format of a table whose rows differ in length.
inline constexpr std::string_view kEngramSteps = "engram_steps_1";

struct EngramTableSource {
    qwen4_exp::NgramTableLayout layout;
    QType row_format = QType::GGUF_Q4_0; // of rows of one length
    // kEngramSteps: the ops::ngram_step_table of each Engram block, one after another.
    std::vector<std::uint32_t> step_tables;
    std::optional<qwen4_exp::NgramProfile> hot_profile;
};

[[nodiscard]] bool is_engram_table_artifact(const artifact::Reader& reader);

[[nodiscard]] EngramTableSource engram_table_source(const artifact::Reader& reader,
                                                    const std::filesystem::path& artifact,
                                                    const TextConfig& config,
                                                    const std::filesystem::path& table = {},
                                                    bool read_hot_profile = false);

[[nodiscard]] std::vector<std::int32_t> engram_token_map(const artifact::Reader& reader,
                                                         const TextConfig& config);

class EngramHasher {
public:
    static constexpr std::int32_t kDead = -1;

    // `image_token` (-1: none) owns no rows, as a dead token does, but the n-grams of the tokens
    // behind it hold its id.
    EngramHasher(const EngramHash& hash, std::vector<std::int32_t> token_map,
                 std::int32_t image_token = -1);

    [[nodiscard]] const EngramHash& hash() const noexcept { return hash_; }
    [[nodiscard]] std::uint32_t columns() const noexcept { return hash_.columns(); }
    [[nodiscard]] std::uint32_t rows_per_token() const noexcept {
        return std::uint32_t(hash_.layers.size()) * hash_.columns();
    }
    [[nodiscard]] std::int32_t compressed(std::int32_t token) const noexcept;

    struct History {
        std::int32_t ids[8] = {};
        std::uint32_t count = 0;
        void push(std::int32_t compressed_id, std::uint32_t keep) noexcept;
    };

    // The compressed ids a sequence read since position `base`, where its history was `before`:
    // what a rewind finds the history of an earlier position with. A sequence that takes up a
    // stored state starts another ledger there.
    struct Ledger {
        std::uint32_t base = 0;
        History before;
        std::vector<std::int32_t> ids;

        void start(std::uint32_t position, const History& history);
        // Forgets the ids from `position` on, base at the earliest, and gives the history there.
        [[nodiscard]] History rewind(std::uint32_t position, std::uint32_t keep);
    };

    // Writes out[t * blocks * columns + block * columns + col] and valid[t] (1 if token t is
    // valid, 0 if dead or an image's). Advances `history` when `advance` is true.
    void rows(History& history, std::span<const std::int32_t> tokens, std::uint64_t* out,
              std::uint8_t* valid, bool advance = true) const;

private:
    EngramHash hash_;
    std::vector<std::int32_t> token_map_;
    std::int32_t image_token_ = -1;
};

} // namespace ninfer::models::hy4_flash

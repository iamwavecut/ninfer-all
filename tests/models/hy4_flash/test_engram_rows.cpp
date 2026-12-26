// NgramTableReader over rows of unequal length (NgramRowIndex) returns every row as it was stored,
// with zeros behind it and its code table's number, in every residency and I/O mode: rows of both
// orders in one group, raw rows, the first and the last row of each layer, a row and an index entry
// that a file boundary cuts, repeated rows, thousands of them, and a cache that evicts. It refuses
// an index that does not match its rows, a layer that does not begin a group, and files that end
// early.
#include "models/qwen4_exp/ngram_table.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Error, class F>
void refused(F&& f, const std::string& what) {
    try {
        f();
    } catch (const Error&) { return; }
    throw std::runtime_error("not refused: " + what);
}

using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kStaged = NgramRowIndex::kStagedBytes;

struct Table {
    Bytes rows, index;
    std::vector<NgramRowIndex::Layer> layers;
    std::vector<Bytes> staged;       // by row; empty for a number between two layers
    std::vector<std::uint64_t> held; // the numbers of the rows
    std::uint64_t count = 0;
};

// Layers of `sizes` rows, whose second order begins at the row `orders`.
Table make_table(const std::vector<std::uint64_t>& sizes, const std::vector<std::uint64_t>& orders,
                 std::mt19937& random) {
    Table table;
    for (std::size_t l = 0; l < sizes.size(); ++l) {
        table.staged.resize((table.staged.size() + 63) / 64 * 64);
        NgramRowIndex::Layer layer;
        layer.first_row    = table.staged.size();
        layer.rows         = sizes[l];
        layer.second_order = layer.first_row + orders[l];
        layer.first_byte   = table.rows.size();
        for (auto& base : layer.base) { base = static_cast<std::uint8_t>(1 + random() % 33); }
        for (std::uint64_t row = 0; row < sizes[l]; ++row) {
            const std::uint64_t at = table.rows.size() - layer.first_byte;
            if (row % 64 == 0) {
                for (int i = 0; i < 5; ++i) {
                    table.index.push_back(static_cast<std::uint8_t>(at >> (8 * i)));
                }
            }
            const unsigned level    = random() % 4;
            const unsigned code     = (row >= orders[l] ? 4 : 0) + level;
            const bool raw          = random() % 9 == 0;
            const unsigned extra    = raw ? 63 : random() % 63;
            const std::size_t bytes = raw ? 96 : layer.base[code] + extra;
            table.index.push_back(static_cast<std::uint8_t>(level << 6 | extra));
            Bytes staged(kStaged);
            for (std::size_t i = 0; i < bytes; ++i) {
                staged[i] = static_cast<std::uint8_t>(random());
                table.rows.push_back(staged[i]);
            }
            staged[96] = static_cast<std::uint8_t>(code | (raw ? 0x80 : 0));
            table.held.push_back(table.staged.size());
            table.staged.push_back(std::move(staged));
        }
        table.index.resize((table.index.size() + 68) / 69 * 69);
        table.rows.insert(table.rows.end(), 8, 0);
        layer.bytes = table.rows.size() - layer.first_byte;
        table.layers.push_back(layer);
    }
    table.count = table.staged.size();
    return table;
}

// Writes `bytes` behind a header, cut into two files at `cut`.
std::vector<NgramTableSegment> write(const std::filesystem::path& path, const Bytes& bytes,
                                     std::size_t cut) {
    std::vector<NgramTableSegment> out;
    for (const auto& [begin, end] : {std::pair{std::size_t(0), cut}, {cut, bytes.size()}}) {
        if (begin == end) { continue; }
        const std::filesystem::path part = path.string() + "." + std::to_string(out.size());
        const std::uint64_t header       = 4096 + 17 * out.size();
        std::ofstream file(part, std::ios::binary);
        file.write(std::string(header, 'h').data(), static_cast<std::streamsize>(header));
        file.write(reinterpret_cast<const char*>(bytes.data() + begin),
                   static_cast<std::streamsize>(end - begin));
        out.push_back({part, header, end - begin});
    }
    return out;
}

int run() {
    std::mt19937 random(7301u);
    // The order changes inside a group in the first layer and at a group's start in the second; the
    // third is one short group of one order.
    const Table table = make_table({1000, 6400, 5}, {500, 3200, 0}, random);
    const auto path   = std::filesystem::current_path() /
                        ("ninfer_engram_rows_" + std::to_string(std::random_device{}()));
    NgramTableLayout layout{.segments  = write(path.string() + ".rows", table.rows, 20'011),
                            .row_bytes = kStaged,
                            .rows      = table.count};
    layout.index =
        NgramRowIndex{.segments = write(path.string() + ".index", table.index, 69 * 7 + 33),
                      .layers   = table.layers};

    std::vector<std::uint64_t> ids;
    for (const auto& layer : table.layers) {
        for (const std::uint64_t row : {layer.first_row, layer.second_order - 1, layer.second_order,
                                        layer.first_row + layer.rows - 1}) {
            if (row >= layer.first_row && row < layer.first_row + layer.rows) {
                ids.push_back(row);
            }
        }
    }
    for (int i = 0; i < 300; ++i) { ids.push_back(table.held[random() % table.held.size()]); }
    for (int i = 0; i < 40; ++i) { ids.push_back(ids[std::size_t(i % 7)]); }
    std::vector<std::uint64_t> all = table.held;
    std::shuffle(all.begin(), all.end(), random);
    const auto expected = [&](const std::vector<std::uint64_t>& rows) {
        Bytes out;
        for (const auto row : rows) {
            out.insert(out.end(), table.staged[row].begin(), table.staged[row].end());
        }
        return out;
    };
    const Bytes few = expected(ids), every = expected(all);

    std::vector<std::uint32_t> profile(table.held.begin(), table.held.end());
    std::shuffle(profile.begin(), profile.end(), random);
    const std::uint64_t hot_index = (table.count + 63) / 64 * 8 + (table.count + 511) / 512 * 4;
    const std::uint64_t row_index = NgramRowIndex::bytes(table.count);

    bool direct_skipped = false;
    for (const auto io : {NgramIo::Buffered, NgramIo::Direct, NgramIo::Mapped}) {
        for (const auto residency :
             {NgramResidency::Disk, NgramResidency::Ram, NgramResidency::RamHot}) {
            for (const bool dedupe : {true, false}) {
                for (const std::uint64_t budget : {std::uint64_t(0), row_index + 20'000}) {
                    if (budget != 0 && residency != NgramResidency::Disk) { continue; }
                    NgramReadOptions options{.residency    = residency,
                                             .io           = io,
                                             .budget_bytes = budget,
                                             .depth        = 5,
                                             .dedupe       = dedupe};
                    if (residency == NgramResidency::RamHot) {
                        options.budget_bytes =
                            row_index + hot_index + 2500 * std::uint64_t(kStaged);
                        options.hot_rows     = profile;
                    }
                    const std::string name = "io " + std::to_string(int(io)) + ", residency " +
                                             std::to_string(int(residency)) +
                                             (dedupe ? ", dedupe" : "") + ", budget " +
                                             std::to_string(budget);
                    std::unique_ptr<NgramTableReader> reader;
                    try {
                        reader = std::make_unique<NgramTableReader>(layout, options);
                    } catch (const std::runtime_error& error) {
                        if (io != NgramIo::Direct ||
                            std::string(error.what()).find("without direct I/O") ==
                                std::string::npos) {
                            throw;
                        }
                        direct_skipped = true;
                        continue;
                    }
                    for (int pass = 0; pass < 3; ++pass) {
                        for (const auto* rows : {&ids, &all}) {
                            Bytes out(rows->size() * kStaged, 0xEE);
                            reader->prefetch(*rows);
                            reader->prefetch_deferred(*rows);
                            reader->read_rows(*rows, out);
                            require(out == (rows == &ids ? few : every),
                                    name + ": rows differ from the stored ones");
                        }
                    }
                    require(reader->resident_rows() == (residency == NgramResidency::Ram
                                                            ? table.count
                                                        : residency == NgramResidency::RamHot
                                                            ? 2500
                                                            : reader->resident_rows()) &&
                                reader->resident_bytes() >= table.index.size(),
                            name + ": resident rows and bytes");
                }
            }
        }
    }
    if (direct_skipped) { std::cout << "SKIP direct I/O: the file system has none\n"; }

    const auto bad = [&](auto&& change) {
        NgramTableLayout other = layout;
        change(other);
        const NgramTableReader reader(other, {});
    };
    refused<std::invalid_argument>([&] { bad([](auto& l) { ++l.rows; }); },
                                   "a row past the layers");
    refused<std::invalid_argument>([&] { bad([](auto& l) { ++l.index->layers[1].first_row; }); },
                                   "a layer that does not begin a group");
    refused<std::invalid_argument>([&] { bad([](auto& l) { l.row_bytes = 96; }); },
                                   "another staged row");
    refused<std::runtime_error>([&] { bad([](auto& l) { ++l.index->layers[1].base[2]; }); },
                                "a length other than the index's");
    refused<std::runtime_error>([&] { bad([](auto& l) { l.index->segments.back().bytes -= 69; }); },
                                "a short index");
    refused<std::runtime_error>([&] { bad([](auto& l) { l.segments.pop_back(); }); },
                                "a short table");
    refused<std::invalid_argument>(
        [&] { const NgramTableReader reader(layout, {.budget_bytes = row_index}); },
        "a budget that the row index fills");
    const auto& first = layout.index->layers.front();
    if (first.rows % NgramRowIndex::kGroup != 0) {
        refused<std::invalid_argument>(
            [&] {
                const NgramTableReader reader(
                    layout, {.residency    = NgramResidency::RamHot,
                             .budget_bytes = row_index + hot_index + 2500 * std::uint64_t(kStaged),
                             .hot_rows     = {std::uint32_t(first.first_row + first.rows)}});
            },
            "a hot row between two layers");
    }
    for (const auto* segments : {&layout.segments, &layout.index->segments}) {
        for (const auto& segment : *segments) { std::filesystem::remove(segment.path); }
    }
    std::cout << "PASS rows of unequal length\n";
    return 0;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

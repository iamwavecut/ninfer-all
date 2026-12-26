#include "models/expert_banks.h"

#include "core/weight_view.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models {
namespace {

// Zero bytes after a GGUF or BF16 expert whose rows are not whole 256-value steps: the matrix
// kernels read past the last row's end (gguf_project, moe_matrix_product). The MXFP8, STQ and TCQ
// products read no byte past a row.
constexpr std::uint64_t kRowTail = 512;

// Formats of which each expert may take its own.
bool own_format(QType format) { return is_stq(format) || is_tcq(format); }

// Where an expert's rows of one bank lie.
struct StoredRows {
    artifact::ObjectHandle object;
    QType format{};
    std::uint64_t first_row = 0, row_bytes = 0;
    std::uint64_t scale_offset = 0, scale_row_bytes = 0; // of scales that lie apart
    bool tiles = false;                                  // QuantLayout::ColumnTiles
};

// The first expert of a bank's stored region, `rows` rows of k values an expert.
StoredRows stored_rows(const artifact::Reader& reader,
                       const artifact::ParameterReference& reference, const artifact::Part& part,
                       std::uint64_t rows, std::uint64_t k, const ExpertBankShape& shape,
                       bool takes_tiles) {
    const auto& geometry = reader.geometry(part.object);
    const bool bf16      = geometry.format == QType::BF16;
    const bool mxfp8     = shape.mxfp8_rows && geometry.format == QType::MXFP8;
    const bool stq       = shape.stq_rows && is_stq(geometry.format);
    const bool tcq       = shape.tcq_rows && is_tcq(geometry.format);
    if ((!is_gguf(geometry.format) && !bf16 && !mxfp8 && !stq && !tcq) ||
        geometry.shape.size() != 2 || geometry.shape[1] != k || part.begin % k ||
        (part.end - part.begin) % (rows * k)) {
        throw artifact::ArtifactError(reference.name + ": experts must be stored GGUF block" +
                                      (shape.tcq_rows     ? ", BF16, MXFP8 or TCQ rows"
                                       : shape.mxfp8_rows ? ", BF16 or MXFP8 rows"
                                       : shape.stq_rows   ? ", BF16 or STQ rows"
                                                          : " or BF16 rows"));
    }
    StoredRows out{part.object, geometry.format, part.begin / k};
    if (bf16) {
        out.row_bytes = k * 2;
    } else if (mxfp8) {
        // The expert products step through K unpadded: a row of codes is K bytes, of scales K/32.
        if (geometry.layout != QuantLayout::RowSplit || geometry.padded_columns != k ||
            geometry.code_bytes_per_row != k || geometry.scale_bytes_per_row != k / 32) {
            throw artifact::ArtifactError(
                reference.name + ": MXFP8 experts need row-split rows of K a multiple of 128");
        }
        out.row_bytes       = k;
        out.scale_offset    = geometry.scale_offset;
        out.scale_row_bytes = k / 32;
    } else if (stq || tcq) {
        // Sixteen STQ rows' tiles are one run, of which each row counts for a sixteenth.
        if (stq && (geometry.layout != QuantLayout::TrellisTiles ||
                    out.first_row % kTrellisTileRows != 0)) {
            throw artifact::ArtifactError(reference.name +
                                          ": STQ experts need whole 16-row trellis tiles");
        }
        out.row_bytes       = geometry.code_bytes_per_row;
        out.scale_offset    = geometry.scale_offset;
        out.scale_row_bytes = 2;
    } else {
        const auto block = gguf_block_shape(geometry.format);
        if (k % block.elements) {
            throw artifact::ArtifactError(reference.name + ": partial stored quantization block");
        }
        out.row_bytes = k / block.elements * block.bytes;
        out.tiles     = geometry.layout == QuantLayout::ColumnTiles;
        if (out.tiles && (!takes_tiles || out.first_row % kColumnTileRows != 0 ||
                          rows % kColumnTileRows != 0)) {
            throw artifact::ArtifactError(reference.name +
                                          ": these experts are not read in column tiles");
        }
    }
    reader.validate_object(part.object);
    return out;
}

// Every expert's rows of a bank: one stored region, or, of STQ and TCQ experts, whose widths may
// differ, a region for each run of experts that lie together.
std::vector<StoredRows> stored_bank(const artifact::Reader& reader,
                                    const artifact::ParameterReference& reference,
                                    std::uint64_t rows, std::uint64_t k,
                                    const ExpertBankShape& shape, bool takes_tiles = false) {
    std::vector<StoredRows> out;
    out.reserve(shape.experts);
    for (const auto& part : reference.binding.parts) {
        StoredRows at = stored_rows(reader, reference, part, rows, k, shape, takes_tiles);
        if (reference.binding.parts.size() != 1 && !own_format(at.format)) {
            throw artifact::ArtifactError(reference.name +
                                          ": expert bank must be one stored region");
        }
        for (auto left = (part.end - part.begin) / (rows * k); left > 0; --left) {
            out.push_back(at);
            at.first_row += rows;
        }
    }
    if (out.size() != shape.experts) {
        throw artifact::ArtifactError(reference.name + ": expert bank holds " +
                                      std::to_string(out.size()) + " experts, not " +
                                      std::to_string(shape.experts));
    }
    return out;
}

std::vector<QType> formats(const std::vector<StoredRows>& bank) {
    std::vector<QType> out;
    for (const StoredRows& rows : bank) { out.push_back(rows.format); }
    return out;
}

} // namespace

bool split_expert_banks(const artifact::Binder& binder, const std::string& prefix) {
    return binder.contains(prefix + "up");
}

ExpertBankReferences expert_bank_references(artifact::Binder& binder, const std::string& prefix,
                                            const std::string& product_input,
                                            const std::string& down_input, std::uint64_t experts,
                                            std::uint64_t width, std::uint64_t input,
                                            artifact::Residency residency) {
    ExpertBankReferences out;
    const auto bank = [&](const std::string& name, std::uint64_t rows, std::uint64_t k,
                          const std::string& activation) {
        out.push_back(binder.parameter(name, {experts * rows, k}, residency));
        // Uses still belong to the family contract, even without a resident operand.
        const auto& contract = binder.use(name, activation);
        const auto& parts    = out.back().binding.parts;
        const bool stq       = !parts.empty() && is_stq(binder.geometry(parts.front().object).format);
        if (!contract.activation_policy || contract.auxiliaries.empty() == stq) {
            throw artifact::ArtifactError(
                name + (stq ? ": streamed STQ experts require an activation policy and the tables of "
                              "their input basis"
                            : ": streamed GGUF experts require an activation policy and no "
                              "auxiliaries"));
        }
    };
    if (split_expert_banks(binder, prefix)) {
        bank(prefix + "gate", width, input, product_input);
        bank(prefix + "up", width, input, product_input);
    } else {
        bank(prefix + "gate_up", 2 * width, input, product_input);
    }
    bank(prefix + "down", input, width, down_input);
    return out;
}

StoredExpertBanks::StoredExpertBanks(const artifact::Reader& reader,
                                     std::span<const ExpertBankReferences> layers,
                                     const ExpertBankShape& shape)
    : width_(shape.gated ? shape.width : 0) {
    const std::uint64_t down_rows = shape.input;
    for (const ExpertBankReferences& references : layers) {
        const bool split = references.size() == 3;
        if (references.size() != 2 && !(split && shape.gated)) {
            throw std::invalid_argument("expert banks: [gate; up] and down, or gate, up and down");
        }
        const auto& gate_up_reference    = references.front();
        const auto& down_reference       = references.back();
        const std::uint64_t gate_up_rows = split ? shape.width : shape.width + width_;
        const auto gate_ups =
            stored_bank(reader, gate_up_reference, gate_up_rows, shape.input, shape);
        const auto ups = split ? stored_bank(reader, references[1], shape.width, shape.input, shape)
                               : gate_ups;
        const auto downs = stored_bank(reader, down_reference, down_rows, shape.width, shape,
                                       shape.down_tiles);
        const StoredRows &gate_up = gate_ups.front(), &up = ups.front(), &down = downs.front();
        const bool apart = gate_up.scale_row_bytes != 0; // MXFP8, STQ or TCQ
        if (split && (apart || up.scale_row_bytes != 0)) {
            throw artifact::ArtifactError(
                gate_up_reference.name +
                ": MXFP8, STQ and TCQ experts keep gate and up rows in one bank");
        }
        if (apart != (down.scale_row_bytes != 0) || is_stq(gate_up.format) != is_stq(down.format) ||
            is_tcq(gate_up.format) != is_tcq(down.format)) {
            throw artifact::ArtifactError(
                gate_up_reference.name +
                ": a layer's expert banks are both MXFP8, both STQ, both TCQ or none of them");
        }
        if (is_stq(gate_up.format) &&
            (gate_up_rows % kTrellisTileRows != 0 || down_rows % kTrellisTileRows != 0)) {
            throw artifact::ArtifactError(gate_up_reference.name +
                                          ": an STQ expert is whole 16-row trellis tiles");
        }
        const auto rows = [](const StoredRows& at, std::uint64_t count) {
            return artifact::PinnedPiece{at.object, at.first_row * at.row_bytes,
                                         count * at.row_bytes};
        };
        const auto scales = [](const StoredRows& at, std::uint64_t count) {
            return artifact::PinnedPiece{at.object,
                                         at.scale_offset + at.first_row * at.scale_row_bytes,
                                         count * at.scale_row_bytes};
        };
        auto& experts = pieces_.emplace_back();
        for (std::uint64_t e = 0; e < shape.experts; ++e) {
            experts.push_back({rows(gate_ups[e], gate_up_rows)});
            if (split) { experts.back().push_back(rows(ups[e], shape.width)); }
            experts.back().push_back(rows(downs[e], down_rows));
            if (apart) {
                experts.back().push_back(scales(gate_ups[e], gate_up_rows));
                experts.back().push_back(scales(downs[e], down_rows));
            }
        }
        banks_.push_back({gate_up.format,
                          up.format,
                          down.format,
                          gate_up.row_bytes,
                          up.row_bytes,
                          down.row_bytes,
                          split,
                          down.tiles,
                          own_format(gate_up.format) ? formats(gate_ups) : std::vector<QType>{},
                          own_format(down.format) ? formats(downs) : std::vector<QType>{},
                          {}});
    }
}

std::vector<ExpertBanks>
StoredExpertBanks::resolve(const artifact::Reader& reader,
                           const artifact::MaterializedArtifact& backing) && {
    for (std::size_t layer = 0; layer < banks_.size(); ++layer) {
        ExpertBanks& bank = banks_[layer];
        // Scales that lie apart from their codes.
        const bool apart = bank.gate_up_type == QType::MXFP8 || own_format(bank.gate_up_type);
        for (const ExpertPieces& expert : pieces_[layer]) {
            auto& blobs = bank.delivery.experts.emplace_back();
            for (const auto& piece : expert) {
                blobs.push_back(stored_expert_blob(reader, backing, piece, apart ? 0 : kRowTail));
            }
        }
        // The executors' expert tables: gate rows, up rows, the [gate; up] parent (split banks: the
        // gate rows again) and down rows, or for scales apart the [gate; up] scales, down scales,
        // [gate; up] codes and down codes.
        if (apart) {
            bank.delivery.aliases = {{2, 0}, {3, 0}, {0, 0}, {1, 0}};
        } else if (bank.split) {
            bank.delivery.aliases = {{0, 0}, {1, 0}, {0, 0}, {2, 0}};
        } else {
            bank.delivery.aliases = {{0, 0}, {0, width_ * bank.gate_up_row_bytes}, {0, 0}, {1, 0}};
        }
    }
    return std::move(banks_);
}

} // namespace ninfer::models

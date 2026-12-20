#pragma once

#include "models/mistral5/executor.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/sequence_core.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace ninfer::runtime {

// An image's LoRA identity (Snapshot::lora) crosses a record beside its position: its 16 bytes
// when the state ran with a nonzero scale, none when it did not. It is the image's identity in the
// store: images of one prompt at other scales hold other states.
struct Mistral5ImageHeader {
    static void write(const models::mistral5::Snapshot& header, std::vector<std::byte>& extra) {
        extra.clear();
        if (header.lora == std::array<std::uint64_t, 2>{}) { return; }
        extra.resize(sizeof(header.lora));
        std::memcpy(extra.data(), header.lora.data(), sizeof(header.lora));
    }

    static bool read(std::span<const std::byte> extra, models::mistral5::Snapshot& header) {
        header.lora = {};
        if (extra.empty()) { return true; }
        if (extra.size() != sizeof(header.lora)) { return false; }
        std::memcpy(header.lora.data(), extra.data(), sizeof(header.lora));
        return header.lora != std::array<std::uint64_t, 2>{};
    }

    static ContextImageIdentity identity(const models::mistral5::Snapshot& header) {
        return header.lora;
    }
};

struct Mistral5Instance {
    static constexpr auto family = "mistral5";
    using Executor               = models::mistral5::Executor;
    using Snapshot               = models::mistral5::Snapshot;
    using Image                  = Snapshot;
    using Piece                  = models::mistral5::Piece;
    using ImageHeader            = Mistral5ImageHeader;

    std::string draft_identity() const { return model->mtp ? "mtp" : ""; }

    std::uint64_t draft_bytes() const { return 0; }

    std::unique_ptr<models::mistral5::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0, free_after_startup = 0;
    std::filesystem::path record_profile;
    // The scales of the LoRA adapters a request that names none runs (each adapter's default)
    // and their cache identity: what a causal score runs.
    std::vector<float> default_lora;
    std::array<std::uint64_t, 2> default_lora_key{};
};

struct ConstructedMistral5 {
    std::unique_ptr<Mistral5Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

bool is_mistral5_artifact(const std::filesystem::path& path);
ConstructedMistral5 construct_mistral5(const EngineOptions& options, DeviceContext& device);
using Mistral5Core = SequenceCore<Mistral5Instance>;

} // namespace ninfer::runtime

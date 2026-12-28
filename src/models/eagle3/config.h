#pragma once

// The `eagle3` component: a drafter of Fermion Research's EAGLE-3 form (Neutrino-2-Draft;
// docs/drafting.md) that runs beside a family keeping its own sequences, through the shared drafter
// runtime (models/dspine/runtime.h). A small autoregressive transformer proposes one token a pass
// from the token before it, its own hidden state there and rings of context K/V projected from the
// target's tapped hidden states. The target's token rows and head stay the target's.

#include "artifact/schema.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::eagle3 {

// The passes a proposal takes at most.
inline constexpr std::uint32_t kMaximumDrafts = 15;

struct Config {
    std::uint32_t hidden_size         = 0;
    std::uint32_t intermediate_size   = 0;
    std::uint32_t num_hidden_layers   = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;
    std::uint32_t vocab_size          = 0; // the target's token rows
    // The tap positions the target_layer_ids index (the family states what position p is).
    std::uint32_t num_target_layers = 0;
    float rms_norm_eps              = 0;
    float rope_theta                = 0;
    float logit_softcap             = 0; // of the head's logits; 0 without one
    std::vector<std::uint32_t> target_layer_ids;
    // The committed positions before the anchor that each layer's passes see.
    std::vector<std::uint32_t> layer_windows;

    [[nodiscard]] std::uint32_t taps() const noexcept {
        return static_cast<std::uint32_t>(target_layer_ids.size());
    }

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

// The component's config. Throws artifact::ArtifactError naming the field that is missing,
// malformed or outside what the engine implements.
[[nodiscard]] Config parse_config(const artifact::Json& value);

// Refuses a target the drafter was not trained for: another hidden width or token rows, or other
// tap positions than the target has. `family` names the target in the message.
void check_target(const Config& config, std::uint64_t hidden_size, std::uint64_t vocab_size,
                  std::uint64_t tap_positions, const char* family);

// The positions layer `layer`'s ring holds: its window, less where the context is shorter.
[[nodiscard]] std::uint32_t layer_capacity(const Config& config, std::uint32_t layer,
                                           std::uint32_t max_context) noexcept;

} // namespace ninfer::models::eagle3

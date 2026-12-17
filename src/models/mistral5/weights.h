#pragma once

namespace ninfer::models::mistral5 {

// The Nano geometry. M and * consume one sublayer, followed by E for a shortcut block.
// The release numbers the weights of both branches by the mixer's sublayer.
inline constexpr int hidden = 3072, vocab = 262144, heads = 24, key = 128, value = 64;
inline constexpr int experts = 512, selected = 10, latent = 768, width = 4096;
inline constexpr int index_top = 2048, context = 1048576;
inline constexpr char pattern[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

using Weight = const void*;

struct Connection {
    Weight read{}, write{}, retention{}, norm{};
};

struct Layer {
    char kind{};
    int state = -1, bank = -1;
    Connection mixer, ffn;
    Weight q{}, k{}, v{}, out{};
    Weight q_conv{}, k_conv{}, v_conv{}, decay{}, beta{}, gate{}, a_log{}, dt{}, o_norm{};
    Weight idx_q{}, idx_k{}, idx_w{}, idx_norm{}, idx_bias{}, idx_k_norm{}, idx_k_bias{};
    Weight up{}, down{};
    Weight shortcut{}, pre_norm{}, router{}, bias{}, compress{}, latent_norm{}, expand{};
    Weight w1{}, w2{};
};

} // namespace ninfer::models::mistral5

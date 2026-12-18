#pragma once

namespace ninfer::models::mistral5 {

// The Nano geometry. M and * consume one sublayer, followed by E for a shortcut block.
// The release numbers the weights of both branches by the mixer's sublayer.
inline constexpr int hidden = 3072, vocab = 262144, heads = 24, key = 128, value = 64;
inline constexpr int experts = 512, selected = 10, latent = 768, width = 4096;
// The most routed experts a token takes (--experts-per-token); `selected` is the trained count.
inline constexpr int most_selected = 16;
inline constexpr int index_top = 2048, context = 1048576;
inline constexpr char pattern[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

using Weight = const void*;

// A matrix in BF16 words, in the same words in 12 bits each (QType::BF16_C12_G256), or in MXFP8
// (QType::MXFP8, RowSplit): an E4M3 code a value at `data`, then at `scales` one E8M0 exponent a
// row's 32 values, the release's quantization of its MQA, indexer query, dense and shared-expert
// matrices.
struct Matrix {
    Weight data{};
    bool coded          = false;
    std::int64_t values = 0; // rows times columns
    Weight scales{};         // MXFP8 only

    explicit operator bool() const { return data; }

    // Not BF16 words: a wide call's products read the matrix decoded to them.
    bool encoded() const { return coded || scales; }
};

struct Connection {
    Weight read{}, write{}, retention{}, norm{};
};

struct Layer {
    char kind{};
    int state = -1, bank = -1;
    Connection mixer, ffn;
    Matrix q{}, k{}, v{}, out{};
    Matrix decay{}, beta{}, gate{};
    Weight q_conv{}, k_conv{}, v_conv{}, a_log{}, dt{}, o_norm{};
    Matrix idx_q{}, idx_k{}, idx_w{};
    Weight idx_norm{}, idx_bias{}, idx_k_norm{}, idx_k_bias{};
    Matrix up{}, down{};
    Matrix router{}, compress{}, expand{};
    Weight shortcut{}, pre_norm{}, bias{}, latent_norm{};
    Weight w1{}, w2{};
};

} // namespace ninfer::models::mistral5

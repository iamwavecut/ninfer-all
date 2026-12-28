// The routed experts of a model of an OrbitQuant calibration: STQ rows of any width, each expert's
// its own, over inputs rotated and quantized to INT8 (ops/moe_experts/stq_rows.h). A pair's rows
// have the same bits in every call.
#include "core/device.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/moe_experts/stq_products.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

// Calls of more tokens run in slices whose rotated inputs fit past their own rows in
// `intermediate`, which holds the whole call's; the workspace serves the smaller ones.
constexpr int kOwnTokens = 256;

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The rotated inputs of an up product, then of a down product.
template <class G>
std::size_t input_bytes(const RpbhInput& up, const RpbhInput& down, int tokens, int routes) {
    return std::max(ops::stq_expert_input_bytes(tokens, G::latent, up),
                    ops::stq_expert_input_bytes(tokens * routes, G::width, down));
}

template <class G>
ops::StqProductBanks decode_banks(const StqExperts& bank, const void* const* table, int count,
                                  int routes) {
    ops::StqProductBanks out;
    out.first           = {table + 2 * std::int64_t(count), table, &bank.up};
    out.down            = {table + 3 * std::int64_t(count), table + count, &bank.down};
    out.input           = bank.up_basis;
    out.middle          = bank.down_basis;
    out.activation.kind = ops::StqActivation::Kind::ClampedRelu2;
    out.hidden          = G::latent;
    out.width           = G::width;
    out.top             = routes;
    out.experts         = count;
    return out;
}

} // namespace

template <class G>
std::size_t stq_workspace_bytes(const RpbhInput& up, const RpbhInput& down, int n, int routes) {
    const int narrow = std::min(n, ops::kStqProductTokens);
    return std::max(round256(ops::gguf::moe_routing_bytes(experts, n * routes)) +
                        input_bytes<G>(up, down, std::min(n, kOwnTokens), routes),
                    ops::stq_expert_input_bytes(narrow, G::latent, up) +
                        ops::stq_products_bytes(G::latent, G::width, narrow, routes, experts));
}

template <class G>
bool stq_decodes(const StqExperts& bank, int n, int routes) {
    return ops::stq_products_supported(decode_banks<G>(bank, nullptr, 0, routes), n);
}

template <class G>
void stq_decode_experts(const StqExperts& bank, const void* const* table, int count,
                        const ops::StqProductPairs& pairs, const B* input, B* products,
                        void* workspace, int n, int routes, cudaStream_t stream) {
    const auto rotated =
        ops::stq_expert_input(input, n, G::latent, bank.up_basis, workspace, stream);
    ops::stq_products(decode_banks<G>(bank, table, count, routes), n, rotated, pairs,
                      {.bf16_rows = products},
                      static_cast<std::byte*>(workspace) +
                          ops::stq_expert_input_bytes(n, G::latent, bank.up_basis),
                      stream);
}

template <class G>
void stq_experts(const StqExperts& bank, const void* const* table, int count, const int* ids,
                 const B* input, B* intermediate, B* products, void* workspace, int n, int routes,
                 cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    if (!table) { throw std::logic_error("Mistral 5: STQ experts are reached through a table"); }
    if (stq_decodes<G>(bank, n, routes)) {
        stq_decode_experts<G>(bank, table, count, {.ids = ids}, input, products, workspace, n,
                              routes, stream);
        return;
    }
    auto* own = static_cast<std::byte*>(workspace) +
                round256(ops::gguf::moe_routing_bytes(experts, n * routes));
    // The most tokens whose rows and inputs the call's `intermediate` holds, in even slices.
    int slice = n;
    if (n > kOwnTokens) {
        const std::size_t held = std::size_t(n) * routes * width * sizeof(B);
        const auto fits        = [&](int tokens) {
            return round256(std::size_t(tokens) * routes * width * sizeof(B)) +
                       input_bytes<G>(bank.up_basis, bank.down_basis, tokens, routes) <=
                   held;
        };
        int parts = 2;
        while (!fits(slice = (n + parts - 1) / parts) && slice > kOwnTokens) { ++parts; }
        slice = std::max(slice, kOwnTokens);
    }
    // The table's lists: the up and the down rows' norms, then their tiles.
    const ops::StqExpertBank up{table + 2 * std::int64_t(count), table, &bank.up};
    const ops::StqExpertBank down{table + 3 * std::int64_t(count), table + count, &bank.down};
    for (int first = 0; first < n; first += slice) {
        const int tokens = std::min(slice, n - first), pairs = tokens * routes;
        const int slots    = std::min(pairs, count);
        const int* own_ids = ids + std::int64_t(first) * routes;
        const auto routing = ops::gguf::moe_sort_routes(own_ids, pairs, count, workspace, stream);
        auto* scratch      = tokens <= kOwnTokens ? own
                                                  : reinterpret_cast<std::byte*>(intermediate) +
                                                   round256(std::size_t(pairs) * width * sizeof(B));
        const auto rotated = ops::stq_expert_input(input + std::int64_t(first) * latent, tokens,
                                                   latent, bank.up_basis, scratch, stream);
        ops::stq_expert_rows(up, width, latent, bank.up_basis, routing, slots, pairs, rotated,
                             routes, intermediate, ops::StqRowsOut::ClampedRelu2, stream);
        const auto middle =
            ops::stq_expert_input(intermediate, pairs, width, bank.down_basis, scratch, stream);
        ops::stq_expert_rows(down, latent, width, bank.down_basis, routing, slots, pairs, middle, 1,
                             products + std::int64_t(first) * routes * latent,
                             ops::StqRowsOut::Bf16, stream);
    }
}

#define NINFER_MISTRAL5_STQ(G)                                                                     \
    template std::size_t stq_workspace_bytes<G>(const RpbhInput&, const RpbhInput&, int, int);     \
    template bool stq_decodes<G>(const StqExperts&, int, int);                                     \
    template void stq_decode_experts<G>(const StqExperts&, const void* const*, int,                \
                                        const ops::StqProductPairs&, const B*, B*, void*, int,     \
                                        int, cudaStream_t);                                        \
    template void stq_experts<G>(const StqExperts&, const void* const*, int, const int*, const B*, \
                                 B*, B*, void*, int, int, cudaStream_t);
NINFER_MISTRAL5_STQ(Nano)
NINFER_MISTRAL5_STQ(Flash)
#undef NINFER_MISTRAL5_STQ

} // namespace ninfer::models::mistral5::kernels

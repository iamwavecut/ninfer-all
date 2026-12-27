// The routed experts of a model of an OrbitQuant calibration: STQ rows of any width, each expert's
// its own, over inputs rotated and quantized to INT8 (ops/moe_experts/stq_rows.h). A pair's rows
// have the same bits in every call.
#include "core/device.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

// Calls of more tokens run in slices whose FP32 sums and activations fit past their own rows in
// `intermediate`, which holds the whole call's; the workspace serves the smaller ones.
constexpr int kOwnTokens = 256;

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The rotated inputs of an up product, then of a down product, with the FP32 sums past each.
struct Space {
    std::size_t up = 0, down = 0, bytes = 0;
};

template <class G>
Space space_of(const RpbhInput& up, const RpbhInput& down, int tokens, int routes) {
    const int pairs = tokens * routes;
    Space space;
    space.up    = ops::stq_expert_input_bytes(tokens, G::latent, up);
    space.down  = ops::stq_expert_input_bytes(pairs, G::width, down);
    space.bytes = std::max(space.up + std::size_t(pairs) * G::width * sizeof(float),
                           space.down + std::size_t(pairs) * G::latent * sizeof(float));
    return space;
}

// The up products of the pairs that have an expert, through the experts' activation.
template <int rows>
__global__ void activate_pairs(const float* sums, const int* ids, B* out, int pairs) {
    const int p = blockIdx.x;
    if (p >= pairs || ids[p] < 0) { return; }
    sums += std::int64_t(p) * rows;
    out += std::int64_t(p) * rows;
    for (int i = int(threadIdx.x); i < rows; i += int(blockDim.x)) {
        out[i] = __float2bfloat16_rn(expert_relu2(sums[i]));
    }
}

// The product rows of the pairs that have an expert, in BF16.
template <int rows>
__global__ void store_pairs(const float* sums, const int* ids, B* out, int pairs) {
    const int p = blockIdx.x;
    if (p >= pairs || ids[p] < 0) { return; }
    sums += std::int64_t(p) * rows;
    out += std::int64_t(p) * rows;
    for (int i = int(threadIdx.x); i < rows; i += int(blockDim.x)) {
        out[i] = __float2bfloat16_rn(sums[i]);
    }
}

} // namespace

template <class G>
std::size_t stq_workspace_bytes(const RpbhInput& up, const RpbhInput& down, int n, int routes) {
    return round256(ops::gguf::moe_routing_bytes(experts, n * routes)) +
           space_of<G>(up, down, std::min(n, kOwnTokens), routes).bytes;
}

template <class G>
void stq_experts(const StqExperts& bank, const void* const* table, int count, const int* ids,
                 const B* input, B* intermediate, B* products, void* workspace, int n, int routes,
                 cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    if (!table) { throw std::logic_error("Mistral 5: STQ experts are reached through a table"); }
    auto* own = static_cast<std::byte*>(workspace) +
                round256(ops::gguf::moe_routing_bytes(experts, n * routes));
    // The most tokens whose rows, sums and inputs the call's `intermediate` holds.
    int slice = n;
    if (n > kOwnTokens) {
        const std::size_t held = std::size_t(n) * routes * width * sizeof(B);
        slice                  = n / 3 / 32 * 32;
        while (slice > kOwnTokens &&
               round256(std::size_t(slice) * routes * width * sizeof(B)) +
                       space_of<G>(bank.up_basis, bank.down_basis, slice, routes).bytes >
                   held) {
            slice -= 32;
        }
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
        const Space space  = space_of<G>(bank.up_basis, bank.down_basis, tokens, routes);
        auto* scratch = tokens <= kOwnTokens ? own
                                             : reinterpret_cast<std::byte*>(intermediate) +
                                                   round256(std::size_t(pairs) * width * sizeof(B));
        auto* sums    = reinterpret_cast<float*>(scratch + space.up);
        const auto rotated = ops::stq_expert_input(input + std::int64_t(first) * latent, tokens,
                                                   latent, bank.up_basis, scratch, stream);
        ops::stq_expert_rows(up, width, latent, bank.up_basis, routing, slots, pairs, rotated,
                             routes, sums, stream);
        activate_pairs<width><<<pairs, 256, 0, stream>>>(sums, own_ids, intermediate, pairs);
        CUDA_CHECK(cudaGetLastError());
        sums = reinterpret_cast<float*>(scratch + space.down);
        const auto middle =
            ops::stq_expert_input(intermediate, pairs, width, bank.down_basis, scratch, stream);
        ops::stq_expert_rows(down, latent, width, bank.down_basis, routing, slots, pairs, middle, 1,
                             sums, stream);
        store_pairs<latent><<<pairs, 256, 0, stream>>>(
            sums, own_ids, products + std::int64_t(first) * routes * latent, pairs);
        CUDA_CHECK(cudaGetLastError());
    }
}

#define NINFER_MISTRAL5_STQ(G)                                                                     \
    template std::size_t stq_workspace_bytes<G>(const RpbhInput&, const RpbhInput&, int, int);     \
    template void stq_experts<G>(const StqExperts&, const void* const*, int, const int*, const B*, \
                                 B*, B*, void*, int, int, cudaStream_t);
NINFER_MISTRAL5_STQ(Nano)
NINFER_MISTRAL5_STQ(Flash)
#undef NINFER_MISTRAL5_STQ

} // namespace ninfer::models::mistral5::kernels

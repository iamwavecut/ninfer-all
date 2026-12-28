// The routed experts of a model converted from a GGUF: ggml blocks of any type the GGUF MoE kernels
// multiply (ops/linear/gguf/ggml_bridge.h), each product over inputs quantized to q8_1 as llama.cpp
// quantizes them. A layer whose experts are both MXFP4 keeps the kernels of experts.cu, which take
// the inputs as they are.
#include "core/device.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

namespace gguf = ops::gguf;

// Calls of more tokens run in slices whose FP32 sums and activations fit past their own rows in
// `intermediate`, which holds the whole call's; the workspace serves the smaller ones.
constexpr int kOwnTokens = 256;
// Calls of up to this many tokens may be faster on the vector kernels (vector_call_pays).
constexpr int kDecodeTokens = 64;

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The activation of an up product, then of a down product, with the FP32 sums past each.
struct Space {
    std::size_t up = 0, down = 0, bytes = 0;
};

template <class G>
Space space_of(int tokens, int routes) {
    const int pairs = tokens * routes;
    Space space;
    space.up    = round256(std::max(gguf::moe_matrix_activation_bytes(G::latent, pairs),
                                    gguf::vector_activation_bytes(G::latent, tokens)));
    space.down  = round256(std::max(gguf::moe_matrix_activation_bytes(G::width, pairs),
                                    gguf::vector_activation_bytes(G::width, pairs)));
    space.bytes = std::max(space.up + std::size_t(pairs) * G::width * sizeof(float),
                           space.down + std::size_t(pairs) * G::latent * sizeof(float));
    return space;
}

// An up product's FP32 sums, or its BF16 rows in place, through the experts' activation, which
// rounds a sum to BF16 first.
template <class T>
__global__ void activate_kernel(const T* in, B* out, std::int64_t values) {
    for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < values;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16_rn(clamped_relu2(float(in[i])));
    }
}

template <class T>
void activate_rows(const T* in, B* out, std::int64_t values, cudaStream_t stream) {
    const int blocks = int(std::min<std::int64_t>((values + 255) / 256, 16384));
    activate_kernel<<<blocks, 256, 0, stream>>>(in, out, values);
    CUDA_CHECK(cudaGetLastError());
}

// One projection of a slice: `Up` from the tokens' inputs to the activated rows, else from those to
// the products.
template <class G, bool Up>
void product(QType format, const void* const* experts, const gguf::MoeRouting& routing, int slots,
             const B* input, B* out, std::byte* activation, float* sums, int tokens, int routes,
             bool matrix, cudaStream_t stream) {
    constexpr int k = Up ? G::latent : G::width, rows = Up ? G::width : G::latent;
    const auto type  = ops::detail::gguf_type(format);
    const int pairs  = tokens * routes;
    const int group  = Up ? routes : 1; // the pairs that share an input row
    const auto shape = gguf_block_shape(format);
    const gguf::MoeTable table{.experts   = experts,
                               .row_bytes = std::int64_t(k) / shape.elements * shape.bytes,
                               .rows      = rows,
                               .k         = k};
    const std::int64_t values = std::int64_t(pairs) * rows;
    if (!matrix) {
        const int columns = Up ? tokens : pairs;
        gguf::quantize_vector_activation(input, k, columns, nullptr, activation, stream,
                                         gguf::vector_activation_transposed(type, columns));
        gguf::moe_vector_product(type, table, routing, slots, group, routes, activation, columns,
                                 gguf::MoeOutput{.bf16 = out}, gguf::moe_columns(tokens), stream);
        if (Up) { activate_rows(out, out, values, stream); }
        return;
    }
    gguf::quantize_moe_matrix_activation(gguf::moe_matrix_activation(type, k, false), input,
                                         routing, pairs, group, activation, stream);
    gguf::moe_matrix_product(type, table, routing, slots, pairs, false, activation, sums, stream);
    if (Up) {
        activate_rows(sums, out, values, stream);
    } else {
        gguf::store_plane(sums, rows, rows, pairs,
                          gguf::VectorOutput{.bf16 = out, .column_stride = rows}, stream);
    }
}

// Whether a decode call's two products take no longer on the vector kernels than on the matrix
// kernel, as gguf::moe_vector_call_pays decides it for experts with a gate.
bool vector_call_pays(gguf::GgmlType up, gguf::GgmlType down, int latent, int width, int pairs) {
    const auto bytes = [](gguf::GgmlType type) {
        const auto block = gguf::block_shape(type);
        return double(block.bytes) / double(block.elements);
    };
    return bytes(up) * gguf::moe_vector_matrix_ratio(up, latent, pairs, experts) +
               bytes(down) * gguf::moe_vector_matrix_ratio(down, width, pairs, experts) <=
           bytes(up) + bytes(down);
}

} // namespace

template <class G>
std::size_t gguf_workspace_bytes(int n, int routes) {
    return round256(gguf::moe_routing_bytes(experts, n * routes)) +
           space_of<G>(std::min(n, kOwnTokens), routes).bytes;
}

template <class G>
void gguf_experts(const Layer& l, const void* const* table, int count, const int* ids,
                  const B* input, B* intermediate, B* products, void* workspace, int n, int routes,
                  cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    if (!table) { throw std::logic_error("Mistral 5: GGUF experts are reached through a table"); }
    const auto up   = ops::detail::gguf_type(l.up_format),
               down = ops::detail::gguf_type(l.down_format);
    auto* own =
        static_cast<std::byte*>(workspace) + round256(gguf::moe_routing_bytes(experts, n * routes));
    // The most tokens whose rows, sums and activations the call's `intermediate` holds.
    int slice = n;
    if (n > kOwnTokens) {
        const std::size_t held = std::size_t(n) * routes * width * sizeof(B);
        slice                  = n / 2 / 32 * 32;
        while (slice > kOwnTokens && round256(std::size_t(slice) * routes * width * sizeof(B)) +
                                             space_of<G>(slice, routes).bytes >
                                         held) {
            slice -= 32;
        }
        slice = std::max(slice, kOwnTokens);
    }
    for (int first = 0; first < n; first += slice) {
        const int tokens = std::min(slice, n - first), pairs = tokens * routes;
        const int slots    = std::min(pairs, count);
        const auto routing = gguf::moe_sort_routes(ids + std::int64_t(first) * routes, pairs, count,
                                                   workspace, stream);
        const Space space  = space_of<G>(tokens, routes);
        auto* scratch = tokens <= kOwnTokens ? own
                                             : reinterpret_cast<std::byte*>(intermediate) +
                                                   round256(std::size_t(pairs) * width * sizeof(B));
        // The vector kernels alone leave the rows of the pairs without an expert as they were, as
        // the two stages of a narrow call need. The choice counts the layer's experts and the
        // whole call's pairs, so a device that holds a part of the experts computes a pair as one
        // that holds them all.
        const bool vectors =
            n * routes < grouped_pairs ||
            (tokens <= kDecodeTokens && vector_call_pays(up, down, latent, width, pairs));
        const auto matrix = [&](gguf::GgmlType type, int rows, int k, bool first_product) {
            return !vectors && gguf::moe_matrix_supported(type, rows, k, false, false) &&
                   (type != gguf::GgmlType::IQ1_M ||
                    gguf::iq1m_moe_matrix_pays(first_product, pairs, experts));
        };
        product<G, true>(l.up_format, table, routing, slots, input + std::int64_t(first) * latent,
                         intermediate, scratch, reinterpret_cast<float*>(scratch + space.up),
                         tokens, routes, matrix(up, width, latent, true), stream);
        product<G, false>(l.down_format, table + 3 * std::int64_t(count), routing, slots,
                          intermediate, products + std::int64_t(first) * routes * latent, scratch,
                          reinterpret_cast<float*>(scratch + space.down), tokens, routes,
                          matrix(down, latent, width, false), stream);
    }
}

#define NINFER_MISTRAL5_GGUF(G)                                                                    \
    template std::size_t gguf_workspace_bytes<G>(int, int);                                        \
    template void gguf_experts<G>(const Layer&, const void* const*, int, const int*, const B*, B*, \
                                  B*, void*, int, int, cudaStream_t);
NINFER_MISTRAL5_GGUF(Nano)
NINFER_MISTRAL5_GGUF(Flash)
#undef NINFER_MISTRAL5_GGUF

} // namespace ninfer::models::mistral5::kernels

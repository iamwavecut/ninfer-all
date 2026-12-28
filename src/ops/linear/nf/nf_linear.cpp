// ninfer::ops - NF*_FP16 rows as an ops::linear matrix (contract in ops/linear/nf/nf_linear.h).
#include "ops/linear/nf/nf_linear.h"

#include "core/device_launch.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/nf/nf_plain.h"
#include "ops/linear/nf/nf_rows.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::detail {
namespace {

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

NfMatrix matrix(const Weight& w) { return {w.qdata, w.scales, w.qtype, w.n, w.k}; }

void wide(const Tensor& x, const NfLinearProduct& p, WorkspaceArena& workspace,
          cudaStream_t stream) {
    const auto scope    = workspace.scope();
    const NfMatrix m    = matrix(*p.weight);
    const std::size_t t = std::size_t(x.ne[1]);
    auto* plain         = static_cast<__nv_bfloat16*>(
        workspace.alloc_bytes(std::size_t(m.rows) * std::size_t(m.k) * 2).data);
    nf_write_plain(m, plain, stream);
    const std::array<std::uint64_t, 2> shape{std::uint64_t(m.rows), std::uint64_t(m.k)};
    WeightParent parent;
    parent.geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
    parent.data     = reinterpret_cast<const std::byte*>(plain);
    const WeightView view{{shape.begin(), shape.end()}, {{&parent, 0, parent.geometry.elements}}};
    const Weight dense = native_weight(view);
    if (p.row == 0 && p.out->ne[0] == m.rows) {
        ops::linear(x, dense, *p.out, LinearPolicy::A16Only, workspace, stream);
        return;
    }
    const std::size_t element = dtype_size(p.out->dtype);
    Tensor rows               = workspace.alloc(p.out->dtype, {m.rows, x.ne[1]});
    ops::linear(x, dense, rows, LinearPolicy::A16Only, workspace, stream);
    CUDA_CHECK(cudaMemcpy2DAsync(
        static_cast<std::byte*>(p.out->data) + std::size_t(p.row) * element,
        std::size_t(p.out->ne[0]) * element, rows.data, std::size_t(m.rows) * element,
        std::size_t(m.rows) * element, t, cudaMemcpyDeviceToDevice, stream));
}

// The products of all T columns, kNfColumns a launch.
void narrow(std::span<NfProduct> products, int columns, cudaStream_t stream) {
    for (int at = 0; at < columns; at += kNfColumns) {
        const int n = std::min(kNfColumns, columns - at);
        nf_rows(products, n, stream);
        for (NfProduct& p : products) {
            p.x += std::int64_t(n) * p.matrix.k;
            p.out += n * p.out_stride;
        }
    }
}

} // namespace

std::size_t nf_linear_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t max_tokens) {
    const std::size_t n = std::size_t(rows), t = std::size_t(max_tokens);
    const std::size_t few = std::min(t, std::size_t(kNfVectorColumns));
    std::size_t bytes =
        aligned(few * std::size_t(k) * 4) + aligned(few * n * 4) + aligned(few * n * 2);
    if (max_tokens > kNfVectorColumns) {
        bytes = std::max(
            bytes, aligned(n * std::size_t(k) * 2) + aligned(n * t * 4) +
                       linear_workspace_capacity_bytes(QType::BF16, rows, k, LinearPolicy::A16Only,
                                                       kNfVectorColumns + 1, max_tokens));
    }
    return bytes;
}

void nf_linear(const Tensor& x, std::span<const NfLinearProduct> products,
               WorkspaceArena& workspace, cudaStream_t stream) {
    if (products.empty()) { return; }
    const std::int32_t k = x.ne[0], t = x.ne[1];
    if (k % 256 != 0) {
        throw std::invalid_argument("linear: NF rows over a multiple of 256 columns");
    }
    if (t > kNfVectorColumns) {
        for (const NfLinearProduct& p : products) { wide(x, p, workspace, stream); }
        return;
    }
    const auto scope = workspace.scope();
    auto* lanes      = static_cast<float*>(
        workspace.alloc_bytes(std::size_t(t) * std::size_t(k) * sizeof(float)).data);
    nf_lane_order(static_cast<const __nv_bfloat16*>(x.data), k, t, lanes, stream);
    std::vector<NfProduct> direct;
    for (const NfLinearProduct& p : products) {
        NfProduct product;
        product.matrix     = matrix(*p.weight);
        product.x          = lanes;
        product.out_stride = p.out->ne[0];
        if (p.out->dtype == DType::FP32) {
            product.out = static_cast<float*>(p.out->data) + p.row;
            direct.push_back(product);
            continue;
        }
        const auto part         = workspace.scope();
        const std::int64_t rows = p.weight->n, cells = rows * t;
        product.out = static_cast<float*>(workspace.alloc_bytes(std::size_t(cells) * 4).data);
        product.out_stride = rows;
        const float* whole = product.out;
        narrow({&product, 1}, t, stream);
        if (p.row == 0 && p.out->ne[0] == rows) {
            nf_round(whole, cells, static_cast<__nv_bfloat16*>(p.out->data), stream);
            continue;
        }
        auto* rounded =
            static_cast<__nv_bfloat16*>(workspace.alloc_bytes(std::size_t(cells) * 2).data);
        nf_round(whole, cells, rounded, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<__nv_bfloat16*>(p.out->data) + p.row,
                                     std::size_t(p.out->ne[0]) * 2, rounded, std::size_t(rows) * 2,
                                     std::size_t(rows) * 2, std::size_t(t),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    if (!direct.empty()) { narrow(direct, t, stream); }
}

} // namespace ninfer::ops::detail

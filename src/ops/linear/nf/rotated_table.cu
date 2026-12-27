// ninfer::ops - token rows of a table in mixed formats (contract in ops/linear/nf/rotated_table.h):
// a block of 256 threads decodes a row into shared memory and turns it back to the plain basis.
#include "ops/linear/nf/rotated_table.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/linear/nf/nf_decode.cuh"
#include "ops/moe_experts/tcq_decode.cuh"
#include "ops/rotation/hadamard_mix.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {

// A part as the kernel reads it: `bits` of an NF code or of a TCQ step.
struct Part {
    const void* codes;
    const void* scales;
    int bits, group; // columns of an NF scale; 0 for TCQ, -1 for BF16
    int end;         // its first row after the last
};

struct Call {
    Part parts[kMostTableParts];
    const std::int32_t* rows;
    const tcq::Table* trellis;
    HadamardMix basis;
};

template <class R>
__global__ void __launch_bounds__(mixed::kThreads)
    table_rows_kernel(Call c, const std::int32_t* ids, float* out, std::int64_t ld) {
    ninfer::pdl::arch_enter();
    __shared__ typename R::Shared v;
    const int thread = int(threadIdx.x);
    int row = c.rows[ids[blockIdx.x]], first = 0;
    const Part* part = c.parts;
    while (row >= part->end) { first = (part++)->end; }
    row -= first;
    float* to = out + blockIdx.x * ld;
    if (part->group < 0) {
        const auto* from =
            static_cast<const __nv_bfloat16*>(part->codes) + std::int64_t(row) * R::kK;
        for (int i = thread; i < R::kK; i += mixed::kThreads) { to[i] = __bfloat162float(from[i]); }
        return;
    }
    const auto* scales = static_cast<const __half*>(part->scales);
    if (part->group > 0) {
        const auto put = [&](auto bits) {
            constexpr int B = decltype(bits)::value;
            const auto* codes =
                static_cast<const std::uint8_t*>(part->codes) + std::int64_t(row) * (R::kK / 8 * B);
            const auto* scale = scales + std::int64_t(row) * (R::kK / part->group);
            // Eight codes a time: B bytes.
            for (int i = thread; i < R::kK / 8; i += mixed::kThreads) {
                std::uint64_t word = 0;
#pragma unroll
                for (int b = 0; b < B; ++b) { word |= std::uint64_t(codes[i * B + b]) << (8 * b); }
                const float by = __half2float(scale[i * 8 / part->group]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[R::place(i * 8 + j)] =
                        nf::centroid<B>(int(word >> (B * j)) & ((1 << B) - 1)) * by;
                }
            }
        };
        switch (part->bits) {
        case 3:
            put(std::integral_constant<int, 3>{});
            break;
        case 4:
            put(std::integral_constant<int, 4>{});
            break;
        default:
            put(std::integral_constant<int, 5>{});
            break;
        }
    } else {
        const int rate = part->bits, halves = tcq::kSteps * rate / 16;
        const auto* codes = static_cast<const std::uint16_t*>(part->codes) +
                            std::int64_t(row) * (R::kK / tcq::kColumns) * halves;
        const float by    = __half2float(scales[row]) * tcq::kUnit;
        for (int i = thread; i < R::kK / 4; i += mixed::kThreads) {
            const auto* trellis = codes + i / tcq::kSteps * halves;
            const int end = rate * (i % tcq::kSteps + 1), last = (end - 1) / 16;
            // The step's window: its last bits in halfword `last`, the first ones in the one
            // before.
            const std::uint32_t both =
                __byte_perm(trellis[last], trellis[last == 0 ? halves - 1 : last - 1], 0x4501);
            const std::uint32_t four = tcq::codes(*c.trellis, both >> (16 * (last + 1) - end));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[R::place(i * 4 + j)] = float(std::int8_t(four >> (8 * j))) * by;
            }
        }
    }
    __syncthreads();
    R::back(v, c.basis, thread, [&](int i, float value) { to[i] = value; });
}

} // namespace

void rotated_table_rows(const RotatedTable& table, const std::int32_t* ids, int n, float* out,
                        std::int64_t ld, cudaStream_t stream) {
    if (n < 0 || table.count <= 0 || table.count > kMostTableParts || table.rows == nullptr ||
        ld < table.basis.k || table.basis.signs == nullptr ||
        !hadamard_mix_supported(table.basis.k, table.basis.blocks)) {
        throw std::invalid_argument(
            "rotated_table_rows: a table of one to four parts in its basis");
    }
    if (n == 0) { return; }
    Call c{{}, table.rows, static_cast<const tcq::Table*>(table.trellis_codes), table.basis};
    int end = 0;
    for (int i = 0; i < table.count; ++i) {
        const auto& part = table.parts[i];
        const bool plain = part.format == QType::BF16;
        if (part.codes == nullptr || part.rows < 0 || (!plain && part.scales == nullptr) ||
            (!plain && !is_nf(part.format) && !is_tcq(part.format)) ||
            (is_tcq(part.format) && table.trellis_codes == nullptr)) {
            throw std::invalid_argument("rotated_table_rows: NF, TCQ or BF16 parts");
        }
        end += part.rows;
        c.parts[i] = {part.codes, part.scales,
                      std::max(nf_bits(part.format), tcq_rate(part.format)),
                      plain                ? -1
                      : is_nf(part.format) ? nf_group(part.format)
                                           : 0,
                      end};
    }
    mixed::with_row(table.basis, [&](auto row) {
        pdl::launch_arch(n, mixed::kThreads, 0, stream, table_rows_kernel<decltype(row)>, c, ids,
                         out, ld);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops

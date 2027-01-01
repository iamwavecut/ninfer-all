// The device copies of a DFlash2 selector's two codebooks: where the free memory holds them, the
// operands move to copies with the same rows; where it does not, both stay in mapped host memory.
#include "models/dflash2/codebooks.h"

#include "core/device.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

} // namespace

int main() {
    int devices      = 0;
    const auto found = cudaGetDeviceCount(&devices);
    if (ninfer::test::cuda_unavailable(found) || (found == cudaSuccess && devices == 0)) {
        return 77;
    }
    // An odd row count, so that the second copy starts behind padding.
    constexpr std::size_t count = 4099 * 256 + 1, bytes = count * sizeof(std::uint16_t);
    std::uint16_t *host[2] = {}, *mapped[2] = {};
    for (int table = 0; table < 2; ++table) {
        CUDA_CHECK(cudaHostAlloc(&host[table], bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&mapped[table], host[table], 0));
        for (std::size_t i = 0; i < count; ++i) {
            host[table][i] = static_cast<std::uint16_t>(i * 40503U + 7U * table);
        }
    }
    void *predecessor = mapped[0], *successor = mapped[1];
    ninfer::models::dflash2::DeviceCodebooks codebooks;

    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    expect(!codebooks.place(predecessor, successor, bytes, free), "no room beside the reserve");
    expect(predecessor == mapped[0] && successor == mapped[1] && codebooks.bytes() == 0,
           "the tables stay in host memory");

    if (free < 2 * bytes + codebooks.kSpareBytes + (std::size_t(64) << 20)) { return 77; }
    expect(codebooks.place(predecessor, successor, bytes, 0), "room for both tables");
    expect(predecessor != mapped[0] && successor != mapped[1] && codebooks.bytes() >= 2 * bytes,
           "the operands point at the copies");
    for (int table = 0; table < 2; ++table) {
        std::vector<std::uint16_t> read(count);
        CUDA_CHECK(cudaMemcpy(read.data(), table == 0 ? predecessor : successor, bytes,
                              cudaMemcpyDeviceToHost));
        expect(std::equal(read.begin(), read.end(), host[table]), "the copy has the table's rows");
        CUDA_CHECK(cudaFreeHost(host[table]));
    }
    if (failures == 0) { std::cout << "OK DFlash2 codebooks: host memory, device copies\n"; }
    return failures == 0 ? 0 : 1;
}

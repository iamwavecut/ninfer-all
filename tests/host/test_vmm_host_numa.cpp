// Host-only validation of the HOST_NUMA allocation descriptor. Driver calls are syntax-checked
// separately; this test needs no CUDA device or driver.

#include "core/vmm.h"

#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

int failures = 0;

void expect(bool condition, const char* label) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", label);
        ++failures;
    }
}

} // namespace

int main() {
    using ninfer::vmm::HostNumaAllocation;
    constexpr std::size_t granule = 2U << 20;

    const HostNumaAllocation host{1, granule};
    expect(host.valid(), "a known node and granularity are valid");
    expect(host.accepts(granule), "one granule is accepted");
    expect(host.accepts(4 * granule), "a granule multiple is accepted");
    expect(!host.accepts(0), "zero bytes are rejected");
    expect(!host.accepts(granule / 2), "a partial granule is rejected");
    expect(!host.accepts(3 * granule / 2), "a nonmultiple is rejected");

    const HostNumaAllocation unknown_node{-1, granule};
    expect(!unknown_node.valid(), "an unknown node is invalid");
    expect(!unknown_node.accepts(granule), "an unknown node cannot accept bytes");

    const HostNumaAllocation unknown_granularity{0, 0};
    expect(!unknown_granularity.valid(), "an unknown granularity is invalid");
    expect(!unknown_granularity.accepts(granule), "an unknown granularity cannot accept bytes");

    bool zero_rejected = false;
    try {
        ninfer::HostNumaRegion region(0, 0, host);
    } catch (const std::invalid_argument&) { zero_rejected = true; }
    expect(zero_rejected, "a zero-sized host region is rejected before driver initialization");
    bool overflow_rejected = false;
    try {
        ninfer::HostNumaRegion region(std::numeric_limits<std::size_t>::max(), 0, host);
    } catch (const ninfer::HostNumaAllocationFailed&) { overflow_rejected = true; }
    expect(overflow_rejected, "host region alignment overflow is rejected before driver initialization");

    if (failures == 0) { std::printf("OK vmm host NUMA validation: all checks passed\n"); }
    return failures == 0 ? 0 : 1;
}

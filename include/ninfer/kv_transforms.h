#pragma once

namespace ninfer {

// Optional transforms for the unrotated 128-wide, full-attention KV planes.
enum class KvCenter { Off, Keys, Values, Both };
struct KvTransforms {
    int hadamard = 0; // signed Walsh-Hadamard block width, or zero to keep the native basis
    KvCenter center = KvCenter::Off;

    [[nodiscard]] bool keys() const { return center == KvCenter::Keys || center == KvCenter::Both; }
    [[nodiscard]] bool values() const { return center == KvCenter::Values || center == KvCenter::Both; }
};

} // namespace ninfer

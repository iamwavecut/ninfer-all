#pragma once

#include <memory>

namespace ninfer::ops {

// A fresh scope holds one Engine's routes or a calibration's scratch table. A worker
// inherits a snapshot of the installed profiles when it starts. Scopes nest on a thread.
class DeviceRouteScope {
public:
    struct Profiles;
    using Snapshot = std::shared_ptr<Profiles>;

    DeviceRouteScope();
    explicit DeviceRouteScope(Snapshot profiles);
    ~DeviceRouteScope();
    DeviceRouteScope(const DeviceRouteScope&) = delete;
    DeviceRouteScope& operator=(const DeviceRouteScope&) = delete;
    [[nodiscard]] static Snapshot capture();

private:
    Snapshot previous_;
};
} // namespace ninfer::ops

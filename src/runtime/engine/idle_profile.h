#pragma once

#include "core/work_observer.h"
#include "core/replay_observation.h"
#include "ops/common/device_route_scope.h"

#include <filesystem>
#include <cstdint>
#include <memory>
#include <span>

namespace ninfer {
class RequestActivity;
}

namespace ninfer::calibration {
struct RouteEnvironment;
}

namespace ninfer::runtime {

// One owner per Engine. The worker publishes quiescence while holding the
// admission lock. Neither ingress nor a worker waits for the trial thread.
class IdleProfile final : public WorkObserver {
public:
    IdleProfile();
    ~IdleProfile() override;
    void enable(std::span<const int> devices, bool requested, bool graphs) noexcept;
    void configure(const calibration::RouteEnvironment& env, const std::filesystem::path& path,
                   bool stable) noexcept;
    const std::atomic<bool>* collecting() const noexcept;
    void start() noexcept;
    std::shared_ptr<RequestActivity> begin_ingress() const;
    void stop() noexcept;
    void park(bool ready) noexcept;
    int select(WorkShape shape, unsigned calls) noexcept override;

    static inline thread_local IdleProfile* bound = nullptr;
    IdleProfile* observer() noexcept { return impl_ ? this : nullptr; }

    struct Admission {
        explicit Admission(IdleProfile& owner) noexcept;
        ~Admission();
        Admission(const Admission&) = delete;
        IdleProfile& owner;
    };

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::uint64_t registered_ = 0;
};

struct IdleBinding {
    explicit IdleBinding(IdleProfile* owner)
        : previous(std::exchange(IdleProfile::bound, owner)), scope(owner) {
        replay_enabled = owner ? owner->collecting() : nullptr;
        ops::bind_kernel_work_observer(owner);
    }
    ~IdleBinding() {
        replay_enabled = previous_replay;
        ops::bind_kernel_work_observer(scope.previous);
        IdleProfile::bound = previous;
    }
    IdleProfile* previous;
    WorkScope scope;
    const std::atomic<bool>* previous_replay = replay_enabled;
};

} // namespace ninfer::runtime

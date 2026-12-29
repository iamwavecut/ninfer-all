#pragma once

#include "core/device_buffer.h"

#include <cuda_runtime.h>

#include <functional>
#include <memory>

namespace ninfer {

struct WorkTrace;

// Only a graph allocation before submission can be retried as eager work.
struct GraphMemoryExhausted : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    // Insert this captured work in an IF node of the stream's current capture.
    void append_if(cudaStream_t stream,
                   const std::function<void(cudaGraphConditionalHandle)>& set_condition) const;
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphExecutable;
    std::shared_ptr<WorkTrace> work_;
    cudaGraph_t graph_ = nullptr;
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    // Install or rebind before any part of the call launches. False retires this shape.
    // prepare can capture the definition and any of its conditional children.
    [[nodiscard]] bool install(const DecodeGraphDefinition& definition, bool allow_eager,
                               const std::function<void()>& prepare = {});
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    std::shared_ptr<WorkTrace> work_;
    cudaGraphExec_t exec_ = nullptr;
};

} // namespace ninfer

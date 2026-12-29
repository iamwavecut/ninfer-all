#include "core/decode_graph.h"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/graph_branch.h"
#include "core/device_wait.h"
#include "core/nvtx.h"
#include "core/work_observer.h"
#include "core/replay_observation.h"

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_cuda_error("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(cudaGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_cuda_error("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

void check_graph_allocation(cudaError_t status, const char* op) {
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        throw GraphMemoryExhausted(std::string(op) + " ran out of device memory");
    }
    CUDA_CHECK(status);
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : work_(std::move(other.work_)), graph_(other.graph_) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    work_ = std::move(other.work_);
    graph_ = other.graph_;

    other.graph_ = nullptr;
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();

    // A trace allocation failure must not turn a capture into eager demand.
    // Allocate the retained copy only for a definition with observed work.
    std::optional<WorkTrace> trace;
    if (WorkObserver::current) { trace.emplace(); }
    check_graph_allocation(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                           "cudaStreamBeginCapture");

    auto* previous = std::exchange(WorkObserver::capture, trace ? &*trace : nullptr);
    try {
        body();
    } catch (...) {
        WorkObserver::capture = previous;
        discard_capture(stream);
        throw;
    }

    WorkObserver::capture = previous;
    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        destroy_graph(graph);
        check_graph_allocation(err, "cudaStreamEndCapture");
    }

    graph_ = graph;
    if (trace && trace->size) {
        try { work_ = std::make_shared<WorkTrace>(*trace); } catch (const std::bad_alloc&) {}
    }
}

void DecodeGraphDefinition::append_if(
    cudaStream_t stream,
    const std::function<void(cudaGraphConditionalHandle)>& set_condition) const {
    cudaStreamCaptureStatus status;
    cudaGraph_t parent = nullptr;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &parent));
    if (status != cudaStreamCaptureStatusActive || !ready()) {
        throw std::logic_error("conditional CUDA graph requires a body and an active capture");
    }
    cudaGraphConditionalHandle handle;
    check_graph_allocation(cudaGraphConditionalHandleCreate(&handle, parent),
                           "cudaGraphConditionalHandleCreate");
    set_condition(handle);
    const auto dependencies = capture_dependencies(stream);
    cudaGraphNodeParams params{};
    params.type               = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type   = cudaGraphCondTypeIf;
    params.conditional.size   = 1;
    cudaGraphNode_t node, child;
#if CUDART_VERSION >= 13000
    check_graph_allocation(
        cudaGraphAddNode(&node, parent, dependencies.nodes.data(),
                         dependencies.edges.empty() ? nullptr : dependencies.edges.data(),
                         dependencies.nodes.size(), &params),
        "cudaGraphAddNode");
#else
    check_graph_allocation(cudaGraphAddNode(&node, parent, dependencies.nodes.data(),
                                            dependencies.nodes.size(), &params),
                           "cudaGraphAddNode");
#endif
    check_graph_allocation(
        cudaGraphAddChildGraphNode(&child, params.conditional.phGraph_out[0], nullptr, 0, graph_),
        "cudaGraphAddChildGraphNode");
    set_capture_dependencies(stream, {{node}, {}});
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept {
    work_.reset();
    destroy_graph(graph_);
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : work_(std::move(other.work_)), exec_(other.exec_) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    work_ = std::move(other.work_);
    exec_       = other.exec_;
    other.exec_ = nullptr;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

    cudaGraphExec_t exec  = nullptr;
    const cudaError_t err = cudaGraphInstantiate(&exec, definition.graph_, 0);
    if (err != cudaSuccess) {
        destroy_graph_exec(exec);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw GraphMemoryExhausted(std::string("cudaGraphInstantiate failed: ") +
                                       cudaGetErrorString(err));
        }
        CUDA_CHECK(err);
    }
    exec_ = exec;
    work_ = definition.work_;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = cudaGraphExecUpdate(exec_, definition.graph_, &result);
    if (err == cudaSuccess && result.result == cudaGraphExecUpdateSuccess) {
        work_ = definition.work_;
        return;
    }
    // A definition whose nodes differ from the executable's cannot be installed in place. Profiles
    // share an executable when their planned launches match, but a library call can still capture
    // other kernels than the planner foresaw (cuBLAS chooses its kernels per call, which sm_70's wide
    // projections use), so the executable is instantiated from the definition instead. The failed
    // update leaves the executable as it was and its error is not sticky.
    if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        throw GraphMemoryExhausted("cudaGraphExecUpdate ran out of device memory");
    }
    if (err == cudaErrorGraphExecUpdateFailure) {
        (void)cudaGetLastError();
        instantiate(definition);
        return;
    }
    throw std::runtime_error("CUDA Graph executable update failed: " +
                             std::string(cudaGetErrorName(err)) + " (update result " +
                             std::to_string(static_cast<int>(result.result)) + ")");
}

bool DecodeGraphExecutable::install(const DecodeGraphDefinition& definition, bool allow_eager,
                                    const std::function<void()>& prepare) {
    try {
        if (prepare) { prepare(); }
        if (ready()) {
            update(definition);
        } else {
            instantiate(definition);
        }
        return true;
    } catch (const GraphMemoryExhausted&) {
        if (!allow_eager) { throw; }
        reset();
        return false;
    }
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    check_graph_allocation(cudaGraphUpload(exec_, stream), "cudaGraphUpload");
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    CUDA_CHECK(ninfer::launch_graph(exec_, stream));
    if (work_ && WorkObserver::current && !WorkObserver::capture && replay_observed()) {
        const auto previous = std::exchange(observing_replay, true);
        for (unsigned i = 0; i < work_->size; ++i) {
            const auto& entry = work_->entries[i];
            WorkObserver::current->select(entry.shape, entry.count);
        }
        observing_replay = previous;
    }
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept {
    work_.reset();
    destroy_graph_exec(exec_);
}

} // namespace ninfer

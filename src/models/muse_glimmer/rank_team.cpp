#include "ops/common/device_route_scope.h"
#include "models/muse_glimmer/rank_team.h"

#include "core/device_launch.h"

#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer::models::muse_glimmer {

RankTeam::RankTeam(const DeviceContext& context, const TensorParallelExchangeOptions& exchange,
                   std::size_t gather_bytes)
    : context_(context) {
    const std::size_t ranks = context.size();
    if (ranks < 2) { throw std::invalid_argument("a rank team needs two ranks or more"); }
    for (std::size_t r = 0; r < ranks; ++r) { streams_.push_back(context.rank(r).stream); }
    exchange_ = std::make_unique<TensorParallelExchange>(context, exchange);
    for (auto& kind : events_.marks) {
        kind.resize(ranks);
        for (std::size_t r = 0; r < ranks; ++r) {
            const RankBinding bind(context, r);
            for (cudaEvent_t& event : kind[r]) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
        }
    }
    pending_.assign(ranks, nullptr);
    votes_.assign(ranks, 0);
    recorders_.assign(ranks, 0);
    gather_bytes_.assign(ranks, 0);
    for (std::size_t r = 1; gather_bytes != 0 && r < ranks; ++r) {
        gather_links_.emplace_back(context, r, 0, StageLinkOptions{.slot_bytes = gather_bytes});
    }
    // Rank zero is the caller. Count binding as the team's first job so that a
    // worker's CUDA startup failure reaches the constructor before any dispatch.
    done_ = 1;
    threads_.reserve(ranks - 1);
    for (std::size_t r = 1; r < ranks; ++r) {
        threads_.start([this, r, profiles = ops::DeviceRouteScope::capture()] {
            std::optional<ops::DeviceRouteScope> routes;
            std::optional<RankBinding> bind;
            try {
                routes.emplace(profiles);
                bind.emplace(context_, r);
            } catch (...) {
                finish(std::current_exception());
                return;
            }
            finish(nullptr);
            work_loop(r);
        });
    }
    std::unique_lock lock(mutex_);
    finished_.wait(lock, [&] { return done_ == ranks; });
    if (error_) { std::rethrow_exception(error_); }
}

RankTeam::~RankTeam() = default;

RankTeam::Events::~Events() {
    for (std::size_t r = 0; r < context.size(); ++r) {
        if (marks.front().size() <= r) { break; }
        std::optional<RankBinding> bind;
        try {
            bind.emplace(context, r);
        } catch (...) {
            // A failed CUDA context must not replace the original startup error.
        }
        for (auto& kind : marks) {
            if (kind.size() <= r) { break; }
            for (cudaEvent_t event : kind[r]) {
                if (event != nullptr) { (void)cudaEventDestroy(event); }
            }
        }
    }
}

void RankTeam::work_loop(std::size_t rank) {
    std::uint64_t seen = 0;
    for (;;) {
        const std::function<void(std::size_t)>* work = nullptr;
        {
            std::unique_lock lock(mutex_);
            jobs_.wait(lock, [&] { return stop_ || job_ != seen; });
            if (stop_) { return; }
            seen = job_;
            work = work_;
        }
        std::exception_ptr error;
        try {
            (*work)(rank);
        } catch (const Aborted&) {
        } catch (...) { error = std::current_exception(); }
        finish(error);
    }
}

void RankTeam::finish(std::exception_ptr error) {
    const std::lock_guard lock(mutex_);
    if (error) {
        if (!error_) { error_ = error; }
        failed_ = true;
        meeting_.notify_all();
    }
    if (++done_ == ranks()) { finished_.notify_all(); }
}

void RankTeam::run(const std::function<void(std::size_t)>& work) {
    {
        const std::lock_guard lock(mutex_);
        work_    = &work;
        done_    = 0;
        arrived_ = 0;
        failed_  = false;
        error_   = nullptr;
        ++job_;
    }
    jobs_.notify_all();
    std::exception_ptr error;
    try {
        const RankBinding bind(context_, 0);
        work(0);
    } catch (const Aborted&) {
    } catch (...) { error = std::current_exception(); }
    finish(error);
    std::unique_lock lock(mutex_);
    finished_.wait(lock, [&] { return done_ == ranks(); });
    work_ = nullptr;
    if (error_) { std::rethrow_exception(error_); }
}

void RankTeam::record(std::size_t rank, const std::function<void()>& work) {
    const std::lock_guard turn(recording_);
    recorders_[rank] = 1;
    try {
        work();
    } catch (...) {
        recorders_[rank] = 0;
        throw;
    }
    recorders_[rank] = 0;
}

void RankTeam::meet(std::size_t rank, const std::function<void()>& once) {
    std::unique_lock lock(mutex_);
    if (failed_) { throw Aborted{}; }
    const std::uint64_t meeting = meetings_;
    if (++arrived_ == ranks()) {
        arrived_ = 0;
        if (once) {
            try {
                once();
            } catch (...) {
                failed_ = true;
                meeting_.notify_all();
                throw;
            }
        }
        ++meetings_;
        meeting_.notify_all();
        return;
    }
    // Another rank records until this one goes on.
    const bool records = recorders_[rank] != 0;
    if (records) { recording_.unlock(); }
    meeting_.wait(lock, [&] { return meetings_ != meeting || failed_; });
    const bool met = meetings_ != meeting;
    lock.unlock();
    if (records) { recording_.lock(); }
    if (!met) { throw Aborted{}; }
}

bool RankTeam::all(std::size_t rank, bool value) {
    votes_[rank] = value ? 1 : 0;
    bool result  = true;
    meet(rank, [&] {
        for (const char vote : votes_) { result = result && vote != 0; }
        votes_.assign(ranks(), char(result ? 1 : 0));
    });
    // Every rank reads the outcome the meeting wrote before the next one can change it.
    return votes_[rank] != 0;
}

float* RankTeam::partial(std::size_t rank) const {
    return exchange_->partial(rank, exchanges_ % TensorParallelExchange::kSlots);
}

void RankTeam::exchange(std::size_t rank, float* out, std::int64_t count,
                        std::size_t contributors, TensorParallelPartials partials) {
    sum(rank, out, count, contributors, TensorParallelSum::StoreFp32, partials);
}

void RankTeam::exchange(std::size_t rank, __nv_bfloat16* out, std::int64_t count,
                        std::size_t contributors) {
    sum(rank, out, count, contributors, TensorParallelSum::StoreBf16,
        TensorParallelPartials::Fp32);
}

void RankTeam::sum(std::size_t rank, void* out, std::int64_t count, std::size_t contributors,
                   TensorParallelSum kind, TensorParallelPartials partials) {
    pending_[rank] = out;
    meet(rank, [&] {
        const std::size_t slot  = exchanges_ % TensorParallelExchange::kSlots;
        const std::size_t bytes = std::size_t(count) * sizeof(float);
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->publish(r, slot, r < contributors ? bytes : 0, pending_[r], stream(r), kind,
                               {}, partials);
        }
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->reduce(r, slot, pending_[r], count, contributors, stream(r), kind, {},
                              partials);
        }
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->complete(r, slot, pending_[r], count, stream(r), kind, {}, partials);
        }
        ++exchanges_;
    });
}

void RankTeam::exchange_piece(std::size_t rank, TensorParallelPiece piece, float* out,
                              std::int64_t count, std::size_t contributors,
                              TensorParallelPartials partials, bool last) {
    pending_[rank] = out;
    meet(rank, [&] {
        const std::size_t slot  = exchanges_ % TensorParallelExchange::kSlots;
        const std::size_t bytes = std::size_t(count) * sizeof(float);
        constexpr auto sum      = TensorParallelSum::StoreFp32;
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->publish_piece(r, slot, r < contributors ? bytes : 0, pending_[r], stream(r),
                                     sum, piece, partials);
        }
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            exchange_->reduce(r, slot, pending_[r], count, contributors, exchange_->side_stream(r),
                              sum, piece, partials);
        }
        for (std::size_t r = 0; r < ranks(); ++r) {
            const RankBinding bind(context_, r);
            const cudaStream_t side = exchange_->side_stream(r);
            exchange_->complete(r, slot, pending_[r], count, side, sum, piece, partials);
            CUDA_CHECK(cudaEventRecord(exchange_->piece_done(r, piece.index), side));
        }
        if (last) { ++exchanges_; }
    });
}

void RankTeam::take_back(std::size_t rank, std::size_t index) {
    CUDA_CHECK(cudaStreamWaitEvent(stream(rank), exchange_->piece_done(rank, index), 0));
}

void RankTeam::broadcast(std::size_t rank, void* buffer, std::size_t bytes) {
    const std::size_t copy = broadcasts_ % 2;
    pending_[rank]         = buffer;
    auto& marks            = events_.marks[kBroadcast];
    if (rank == 0) { CUDA_CHECK(cudaEventRecord(marks[0][copy], stream(0))); }
    meet(rank, [&] { ++broadcasts_; });
    if (rank != 0) {
        CUDA_CHECK(cudaStreamWaitEvent(stream(rank), marks[0][copy], 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(buffer, context_.rank(rank).device, pending_[0],
                                       context_.rank(0).device, bytes, stream(rank)));
        CUDA_CHECK(cudaEventRecord(marks[rank][copy], stream(rank)));
    }
    meet(rank);
    if (rank == 0) {
        for (std::size_t r = 1; r < ranks(); ++r) {
            CUDA_CHECK(cudaStreamWaitEvent(stream(0), marks[r][copy], 0));
        }
    }
}

void RankTeam::gather(std::size_t rank, const void* part, std::size_t bytes,
                      std::span<void* const> into) {
    if (gather_links_.empty()) { throw std::logic_error("a rank team without gather links"); }
    const std::size_t slot = gathers_ % gather_links_.front().slots();
    gather_bytes_[rank]    = bytes;
    if (rank != 0 && bytes != 0) { gather_links_[rank - 1].send(part, bytes, slot, stream(rank)); }
    meet(rank);
    if (rank == 0) {
        for (std::size_t r = 1; r < ranks(); ++r) {
            if (gather_bytes_[r] == 0) { continue; }
            gather_links_[r - 1].recv(into[r], gather_bytes_[r], slot, stream(0));
        }
    }
    meet(rank, [&] { ++gathers_; });
}

void RankTeam::fork(std::size_t rank) {
    const std::size_t copy = forks_ % 2;
    auto& marks            = events_.marks[kFork];
    if (rank == 0) { CUDA_CHECK(cudaEventRecord(marks[0][copy], stream(0))); }
    meet(rank, [&] { ++forks_; });
    if (rank != 0) { CUDA_CHECK(cudaStreamWaitEvent(stream(rank), marks[0][copy], 0)); }
}

void RankTeam::join(std::size_t rank) {
    const std::size_t copy = joins_ % 2;
    auto& marks            = events_.marks[kJoin];
    if (rank != 0) { CUDA_CHECK(cudaEventRecord(marks[rank][copy], stream(rank))); }
    meet(rank, [&] { ++joins_; });
    if (rank == 0) {
        for (std::size_t r = 1; r < ranks(); ++r) {
            CUDA_CHECK(cudaStreamWaitEvent(stream(0), marks[r][copy], 0));
        }
    }
}

void RankTeam::serial_join() {
    const std::size_t copy = serials_++ % 2;
    auto& marks            = events_.marks[kSerial];
    for (std::size_t r = 1; r < ranks(); ++r) {
        const RankBinding bind(context_, r);
        CUDA_CHECK(cudaEventRecord(marks[r][copy], stream(r)));
    }
    const RankBinding bind(context_, 0);
    for (std::size_t r = 1; r < ranks(); ++r) {
        CUDA_CHECK(cudaStreamWaitEvent(stream(0), marks[r][copy], 0));
    }
}

} // namespace ninfer::models::muse_glimmer

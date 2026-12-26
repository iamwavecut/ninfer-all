#include "core/read_pool.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {

ReadPool::ReadPool(std::size_t threads, const char* name, std::size_t batches)
    : name_(name), most_(batches) {
    for (std::size_t i = 0; i < threads; ++i) {
        workers_.emplace_back([this] { work(); });
    }
}

ReadPool::~ReadPool() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    ready_.notify_all();
    for (auto& worker : workers_) { worker.join(); }
}

void ReadPool::start(std::size_t count, std::function<void(std::size_t)> read) {
    {
        std::lock_guard lock(mutex_);
        if (batches_.size() >= most_) {
            throw std::logic_error(std::string("ReadPool: the previous batch has not finished (") +
                                   name_ + ", " + std::to_string(batches_.front().remaining) +
                                   " of " + std::to_string(batches_.front().count) + " left)");
        }
        if (count == 0) { return; }
        batches_.push_back({std::move(read), count, 0, count, nullptr});
    }
    // As many workers as the batch has indices: the rest would wake only to find none left.
    if (count >= workers_.size()) {
        ready_.notify_all();
    } else {
        for (std::size_t i = 0; i < count; ++i) { ready_.notify_one(); }
    }
}

void ReadPool::finish() {
    std::unique_lock lock(mutex_);
    if (batches_.empty()) { return; }
    Batch& batch = batches_.front();
    while (batch.next < batch.count) { take(batch, lock); }
    done_.wait(lock, [&] { return batch.remaining == 0; });
    const std::exception_ptr failure = batch.failure;
    batches_.pop_front();
    if (failure) { std::rethrow_exception(failure); }
}

void ReadPool::run(std::size_t count, std::function<void(std::size_t)> read) {
    start(count, std::move(read));
    finish();
}

ReadPool::Batch* ReadPool::open() {
    for (Batch& batch : batches_) {
        if (batch.next < batch.count) { return &batch; }
    }
    return nullptr;
}

void ReadPool::take(Batch& batch, std::unique_lock<std::mutex>& lock) {
    const std::size_t index = batch.next++;
    lock.unlock();
    std::exception_ptr failure;
    try {
        batch.read(index);
    } catch (...) { failure = std::current_exception(); }
    lock.lock();
    if (failure && !batch.failure) { batch.failure = failure; }
    if (--batch.remaining == 0) { done_.notify_all(); }
}

void ReadPool::work() {
    std::unique_lock lock(mutex_);
    for (;;) {
        Batch* batch = nullptr;
        ready_.wait(lock, [&] { return stop_ || (batch = open()) != nullptr; });
        if (stop_) { return; }
        take(*batch, lock);
    }
}

} // namespace ninfer

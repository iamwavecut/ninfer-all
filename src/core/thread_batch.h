#pragma once

// A finite batch joins before its callers release inputs or read results, even
// if starting a later task throws. Declare it after the state the tasks borrow.

#include <cstddef>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer {

class ThreadBatch {
public:
    ThreadBatch() = default;
    ~ThreadBatch() { join(); }
    ThreadBatch(const ThreadBatch&)            = delete;
    ThreadBatch& operator=(const ThreadBatch&) = delete;

    void reserve(std::size_t count) { threads_.reserve(count); }
    [[nodiscard]] std::size_t size() const noexcept { return threads_.size(); }

    template<class Task>
    void start(Task&& task) {
        threads_.emplace_back(std::forward<Task>(task));
    }

    void join() noexcept {
        for (auto& thread : threads_) { thread.join(); }
        threads_.clear();
    }

private:
    std::vector<std::thread> threads_;
};

} // namespace ninfer

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

template <typename Task>
void parallelFor(std::size_t count, std::size_t jobs, const Task& task)
{
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex errorMutex;

    const auto worker = [&]() {
        for (std::size_t i = next++; i < count; i = next++) {
            try {
                task(i);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(errorMutex);
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
    };

    std::vector<std::thread> threads;
    const std::size_t threadCount = std::min(std::max<std::size_t>(jobs, 1), count);
    for (std::size_t t = 0; t < threadCount; ++t) {
        threads.emplace_back(worker);
    }
    for (std::thread& thread : threads) {
        thread.join();
    }

    if (error) {
        std::rethrow_exception(error);
    }
}

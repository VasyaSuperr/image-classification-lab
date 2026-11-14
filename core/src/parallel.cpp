// Thread pool for one loop.
#include "ic/parallel.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace ic {
int HardwareThreadCount() {
    const unsigned int reported = std::thread::hardware_concurrency();
    return reported == 0 ? 1 : static_cast<int>(reported);
}

// threads take the next index from a shared counter
void ParallelFor(std::size_t count, const std::function<void(std::size_t)>& body,
                 int thread_count) {
    if (count == 0) {
        return;
    }

    const int workers = std::min<int>(std::max(1, thread_count), static_cast<int>(count));
    if (workers <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            body(i);
        }
        return;
    }

    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(workers));

    for (int t = 0; t < workers; ++t) {
        threads.emplace_back([&next, count, &body] {
            for (;;) {
                const std::size_t index = next.fetch_add(1);
                if (index >= count) {
                    return;
                }
                body(index);
            }
        });
    }

    for (std::thread& thread : threads) {
        thread.join();
    }
}

}

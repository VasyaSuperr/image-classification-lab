// Running a loop on several threads.
#pragma once

#include <cstddef>
#include <functional>

namespace ic {
int HardwareThreadCount();

void ParallelFor(std::size_t count, const std::function<void(std::size_t)>& body,
                 int thread_count);

}

#pragma once

#include "stegano/execution/config.hpp"

namespace stegano::cli {

int benchmark(int argc, char** argv);
int benchmark_point(execution::Options request);

} // namespace stegano::cli

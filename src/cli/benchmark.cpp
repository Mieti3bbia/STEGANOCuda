#include "benchmark.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace stegano::cli {

// Python handles the versioned JSON, CSV and figures. The same binary
// resolves every requested plan and performs all numerical work and timing.
// Pass an argument vector directly. Never evaluate config values in a shell.
int benchmark(int argc, char** argv) {
#ifdef STEGANO_BENCHMARK_ENTRY
    std::vector<std::string> args{STEGANO_PYTHON, "-B", "-E", "-s", STEGANO_BENCHMARK_ENTRY, argv[0]};
    for (int i = 2; i < argc; ++i) args.emplace_back(argv[i]);
    std::vector<char*> command;
    for (auto& arg : args) {
#ifdef _WIN32
        // The Windows CRT joins arguments before handing them to the child.
        if (arg.find('"') != std::string::npos) throw std::invalid_argument("unexpected quote in argument");
        if (arg.find_first_of(" \t") != std::string::npos) {
            const auto trailing = arg.size() - 1 - arg.find_last_not_of('\\');
            arg = '"' + arg + std::string(trailing, '\\') + '"';
        }
#endif
        command.push_back(arg.data());
    }
    command.push_back(nullptr);
#ifdef _WIN32
    const auto status = _spawnv(_P_WAIT, STEGANO_PYTHON, command.data());
    if (status != -1) return static_cast<int>(status);
#else
    execv(STEGANO_PYTHON, command.data());
#endif
#else
    (void)argc;
    (void)argv;
#endif
    throw std::runtime_error("benchmark requires Python 3.9 or later. Reconfigure CMake with Python3_EXECUTABLE.");
}

} // namespace stegano::cli

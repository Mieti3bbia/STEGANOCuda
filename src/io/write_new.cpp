#include "write_new.hpp"

#include <cerrno>
#include <cstdio>
#include <stdexcept>
#include <system_error>

namespace stegano::io {

void write_new(const std::filesystem::path& path, std::string_view first, std::string_view second) {
    // Exclusive create also protects aliases of the input without a check/open race.
#ifdef _WIN32
    std::FILE* output = _wfopen(path.c_str(), L"wbx");
#else
    std::FILE* output = std::fopen(path.c_str(), "wbx");
#endif
    if (!output) {
        const int error = errno;
        throw std::system_error(error, std::generic_category(), "cannot create output: " + path.string());
    }

    const auto write = [output](std::string_view bytes) {
        return bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), output) == bytes.size();
    };
    const bool complete = write(first) && write(second);
    if (std::fclose(output) != 0 || !complete) {
        std::error_code cleanup_error;
        std::filesystem::remove(path, cleanup_error);
        throw std::runtime_error("failed to write output: " + path.string());
    }
}

} // namespace stegano::io

#pragma once

#include <stdexcept>
#include <string>

namespace test {

// Checks stay active in Release builds.
inline void check(bool ok, const std::string& context) {
    if (!ok) {
        throw std::runtime_error(context);
    }
}

template<class Error, class Operation>
void expect_error(const std::string& context, Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected rejection: " + context);
}

} // namespace test

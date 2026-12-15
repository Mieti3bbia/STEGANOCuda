#include <iostream>
#include <string_view>

int main() {
    constexpr std::string_view message = "SteganoCUDA C++17 build smoke test";
    std::cout << message << '\n';
    return std::cout ? 0 : 1;
}

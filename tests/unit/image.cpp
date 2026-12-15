#include "check.hpp"
#include "stegano/domain/image.hpp"

#include <iostream>
#include <limits>

using stegano::domain::Image;

int main() try {
    Image::Pixels source{0, 1, 2, 255, 254, 253};
    const Image image(3, 2, source);
    source[0] = 123;
    test::check(image.width() == 3 && image.height() == 2, "wrong dimensions");
    test::check(image.pixels() == Image::Pixels{0, 1, 2, 255, 254, 253},
                "expected owned row-major pixels");
    test::check(Image(1, 1, {255}).pixels().size() == 1, "single sample");

    test::expect_error<std::invalid_argument>("zero width", [] { Image(0, 1, {}); });
    test::expect_error<std::invalid_argument>("zero height", [] { Image(1, 0, {}); });
    test::expect_error<std::invalid_argument>("short raster", [] { Image(2, 1, {3}); });
    test::expect_error<std::invalid_argument>("long raster", [] { Image(1, 1, {3, 4}); });

    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    test::check(Image::checked_pixel_count(limit, 1) == limit, "exact size_t boundary");
    test::expect_error<std::overflow_error>("multiplication overflow", [] {
        Image(limit / 2 + 1, 2, {});
    });
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

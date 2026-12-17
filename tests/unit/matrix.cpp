#include "check.hpp"
#include "stegano/domain/matrix.hpp"
#include "stegano/statistics/result_comparator.hpp"
#include "../../src/compute/trial_map.hpp"

#include <iostream>

using namespace stegano;
using namespace stegano::domain;
using test::check;
using test::expect_error;

int main() try {
    const auto constant = synthetic_matrix({"constant", 5, 2, {}, 255});
    check(constant.pixels() == Image::Pixels(10, 255), "constant");
    check(synthetic_matrix({"gradient", 1, 2, {}, {}}).pixels() == Image::Pixels{0,0}, "one column");
    check(synthetic_matrix({"gradient", 4, 1, {}, {}}).pixels() == Image::Pixels{0,85,170,255},
          "gradient");
    check(synthetic_matrix({"checkerboard", 3, 2, {}, {}}).pixels() ==
          Image::Pixels{0,255,0,255,0,255}, "checkerboard");
    const auto uniform = synthetic_matrix({"uniform", 8, 2, 42, {}});
    check(uniform.pixels() == Image::Pixels{193,163,192,34,231,24,147,95,70,99,3,134,175,163,211,242},
          "independent mt19937_64 vector");
    check(uniform.pixels() == synthetic_matrix({"uniform", 4, 4, 42, {}}).pixels(), "linear order");
    const auto binary = synthetic_matrix({"binary", 8, 2, 42, {}});
    const auto skew = synthetic_matrix({"skewed", 8, 2, 42, {}});
    for (std::size_t i = 0; i < uniform.pixels().size(); ++i) {
        check(binary.pixels()[i] == (uniform.pixels()[i] >= 128 ? 255 : 0), "binary");
        check(skew.pixels()[i] == (i == 4 || i == 15 ? 255 : 0), "skew");
    }
    for (const auto& m : std::vector<MatrixConfig>{{"random",2,3,42,{}},{"uniform",2,3,{},{}},
              {"gradient",2,3,42,{}},{"constant",0,3,{},1},{"binary",2,3,42,0}}) {
        expect_error<std::invalid_argument>("invalid matrix", [&] { synthetic_matrix(m); });
    }

    const Image tiny(3, 2, {10,35,0,32,255,13});
    check(compute::trial_map(tiny, FixtureConfig::parse("0.5","42")) ==
          Image::Pixels{1,0,2,2,0,2}, "M03 selection and test bits");
    check(compute::trial_map(tiny, FixtureConfig::parse("0","42")) ==
          Image::Pixels(6,2), "unselected control");
    statistics::require_agreement(tiny, tiny);
    expect_error<std::runtime_error>("fixture mismatch", [&] {
        statistics::require_agreement(tiny, Image(3,2,{10,35,0,32,254,13}));
    });
    RawAnalysis a, b;
    statistics::require_agreement(a,b);
    b.rs.inverted_negative.unchanged = 1;
    expect_error<std::runtime_error>("RS mismatch", [&] { statistics::require_agreement(a,b); });
    b.histogram[255] = 1;
    expect_error<std::runtime_error>("histogram mismatch", [&] { statistics::require_agreement(a,b); });
    RawFidelity raw;
    raw.squared_error_sum = 1;
    expect_error<std::runtime_error>("SSE mismatch", [&] {
        statistics::require_agreement(RawFidelity{}, raw);
    });
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

#pragma once

#include "stegano/domain/fixture.hpp"

namespace stegano::compute {

// A byte is the selected reference bit (0 or 1) or 2 for an unselected
// pixel. Keep the M03 random stream on the host in its canonical order.
domain::Image::Pixels trial_map(const domain::Image& cover, domain::FixtureConfig config);

} // namespace stegano::compute

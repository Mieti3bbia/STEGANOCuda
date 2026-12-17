#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/fixture.hpp"

namespace stegano::statistics {

// Throw on the first discrepancy before a candidate can be published.
void require_agreement(const domain::RawAnalysis& reference, const domain::RawAnalysis& actual);
void require_agreement(const domain::RawFidelity& reference, const domain::RawFidelity& actual);
void require_agreement(const domain::Image& reference, const domain::Image& actual);

} // namespace stegano::statistics

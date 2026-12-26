#ifndef ZERO_EVALUATION_TEXEL_PROFILE_H
#define ZERO_EVALUATION_TEXEL_PROFILE_H

#include "../evaluation.h"

#include <cstdint>
#include <limits>

namespace Zero::TexelV01 {

constexpr int SHIFT = 30;
constexpr std::int64_t SCALE = std::int64_t{1} << SHIFT;
constexpr std::int64_t HALF_SCALE = SCALE >> 1;
constexpr std::int32_t PAWNS_SCALE = 1'560'359'283;
constexpr std::int32_t MOBILITY_SCALE = 1'279'698'496;
constexpr std::int32_t KING_SAFETY_SCALE = 1'192'564'564;
constexpr std::int32_t THREATS_SCALE = 1'365'916'218;
constexpr std::int32_t PST_SCALE = 840'214'893;

constexpr std::int64_t roundScaled(std::int64_t value) noexcept
{
    const std::int64_t quotient = value / SCALE;
    const std::int64_t remainder = value % SCALE;
    if (remainder >= HALF_SCALE)
        return quotient + 1;
    if (remainder <= -HALF_SCALE)
        return quotient - 1;
    return quotient;
}

inline int apply(const EvaluationBreakdown& breakdown) noexcept
{
    const std::int64_t weighted =
        static_cast<std::int64_t>(breakdown.pawns) * PAWNS_SCALE +
        static_cast<std::int64_t>(breakdown.mobility) * MOBILITY_SCALE +
        static_cast<std::int64_t>(breakdown.kingSafety) * KING_SAFETY_SCALE +
        static_cast<std::int64_t>(breakdown.threats) * THREATS_SCALE +
        static_cast<std::int64_t>(breakdown.pst) * PST_SCALE;
    return breakdown.material + static_cast<int>(roundScaled(weighted));
}

} // namespace Zero::TexelV01

#endif

#include "evaluation.h"
#include "evaluation/material.h"
#include "evaluation/pawns.h"
#include "evaluation/mobility.h"
#include "evaluation/king.h"
#include "evaluation/threats.h"
#include "position.h"
#include "pst.h"
#include "piece.h"

#if defined(ZERO_USE_BIG_TEXEL_V1) && ZERO_USE_BIG_TEXEL_V1
#include "evaluation/texel_features.h"
#include "evaluation/big_texel_v1_candidate.h"
#include <cstdint>
#elif defined(ZERO_USE_TEXEL_V01) && ZERO_USE_TEXEL_V01
#include "evaluation/texel_profile.h"
#endif

EvaluationBreakdown evaluatePositionBreakdown(const Position& position)
{
    using namespace Zero;

    EvaluationBreakdown result;
    result.material = Evaluation::evaluateMaterial(position);
    result.pawns = Evaluation::evaluatePawns(position);
    result.mobility = Evaluation::evaluateMobility(position);
    result.kingSafety = Evaluation::evaluateKingSafety(position);
    result.threats = Evaluation::evaluateThreats(position);

    Bitboard pieces = position.pieces();
    while (pieces) {
        const Square sq = pop_lsb(pieces);
        const Piece piece = position.piece_on(sq);
        const int file = file_of(sq);
        const int whiteRow = 7 - rank_of(sq);
        const int pawnWhiteRow = rank_of(sq);
        const int pawnBlackRow = 7 - rank_of(sq);
        const int blackRow = rank_of(sq);

        switch (piece) {
            case WHITE_PAWN:   result.pst += pawnTable[pawnWhiteRow][file]; break;
            case WHITE_KNIGHT: result.pst += knightTable[whiteRow][file]; break;
            case WHITE_BISHOP: result.pst += bishopTable[whiteRow][file]; break;
            case WHITE_ROOK:   result.pst += rookTable[whiteRow][file]; break;
            case WHITE_QUEEN:  result.pst += queenTable[whiteRow][file]; break;
            case WHITE_KING:   result.pst += kingTable[whiteRow][file]; break;
            case BLACK_PAWN:   result.pst -= pawnTable[pawnBlackRow][file]; break;
            case BLACK_KNIGHT: result.pst -= knightTable[blackRow][file]; break;
            case BLACK_BISHOP: result.pst -= bishopTable[blackRow][file]; break;
            case BLACK_ROOK:   result.pst -= rookTable[blackRow][file]; break;
            case BLACK_QUEEN:  result.pst -= queenTable[blackRow][file]; break;
            case BLACK_KING:   result.pst -= kingTable[blackRow][file]; break;
            default: break;
        }
    }

    result.total = result.material + result.pawns + result.mobility
                 + result.kingSafety + result.threats + result.pst;
    return result;
}

#if defined(ZERO_USE_BIG_TEXEL_V1) && ZERO_USE_BIG_TEXEL_V1
namespace {

std::int64_t roundTexelScore(std::int64_t numerator) noexcept
{
    constexpr std::int64_t denominator = Zero::Evaluation::BigTexelV1::SCORE_DENOMINATOR;
    constexpr std::int64_t half = denominator / 2;
    std::int64_t quotient = numerator / denominator;
    const std::int64_t remainder = numerator % denominator;
    if (remainder >= half)
        ++quotient;
    else if (remainder <= -half)
        --quotient;
    return quotient;
}

std::int64_t quantizeTexelFeature(double value) noexcept
{
    const double scaled = value * static_cast<double>(Zero::Evaluation::BigTexelV1::FEATURE_SCALE);
    // All extracted feature fractions are multiples of 1/256 or 1/100;
    // multiplying by lcm(256, 100) = 6400 makes them integral.
    return static_cast<std::int64_t>(scaled >= 0.0 ? scaled + 0.5 : scaled - 0.5);
}

} // namespace
#endif

int evaluatePosition(const Position& position)
{
#if defined(ZERO_USE_BIG_TEXEL_V1) && ZERO_USE_BIG_TEXEL_V1
    const Zero::Evaluation::TexelFeatureSet features = Zero::Evaluation::extractTexelFeatures(position);
    std::int64_t numerator =
        static_cast<std::int64_t>(features.materialCp) * Zero::Evaluation::BigTexelV1::SCORE_DENOMINATOR;

    for (std::size_t i = 0; i < Zero::Evaluation::TEXEL_FEATURE_COUNT; ++i) {
        const double feature = features.values[i];
        if (feature == 0.0)
            continue;
        const std::int64_t featureFixed = quantizeTexelFeature(feature);
        numerator += featureFixed * Zero::Evaluation::BigTexelV1::HCE_WEIGHTS_Q20[i];
    }

    return static_cast<int>(roundTexelScore(numerator));
#elif defined(ZERO_USE_TEXEL_V01) && ZERO_USE_TEXEL_V01
    return Zero::TexelV01::apply(evaluatePositionBreakdown(position));
#else
    return evaluatePositionBreakdown(position).total;
#endif
}

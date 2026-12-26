#include "texel_features.h"

#include "king.h"
#include "material.h"
#include "mobility.h"
#include "pawns.h"
#include "threats.h"
#include "../piece.h"
#include "../pst.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace Zero::Evaluation {
namespace {

constexpr std::size_t PAWN_OFFSET = 0;
constexpr std::size_t KNIGHT_MOBILITY_OFFSET = 7;
constexpr std::size_t BISHOP_MOBILITY_OFFSET = 16;
constexpr std::size_t ROOK_MOBILITY_OFFSET = 30;
constexpr std::size_t QUEEN_MOBILITY_OFFSET = 45;
constexpr std::size_t SAFE_MOBILITY_OFFSET = 73;
constexpr std::size_t KING_OFFSET = 74;
constexpr std::size_t THREAT_OFFSET = 88;
constexpr std::size_t PST_OFFSET = 100;

constexpr double V01_PAWNS_SCALE = 1.4531978243083161;
constexpr double V01_MOBILITY_SCALE = 1.191812097688241;
constexpr double V01_KING_SCALE = 1.1106622999939653;
constexpr double V01_THREATS_SCALE = 1.2721086084319426;
constexpr double V01_PST_SCALE = 0.7825110977147867;

int phaseScale256(int phase256)
{
    return 64 + (256 - 64) * phase256 / 256;
}

void addPstFeature(TexelFeatureVector& values, Piece piece, Square square)
{
    const int sign = color_of(piece) == WHITE ? 1 : -1;
    const int file = file_of(square);
    const int filePair = std::min(file, 7 - file);
    const int rank = rank_of(square);
    const PieceType type = type_of(piece);

    std::size_t tableIndex = 0;
    int row = 0;
    bool symmetric = true;

    switch (type) {
        case PAWN:
            tableIndex = 0;
            row = color_of(piece) == WHITE ? rank : 7 - rank;
            break;
        case KNIGHT:
            tableIndex = 1;
            row = color_of(piece) == WHITE ? 7 - rank : rank;
            break;
        case BISHOP:
            tableIndex = 2;
            row = color_of(piece) == WHITE ? 7 - rank : rank;
            break;
        case ROOK:
            tableIndex = 3;
            row = color_of(piece) == WHITE ? 7 - rank : rank;
            break;
        case KING:
            tableIndex = 4;
            row = color_of(piece) == WHITE ? 7 - rank : rank;
            break;
        case QUEEN:
            symmetric = false;
            row = color_of(piece) == WHITE ? 7 - rank : rank;
            break;
        default:
            return;
    }

    const std::size_t index = symmetric
        ? PST_OFFSET + tableIndex * 32 + static_cast<std::size_t>(row * 4 + filePair)
        : PST_OFFSET + 160 + static_cast<std::size_t>(row * 8 + file);
    values[index] += static_cast<double>(sign);
}

} // namespace

TexelParameterVector defaultTexelParameters()
{
    TexelParameterVector p{};

    // Pawn structure: doubled, isolated, backward, connected, islands,
    // passed-pawn base, and unblocked passed-pawn advancement.
    p[0] = 12.0;
    p[1] = 10.0;
    p[2] = 8.0;
    p[3] = 3.0;
    p[4] = 2.0;
    p[5] = 12.0;
    p[6] = 4.0;

    constexpr int KNIGHT[9] = {-30, -22, -14, -7, 0, 7, 14, 22, 30};
    constexpr int BISHOP[14] = {-24, -20, -16, -12, -8, -4, 0, 4, 8, 12, 16, 20, 24, 28};
    constexpr int ROOK[15] = {-20, -17, -14, -11, -8, -5, -2, 1, 4, 7, 10, 13, 16, 19, 22};
    constexpr int QUEEN[28] = {-18, -16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8,
                               10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36};
    for (std::size_t i = 0; i < 9; ++i) p[KNIGHT_MOBILITY_OFFSET + i] = KNIGHT[i];
    for (std::size_t i = 0; i < 14; ++i) p[BISHOP_MOBILITY_OFFSET + i] = BISHOP[i];
    for (std::size_t i = 0; i < 15; ++i) p[ROOK_MOBILITY_OFFSET + i] = ROOK[i];
    for (std::size_t i = 0; i < 28; ++i) p[QUEEN_MOBILITY_OFFSET + i] = QUEEN[i];
    p[SAFE_MOBILITY_OFFSET] = 2.0;

    // King safety: first/second-rank shield, missing shield, pawn storm,
    // ring squares/attackers/pawn hits/heavy attackers, direct pressure, x-ray,
    // safe/unsafe escapes, converging attacks, and proximity.
    const double kingDefaults[14] = {9, 5, 11, 4, 4, 5, 4, 8, 16, 6, 7, 2, 1, 2};
    for (std::size_t i = 0; i < 14; ++i) p[KING_OFFSET + i] = kingDefaults[i];

    const double threatDefaults[12] = {2, 7, 1, 7, 5, 18, 30, 12, 8, 24, 35, 2};
    for (std::size_t i = 0; i < 12; ++i) p[THREAT_OFFSET + i] = threatDefaults[i];

    const int (*symmetricTables[5])[8] = {
        pawnTable, knightTable, bishopTable, rookTable, kingTable
    };
    for (std::size_t table = 0; table < 5; ++table) {
        for (int row = 0; row < 8; ++row) {
            for (int filePair = 0; filePair < 4; ++filePair) {
                p[PST_OFFSET + table * 32 + static_cast<std::size_t>(row * 4 + filePair)] =
                    symmetricTables[table][row][filePair];
            }
        }
    }
    for (int row = 0; row < 8; ++row) {
        for (int file = 0; file < 8; ++file) {
            p[PST_OFFSET + 160 + static_cast<std::size_t>(row * 8 + file)] = queenTable[row][file];
        }
    }
    return p;
}

TexelParameterVector v01StartTexelParameters()
{
    TexelParameterVector p = defaultTexelParameters();
    for (std::size_t i = 0; i < 7; ++i) p[i] *= V01_PAWNS_SCALE;
    for (std::size_t i = KNIGHT_MOBILITY_OFFSET; i <= SAFE_MOBILITY_OFFSET; ++i)
        p[i] *= V01_MOBILITY_SCALE;
    for (std::size_t i = KING_OFFSET; i < THREAT_OFFSET; ++i) p[i] *= V01_KING_SCALE;
    for (std::size_t i = THREAT_OFFSET; i < PST_OFFSET; ++i) p[i] *= V01_THREATS_SCALE;
    for (std::size_t i = PST_OFFSET; i < TEXEL_FEATURE_COUNT; ++i) p[i] *= V01_PST_SCALE;
    return p;
}

std::array<std::string, TEXEL_FEATURE_COUNT> texelFeatureNames()
{
    std::array<std::string, TEXEL_FEATURE_COUNT> names{};
    const char* pawnNames[7] = {"pawn.doubled", "pawn.isolated", "pawn.backward", "pawn.connected",
                                "pawn.islands", "pawn.passed_base", "pawn.passed_advance"};
    for (std::size_t i = 0; i < 7; ++i) names[i] = pawnNames[i];

    for (int i = 0; i < 9; ++i) names[KNIGHT_MOBILITY_OFFSET + i] = "mobility.knight." + std::to_string(i);
    for (int i = 0; i < 14; ++i) names[BISHOP_MOBILITY_OFFSET + i] = "mobility.bishop." + std::to_string(i);
    for (int i = 0; i < 15; ++i) names[ROOK_MOBILITY_OFFSET + i] = "mobility.rook." + std::to_string(i);
    for (int i = 0; i < 28; ++i) names[QUEEN_MOBILITY_OFFSET + i] = "mobility.queen." + std::to_string(i);
    names[SAFE_MOBILITY_OFFSET] = "mobility.safe_scale";

    const char* kingNames[14] = {"king.shield_first", "king.shield_second", "king.missing_shield",
        "king.pawn_storm", "king.ring_squares", "king.ring_attackers", "king.pawn_ring_attacks",
        "king.heavy_ring_attackers", "king.direct_attackers", "king.xray_pressure",
        "king.safe_escapes", "king.unsafe_escapes", "king.nonlinear_danger", "king.proximity"};
    for (std::size_t i = 0; i < 14; ++i) names[KING_OFFSET + i] = kingNames[i];

    const char* threatNames[12] = {"threat.attacked_pieces", "threat.hanging_material_100cp",
        "threat.loose_material_100cp", "threat.multi_attacked", "threat.pawn_threats",
        "threat.forks", "threat.high_value_forks", "threat.pins", "threat.xray_targets",
        "threat.skewers", "threat.promotion_threats", "threat.convergence_squared"};
    for (std::size_t i = 0; i < 12; ++i) names[THREAT_OFFSET + i] = threatNames[i];

    const char* tableNames[5] = {"pawn", "knight", "bishop", "rook", "king"};
    for (std::size_t table = 0; table < 5; ++table) {
        for (int row = 0; row < 8; ++row) {
            for (int filePair = 0; filePair < 4; ++filePair) {
                names[PST_OFFSET + table * 32 + static_cast<std::size_t>(row * 4 + filePair)] =
                    "pst." + std::string(tableNames[table]) + ".r" + std::to_string(row) + ".f" + std::to_string(filePair);
            }
        }
    }
    for (int row = 0; row < 8; ++row) {
        for (int file = 0; file < 8; ++file) {
            names[PST_OFFSET + 160 + static_cast<std::size_t>(row * 8 + file)] =
                "pst.queen.r" + std::to_string(row) + ".f" + std::to_string(file);
        }
    }
    return names;
}

TexelFeatureSet extractTexelFeatures(const Position& position)
{
    TexelFeatureSet result;
    result.materialCp = evaluateMaterial(position);
    TexelFeatureVector& x = result.values;

    const PawnFeatures whitePawns = analyzePawnEvaluationFeatures(position, WHITE);
    const PawnFeatures blackPawns = analyzePawnEvaluationFeatures(position, BLACK);
    x[0] = -(whitePawns.doubled - blackPawns.doubled);
    x[1] = -(whitePawns.isolated - blackPawns.isolated);
    x[2] = -(whitePawns.backward - blackPawns.backward);
    x[3] = whitePawns.connected - blackPawns.connected;
    x[4] = -(std::max(0, whitePawns.islands - 1) - std::max(0, blackPawns.islands - 1));
    x[5] = whitePawns.passed - blackPawns.passed;
    x[6] = whitePawns.passedAdvanceUnits - blackPawns.passedAdvanceUnits;

    const MobilityFeatures whiteMobility = analyzeMobility(position, WHITE);
    const MobilityFeatures blackMobility = analyzeMobility(position, BLACK);
    for (std::size_t i = 0; i < whiteMobility.knightHistogram.size(); ++i)
        x[KNIGHT_MOBILITY_OFFSET + i] = whiteMobility.knightHistogram[i] - blackMobility.knightHistogram[i];
    for (std::size_t i = 0; i < whiteMobility.bishopHistogram.size(); ++i)
        x[BISHOP_MOBILITY_OFFSET + i] = whiteMobility.bishopHistogram[i] - blackMobility.bishopHistogram[i];
    for (std::size_t i = 0; i < whiteMobility.rookHistogram.size(); ++i)
        x[ROOK_MOBILITY_OFFSET + i] = whiteMobility.rookHistogram[i] - blackMobility.rookHistogram[i];
    for (std::size_t i = 0; i < whiteMobility.queenHistogram.size(); ++i)
        x[QUEEN_MOBILITY_OFFSET + i] = whiteMobility.queenHistogram[i] - blackMobility.queenHistogram[i];
    x[SAFE_MOBILITY_OFFSET] = whiteMobility.safeMobilityBonusUnits - blackMobility.safeMobilityBonusUnits;

    const KingSafetyFeatures whiteKing = analyzeKingSafety(position, WHITE);
    const KingSafetyFeatures blackKing = analyzeKingSafety(position, BLACK);
    const double whiteKingScale = static_cast<double>(phaseScale256(whiteKing.phase256)) / 256.0;
    const double blackKingScale = static_cast<double>(phaseScale256(blackKing.phase256)) / 256.0;
    const auto kingDifference = [&](int KingSafetyFeatures::*member, bool negate) {
        const double whiteValue = static_cast<double>(whiteKing.*member);
        const double blackValue = static_cast<double>(blackKing.*member);
        return negate ? (-whiteValue * whiteKingScale + blackValue * blackKingScale)
                      : ( whiteValue * whiteKingScale - blackValue * blackKingScale);
    };
    x[KING_OFFSET + 0] = kingDifference(&KingSafetyFeatures::shieldFirstRankPawns, false);
    x[KING_OFFSET + 1] = kingDifference(&KingSafetyFeatures::shieldSecondRankPawns, false);
    x[KING_OFFSET + 2] = kingDifference(&KingSafetyFeatures::missingShield, true);
    x[KING_OFFSET + 3] = kingDifference(&KingSafetyFeatures::pawnStorm, true);
    x[KING_OFFSET + 4] = kingDifference(&KingSafetyFeatures::ringAttackedSquares, true);
    x[KING_OFFSET + 5] = kingDifference(&KingSafetyFeatures::ringAttackers, true);
    x[KING_OFFSET + 6] = kingDifference(&KingSafetyFeatures::pawnRingAttacks, true);
    x[KING_OFFSET + 7] = kingDifference(&KingSafetyFeatures::heavyRingAttackers, true);
    x[KING_OFFSET + 8] = kingDifference(&KingSafetyFeatures::directAttackers, true);
    x[KING_OFFSET + 9] = kingDifference(&KingSafetyFeatures::xrayPressure, true);
    x[KING_OFFSET + 10] = kingDifference(&KingSafetyFeatures::safeEscapeSquares, false);
    x[KING_OFFSET + 11] = kingDifference(&KingSafetyFeatures::unsafeEscapeSquares, true);
    x[KING_OFFSET + 12] = kingDifference(&KingSafetyFeatures::nonlinearDanger, true);
    x[KING_OFFSET + 13] = kingDifference(&KingSafetyFeatures::proximityPressure, true);

    const ThreatFeatures whiteThreats = analyzeThreats(position, WHITE);
    const ThreatFeatures blackThreats = analyzeThreats(position, BLACK);
    x[THREAT_OFFSET + 0] = whiteThreats.attackedPieces - blackThreats.attackedPieces;
    x[THREAT_OFFSET + 1] = static_cast<double>(whiteThreats.hangingMaterialCp - blackThreats.hangingMaterialCp) / 100.0;
    x[THREAT_OFFSET + 2] = static_cast<double>(whiteThreats.looseMaterialCp - blackThreats.looseMaterialCp) / 100.0;
    x[THREAT_OFFSET + 3] = whiteThreats.multiAttackedPieces - blackThreats.multiAttackedPieces;
    x[THREAT_OFFSET + 4] = whiteThreats.pawnThreats - blackThreats.pawnThreats;
    x[THREAT_OFFSET + 5] = whiteThreats.forks - blackThreats.forks;
    x[THREAT_OFFSET + 6] = whiteThreats.highValueForks - blackThreats.highValueForks;
    x[THREAT_OFFSET + 7] = whiteThreats.pins - blackThreats.pins;
    x[THREAT_OFFSET + 8] = whiteThreats.xrayTargets - blackThreats.xrayTargets;
    x[THREAT_OFFSET + 9] = whiteThreats.skewers - blackThreats.skewers;
    x[THREAT_OFFSET + 10] = whiteThreats.promotionThreats - blackThreats.promotionThreats;
    x[THREAT_OFFSET + 11] = whiteThreats.convergence * whiteThreats.convergence
                           - blackThreats.convergence * blackThreats.convergence;

    Bitboard pieces = position.pieces();
    while (pieces) {
        const Square square = pop_lsb(pieces);
        addPstFeature(x, position.piece_on(square), square);
    }

    return result;
}

double reconstructTexelScore(const TexelFeatureSet& features,
                             const TexelParameterVector& parameters)
{
    double score = static_cast<double>(features.materialCp);
    for (std::size_t i = 0; i < TEXEL_FEATURE_COUNT; ++i)
        score += features.values[i] * parameters[i];
    return score;
}

} // namespace Zero::Evaluation

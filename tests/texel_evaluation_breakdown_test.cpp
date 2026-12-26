#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "evaluation.h"
#include "evaluation/material.h"
#include "evaluation/pawns.h"
#include "evaluation/mobility.h"
#include "evaluation/king.h"
#include "evaluation/threats.h"
#include "piece.h"
#include "position.h"
#include "pst.h"

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

int legacyPst(const Position& position)
{
    using namespace Zero;
    int score = 0;
    Bitboard pieces = position.pieces();
    while (pieces) {
        const Square sq = pop_lsb(pieces);
        const Piece piece = position.piece_on(sq);
        const int file = file_of(sq);
        const int whiteRow = 7 - rank_of(sq);
        const int blackRow = rank_of(sq);
        const int pawnWhiteRow = rank_of(sq);
        const int pawnBlackRow = 7 - rank_of(sq);
        switch (piece) {
            case WHITE_PAWN: score += pawnTable[pawnWhiteRow][file]; break;
            case WHITE_KNIGHT: score += knightTable[whiteRow][file]; break;
            case WHITE_BISHOP: score += bishopTable[whiteRow][file]; break;
            case WHITE_ROOK: score += rookTable[whiteRow][file]; break;
            case WHITE_QUEEN: score += queenTable[whiteRow][file]; break;
            case WHITE_KING: score += kingTable[whiteRow][file]; break;
            case BLACK_PAWN: score -= pawnTable[pawnBlackRow][file]; break;
            case BLACK_KNIGHT: score -= knightTable[blackRow][file]; break;
            case BLACK_BISHOP: score -= bishopTable[blackRow][file]; break;
            case BLACK_ROOK: score -= rookTable[blackRow][file]; break;
            case BLACK_QUEEN: score -= queenTable[blackRow][file]; break;
            case BLACK_KING: score -= kingTable[blackRow][file]; break;
            default: break;
        }
    }
    return score;
}

int legacyEvaluation(const Position& position)
{
    return Zero::Evaluation::evaluateMaterial(position)
         + Zero::Evaluation::evaluatePawns(position)
         + Zero::Evaluation::evaluateMobility(position)
         + Zero::Evaluation::evaluateKingSafety(position)
         + Zero::Evaluation::evaluateThreats(position)
         + legacyPst(position);
}

} // namespace

int main()
{
    Position::init();

    const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2n1pn2/2bp4/2B5/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 8",
        "8/5pk1/6p1/3pP2p/3P3P/5KP1/8/8 w - - 0 40",
        "r3k2r/pp1n1ppp/2p1pn2/2bp4/2B5/2NP1N2/PPP2PPP/R1BQ1RK1 w kq - 2 9",
        "4k3/8/8/8/8/8/8/R3K3 w - - 8 1"
    };

    for (const std::string& fen : fens) {
        Position position;
        require(position.loadFEN(fen), "test FEN loads");
        const auto b = evaluatePositionBreakdown(position);
        const int oldScore = legacyEvaluation(position);
        require(b.total == oldScore, "breakdown exactly matches original HCE formula");
        require(b.total == evaluatePosition(position), "public evaluator matches breakdown total");
    }

    std::cout << "texel evaluation breakdown: PASS (" << fens.size()
              << " reference positions)\n";
    return EXIT_SUCCESS;
}

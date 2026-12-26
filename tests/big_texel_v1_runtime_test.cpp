#include "evaluation.h"
#include "evaluation/texel_features.h"
#include "evaluation/material.h"
#include "evaluation/big_texel_v1_candidate.h"
#include "position.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}
}

int main()
{
    using namespace Zero::Evaluation;
    Position::init();

    const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2n1pn2/2bp4/2B5/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 8",
        "5rk1/5q2/Q5p1/2p5/3pP1p1/6P1/PP1B4/6K1 w - - 4 48",
        "8/3Q1r1k/6p1/8/2p1P1p1/6P1/PP5K/4Bq2 w - - 3 53",
        "8/5pk1/6p1/3pP2p/3P3P/5KP1/8/8 w - - 0 40",
        "r3k2r/pp1n1ppp/2p1pn2/2bp4/2B5/2NP1N2/PPP2PPP/R1BQ1RK1 w kq - 2 9"
    };

    for (const auto& fen : fens) {
        Position position;
        require(position.loadFEN(fen), "test FEN loads");
        const TexelFeatureSet features = extractTexelFeatures(position);
        const double reference = reconstructTexelScore(features, BigTexelV1::HCE_WEIGHTS);
        const int expected = static_cast<int>(std::lround(reference));
        const int actual = evaluatePosition(position);
        require(std::abs(actual - expected) <= 1,
                "Q20 runtime score matches the generated double candidate within 1 cp");
        require(features.materialCp == evaluateMaterial(position),
                "material remains the fixed source-derived centipawn anchor");
    }

    require(BigTexelV1::HCE_WEIGHTS.size() == 324, "all 324 HCE parameters are present");
    require(BigTexelV1::TEXEL_LOGISTIC_K > 0.0, "calibration K is retained as metadata");

    std::cout << "PASS: Big Texel V1 runtime integration (324 HCE parameters; K metadata only)\n";
    return EXIT_SUCCESS;
}

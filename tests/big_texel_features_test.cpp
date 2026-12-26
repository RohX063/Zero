#include "evaluation.h"
#include "evaluation/texel_features.h"
#include "evaluation/texel_profile.h"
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

    require(Zero::TexelV01::roundScaled(0) == 0, "fixed-point zero rounding");
    require(Zero::TexelV01::roundScaled(Zero::TexelV01::HALF_SCALE) == 1,
            "positive half rounds away from zero");
    require(Zero::TexelV01::roundScaled(-Zero::TexelV01::HALF_SCALE) == -1,
            "negative half rounds away from zero");
    require(Zero::TexelV01::roundScaled(3 * Zero::TexelV01::HALF_SCALE) == 2,
            "positive one-and-a-half rounds away from zero");
    require(Zero::TexelV01::roundScaled(-3 * Zero::TexelV01::HALF_SCALE) == -2,
            "negative one-and-a-half rounds away from zero");

    const auto defaults = defaultTexelParameters();
    const auto start = v01StartTexelParameters();
    const auto names = texelFeatureNames();
    require(defaults.size() == 324, "default parameter vector has 324 entries");
    require(start.size() == 324, "V0.1 starting vector has 324 entries");
    require(names.size() == 324, "feature name vector has 324 entries");
    for (std::size_t i = 0; i < names.size(); ++i) {
        require(!names[i].empty(), "all feature names are populated");
        require(std::isfinite(defaults[i]) && std::isfinite(start[i]), "all parameters are finite");
    }

    const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2n1pn2/2bp4/2B5/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 8",
        "5rk1/5q2/Q5p1/2p5/3pP1p1/6P1/PP1B4/6K1 w - - 4 48",
        "8/3Q1r1k/6p1/8/2p1P1p1/6P1/PP5K/4Bq2 w - - 3 53",
    };

    for (const auto& fen : fens) {
        Position position;
        require(position.loadFEN(fen), "test FEN loads");
        const auto breakdown = evaluatePositionBreakdown(position);
        const auto features = extractTexelFeatures(position);
        const double reconstructed = reconstructTexelScore(features, defaults);
        const double residual = static_cast<double>(breakdown.total) - reconstructed;
        require(features.materialCp == breakdown.material, "material anchor matches breakdown");
        require(std::abs(residual) <= 3.01, "default feature reconstruction residual <= 3.01 cp");
        require(Zero::TexelV01::apply(breakdown) >= -32000 &&
                Zero::TexelV01::apply(breakdown) <= 32000, "V0.1 score remains in cp range");
    }

    std::cout << "PASS: 324 feature inventory, finite parameters, reconstruction and V0.1 anchor\\n";
    return EXIT_SUCCESS;
}

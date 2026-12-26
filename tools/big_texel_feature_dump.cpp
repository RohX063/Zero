#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "evaluation.h"
#include "evaluation/texel_features.h"
#include "evaluation/texel_profile.h"
#include "position.h"

namespace {

std::vector<std::string> splitTabs(const std::string& line)
{
    std::vector<std::string> fields;
    std::size_t start = 0;
    for (;;) {
        const std::size_t tab = line.find('\t', start);
        if (tab == std::string::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, tab - start));
        start = tab + 1;
    }
    return fields;
}

bool writeSchema(const std::string& path)
{
    using namespace Zero::Evaluation;
    const auto names = texelFeatureNames();
    const auto defaults = defaultTexelParameters();
    const auto start = v01StartTexelParameters();

    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;
    out << "index\tname\tdefault_parameter\tv01_start_parameter\tlower_bound\tupper_bound\tstep_scale\tgroup\n";
    out << std::setprecision(17);

    for (std::size_t i = 0; i < TEXEL_FEATURE_COUNT; ++i) {
        double lower = -100.0;
        double upper = 100.0;
        double step = std::max(1.0, std::abs(start[i]) * 0.20);
        std::string group;

        if (i < 7) {
            group = "pawns";
            lower = 0.0;
            upper = 40.0;
            step = 3.0;
        } else if (i >= 7 && i < 73) {
            group = "mobility_curve";
            lower = -100.0;
            upper = 100.0;
            step = 5.0;
        } else if (i == 73) {
            group = "safe_mobility";
            lower = 0.0;
            upper = 12.0;
            step = 1.0;
        } else if (i < 88) {
            group = "king_safety";
            lower = 0.0;
            upper = 60.0;
            step = 2.0;
        } else if (i < 100) {
            group = "threats";
            lower = 0.0;
            upper = 120.0;
            step = std::max(1.0, std::abs(start[i]) * 0.20);
        } else {
            group = "pst";
            lower = -120.0;
            upper = 120.0;
            step = 4.0;
        }

        out << i << '\t' << names[i] << '\t' << defaults[i] << '\t'
            << start[i] << '\t' << lower << '\t' << upper << '\t'
            << step << '\t' << group << '\n';
    }
    return static_cast<bool>(out);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::cerr << "Usage: zero_big_texel_feature_dump <input.tsv> <rows.tsv> <schema.tsv>\n"
                  << "Input TSV columns: position_key, FEN, target, phase, sources\n";
        return EXIT_FAILURE;
    }

    std::ifstream input(argv[1]);
    if (!input) {
        std::cerr << "Cannot open input TSV: " << argv[1] << '\n';
        return EXIT_FAILURE;
    }
    std::ofstream output(argv[2], std::ios::binary);
    if (!output) {
        std::cerr << "Cannot open output TSV: " << argv[2] << '\n';
        return EXIT_FAILURE;
    }
    if (!writeSchema(argv[3])) {
        std::cerr << "Cannot write schema TSV: " << argv[3] << '\n';
        return EXIT_FAILURE;
    }

    Position::init();
    output << "position_key\ttarget\tphase\tsources\tmaterial_cp\tbaseline_eval_cp\tv01_eval_cp"
              "\treconstructed_eval_cp\treconstruction_residual_cp\tsparse_features\n";
    output << std::setprecision(17);

    const auto defaults = Zero::Evaluation::defaultTexelParameters();
    std::string line;
    std::size_t lineNumber = 0;
    std::size_t accepted = 0;
    std::size_t rejected = 0;

    while (std::getline(input, line)) {
        ++lineNumber;
        if (line.empty())
            continue;

        const auto fields = splitTabs(line);
        if (fields.size() != 5) {
            ++rejected;
            std::cerr << "Malformed TSV row " << lineNumber << ": expected five columns\n";
            continue;
        }

        Position position;
        if (!position.loadFEN(fields[1])) {
            ++rejected;
            std::cerr << "Invalid FEN at row " << lineNumber << ": " << fields[1] << '\n';
            continue;
        }

        char* end = nullptr;
        const double target = std::strtod(fields[2].c_str(), &end);
        if (end == fields[2].c_str() || *end != '\0' || !std::isfinite(target)
            || target < 0.0 || target > 1.0) {
            ++rejected;
            std::cerr << "Invalid result target at row " << lineNumber << '\n';
            continue;
        }

        const EvaluationBreakdown breakdown = evaluatePositionBreakdown(position);
        const auto featureSet = Zero::Evaluation::extractTexelFeatures(position);
        const double reconstructed = Zero::Evaluation::reconstructTexelScore(featureSet, defaults);
        const int v01Eval = Zero::TexelV01::apply(breakdown);

        output << fields[0] << '\t' << target << '\t' << fields[3] << '\t' << fields[4]
               << '\t' << featureSet.materialCp << '\t' << breakdown.total << '\t'
               << v01Eval << '\t' << reconstructed << '\t'
               << (static_cast<double>(breakdown.total) - reconstructed) << '\t';

        bool first = true;
        for (std::size_t i = 0; i < Zero::Evaluation::TEXEL_FEATURE_COUNT; ++i) {
            const double value = featureSet.values[i];
            if (value == 0.0)
                continue;
            if (!first)
                output << ';';
            output << i << ':' << value;
            first = false;
        }
        output << '\n';

        ++accepted;
        if (accepted % 10000 == 0) {
            output.flush();
            std::cerr << "processed " << accepted << " positions\n";
        }
    }

    output.flush();
    if (!output) {
        std::cerr << "Write failure while producing Big Texel features\n";
        return EXIT_FAILURE;
    }

    std::cerr << "Big Texel feature extraction complete: accepted=" << accepted
              << " rejected=" << rejected << '\n';
    return rejected == 0 && accepted > 0 ? EXIT_SUCCESS : 2;
}

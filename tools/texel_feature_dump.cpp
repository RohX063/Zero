#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "evaluation.h"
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

std::string csvQuote(const std::string& value)
{
    std::string out = "\"";
    for (char c : value) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += '"';
    return out;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "Usage: zero_texel_feature_dump <input.tsv> <output.csv>\n"
                  << "TSV columns: position_key, FEN, target, phase, sources\n";
        return EXIT_FAILURE;
    }

    std::ifstream input(argv[1]);
    if (!input) {
        std::cerr << "Cannot open input TSV: " << argv[1] << '\n';
        return EXIT_FAILURE;
    }

    std::ofstream output(argv[2], std::ios::binary);
    if (!output) {
        std::cerr << "Cannot open output CSV: " << argv[2] << '\n';
        return EXIT_FAILURE;
    }

    Position::init();
    output << "position_key,target,phase,material,pawns,mobility,king_safety,threats,pst,total,sources\n";
    output << std::setprecision(10);

    std::string line;
    std::size_t lineNumber = 0;
    std::size_t accepted = 0;
    std::size_t rejected = 0;

    while (std::getline(input, line)) {
        ++lineNumber;
        if (line.empty())
            continue;

        const std::vector<std::string> fields = splitTabs(line);
        if (fields.size() != 5) {
            ++rejected;
            std::cerr << "Malformed TSV row " << lineNumber << ": expected 5 columns\n";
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
        if (end == fields[2].c_str() || *end != '\0' || target < 0.0 || target > 1.0) {
            ++rejected;
            std::cerr << "Invalid target at row " << lineNumber << ": " << fields[2] << '\n';
            continue;
        }

        const EvaluationBreakdown b = evaluatePositionBreakdown(position);
        const int recomposed = b.material + b.pawns + b.mobility
                             + b.kingSafety + b.threats + b.pst;
        if (recomposed != b.total) {
            ++rejected;
            std::cerr << "Internal breakdown mismatch at row " << lineNumber << '\n';
            continue;
        }

        output << csvQuote(fields[0]) << ','
               << target << ','
               << csvQuote(fields[3]) << ','
               << b.material << ','
               << b.pawns << ','
               << b.mobility << ','
               << b.kingSafety << ','
               << b.threats << ','
               << b.pst << ','
               << b.total << ','
               << csvQuote(fields[4]) << '\n';

        ++accepted;
        if (accepted % 10000 == 0) {
            output.flush();
            std::cerr << "processed " << accepted << " positions\n";
        }
    }

    output.flush();
    if (!output) {
        std::cerr << "Write failure while producing feature CSV\n";
        return EXIT_FAILURE;
    }

    std::cerr << "feature extraction complete: accepted=" << accepted
              << " rejected=" << rejected << '\n';
    return rejected == 0 ? EXIT_SUCCESS : 2;
}

#ifndef ZERO_EVALUATION_TEXEL_FEATURES_H
#define ZERO_EVALUATION_TEXEL_FEATURES_H

#include "../position.h"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace Zero::Evaluation {

inline constexpr std::size_t TEXEL_FEATURE_COUNT = 324;
using TexelFeatureVector = std::array<double, TEXEL_FEATURE_COUNT>;
using TexelParameterVector = std::array<double, TEXEL_FEATURE_COUNT>;

struct TexelFeatureSet {
    TexelFeatureVector values{};
    int materialCp = 0;
};

// Source-derived coefficient defaults and the V0.1 block-calibrated starting
// point. These are offline tuning artifacts; they do not alter production HCE.
TexelParameterVector defaultTexelParameters();
TexelParameterVector v01StartTexelParameters();
std::array<std::string, TEXEL_FEATURE_COUNT> texelFeatureNames();

// Extracts 324 signed linear features from ZERO's current HCE implementation.
// The feature vector excludes material, which remains the fixed cp anchor.
TexelFeatureSet extractTexelFeatures(const Position& position);

double reconstructTexelScore(const TexelFeatureSet& features,
                             const TexelParameterVector& parameters);

} // namespace Zero::Evaluation

#endif

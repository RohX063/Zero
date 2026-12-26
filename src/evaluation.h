#ifndef ZERO_EVALUATION_H
#define ZERO_EVALUATION_H

#include "position.h"
#include "evaluation/material.h"
#include "evaluation/pawns.h"
#include "evaluation/mobility.h"
#include "evaluation/king.h"
#include "evaluation/threats.h"

struct EvaluationBreakdown {
    int material = 0;
    int pawns = 0;
    int mobility = 0;
    int kingSafety = 0;
    int threats = 0;
    int pst = 0;
    int total = 0;
};

// Returns the exact existing HCE component contributions and their sum.
// All values are from White's point of view, in the engine's centipawn scale.
EvaluationBreakdown evaluatePositionBreakdown(const Position& position);

int evaluatePosition(const Position& position);

#endif

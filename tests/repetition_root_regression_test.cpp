#include <cstdlib>
#include <deque>
#include <iostream>
#include <string>
#include <vector>

#include "move.h"
#include "movegen.h"
#include "position.h"
#include "repetition.h"
#include "search.h"
#include "types.h"

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

Move findMove(Position& position, const std::string& uci)
{
    for (const Move& move : generateLegalMoves(position, position.isWhiteToMove())) {
        std::string text;
        text += char('a' + Zero::file_of(move.from_sq()));
        text += char('1' + Zero::rank_of(move.from_sq()));
        text += char('a' + Zero::file_of(move.to_sq()));
        text += char('1' + Zero::rank_of(move.to_sq()));
        if (move.isPromotion())
            text += 'q';
        if (text == uci)
            return move;
    }
    return Move::none();
}

Zero::Key childKey(Position& position, const Move& move)
{
    Position child(position);
    StateInfo childState;
    child.doMove(move, childState);
    return child.key();
}

void appendOccurrence(std::deque<StateInfo>& history,
                      StateInfo*& tail,
                      Zero::Key key,
                      int halfmoveClock)
{
    history.emplace_back();
    StateInfo& state = history.back();
    state.key = key;
    state.halfmoveClock = halfmoveClock;
    state.isNullMove = false;
    state.previous = tail;
    tail = &state;
}

void appendTwice(std::deque<StateInfo>& history,
                 StateInfo*& tail,
                 Zero::Key key,
                 int& halfmoveClock)
{
    appendOccurrence(history, tail, key, halfmoveClock++);
    appendOccurrence(history, tail, key, halfmoveClock++);
}

} // namespace

int main()
{
    Position::init();

    // Regression 1: destination position has occurred twice in the history,
    // while the current parent position has occurred only once. The old
    // repetitionCount(parent) < 2 fast-path incorrectly rejected this move.
    Position helperPosition;
    require(helperPosition.loadFEN("4k3/8/8/8/8/8/8/R3K3 w - - 8 1"),
            "load helper regression position");

    const Move rookMove = findMove(helperPosition, "a1a2");
    require(rookMove.isOk(), "find legal a1a2 move");
    const Zero::Key destinationKey = childKey(helperPosition, rookMove);

    std::deque<StateInfo> helperHistory;
    StateInfo* helperTail = nullptr;
    int helperHalfmove = 10;
    appendTwice(helperHistory, helperTail, destinationKey, helperHalfmove);
    helperPosition.state()->previous = helperTail;

    require(Zero::Rules::repetitionCount(helperPosition) == 1,
            "parent position occurs only once");

    StateInfo* const helperState = helperPosition.state();
    StateInfo* const helperPrevious = helperState->previous;
    const Zero::Key helperKey = helperPosition.key();
    Position helperSnapshot(helperPosition);

    require(Zero::Rules::moveCausesThreefold(helperPosition, rookMove),
            "destination with two prior occurrences is detected as threefold");
    require(helperPosition.state() == helperState,
            "helper restores the original state pointer");
    require(helperPosition.state()->previous == helperPrevious,
            "helper preserves the original history chain");
    require(helperPosition.key() == helperKey,
            "helper preserves the original Zobrist key");
    require(helperPosition.recomputeKey() == helperKey,
            "helper leaves board and Zobrist key consistent");
    require(helperPosition.equals(helperSnapshot),
            "helper restores the original board and position state");

    // Regression 2: every legal root move from this rook-versus-king position
    // is made to lead to a destination key that has occurred twice before.
    // Root search must score each move as a draw before entering recursive
    // search. This also catches the former post-move call that applied the
    // candidate move a second time inside moveCausesThreefold().
    Position rootPosition;
    require(rootPosition.loadFEN("4k3/8/8/8/8/8/8/R3K3 w - - 8 1"),
            "load root regression position");
    const std::vector<Move> rootMoves =
        generateLegalMoves(rootPosition, rootPosition.isWhiteToMove());
    require(!rootMoves.empty(), "root regression position has legal moves");

    std::deque<StateInfo> rootHistory;
    StateInfo* rootTail = nullptr;
    int rootHalfmove = 10;
    for (const Move& move : rootMoves) {
        appendTwice(rootHistory, rootTail, childKey(rootPosition, move), rootHalfmove);
    }
    rootPosition.state()->previous = rootTail;

    require(Zero::Rules::repetitionCount(rootPosition) == 1,
            "root position itself is not repeated");

    StateInfo* const rootState = rootPosition.state();
    StateInfo* const rootPrevious = rootState->previous;
    const Zero::Key rootKey = rootPosition.key();
    Position rootSnapshot(rootPosition);

    Zero::Search::Worker worker(rootPosition);
    const Zero::Search::SearchResult result = worker.searchRoot(1);

    require(result.completed, "root repetition search completes");
    require(result.bestMove.isOk(), "root repetition search returns a legal move");
    require(result.score == Zero::VALUE_DRAW,
            "all root moves that create threefold are scored as draws");
    require(worker.nodes() == 0,
            "root repetition shortcut avoids recursive search for every candidate");
    require(rootPosition.state() == rootState,
            "root search restores the original state pointer");
    require(rootPosition.state()->previous == rootPrevious,
            "root search preserves the complete history chain");
    require(rootPosition.key() == rootKey,
            "root search preserves the original Zobrist key");
    require(rootPosition.recomputeKey() == rootKey,
            "root search leaves board and Zobrist key consistent");
    require(rootPosition.equals(rootSnapshot),
            "root search restores the original board and position state");

    std::cout << "repetition root regression: PASS\n";
    return EXIT_SUCCESS;
}

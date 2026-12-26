#!/usr/bin/env python3
"""ZERO-native SPSA tuner for the existing Null-Move Pruning parameter family.

No engine source is copied or modified by this tool. It controls ZERO through
its already-exposed UCI SearchParams and compares paired +/- parameter vectors
using the same opening prefixes with colours swapped.

The optimizer is resumable, uses actual quantized +/- parameter separation in
the SPSA gradient denominator, preserves a fixed HCE/search anchor, and keeps
the holdout set out of the tuning objective.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import queue
import random
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SCORE_RE = re.compile(r"\bscore\s+(cp\s+(-?\d+)|mate\s+(-?\d+))")
NODES_RE = re.compile(r"\bnodes\s+(\d+)")
NPS_RE = re.compile(r"\bnps\s+(\d+)")
DEPTH_RE = re.compile(r"\bdepth\s+(\d+)")
OPTION_RE = re.compile(r"^option name (.+?) type ")


@dataclasses.dataclass
class Param:
    name: str
    value: float
    lo: int
    hi: int
    c0: float
    a0: float

    def option_value(self) -> int:
        return int(round(max(self.lo, min(self.hi, self.value))))


@dataclasses.dataclass
class SearchReport:
    bestmove: str = "0000"
    score_cp: float = 0.0
    nodes: int = 0
    nps: int = 0
    depth: int = 0
    mate: Optional[int] = None


class UCIEngine:
    """UCI process with a reader thread so timeouts work on Windows and POSIX."""

    def __init__(self, path: str, options: Dict[str, int], timeout: float = 45.0):
        self.path = os.path.abspath(path)
        self.options = dict(options)
        self.timeout = timeout
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self.reader: Optional[threading.Thread] = None
        self.option_names: set[str] = set()

    def _reader_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for raw in self.proc.stdout:
                self.lines.put(raw.rstrip("\r\n"))
        finally:
            self.lines.put(None)

    def _send(self, command: str) -> None:
        if self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
            raise RuntimeError("UCI process is not running")
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def _readline(self, timeout: Optional[float] = None) -> str:
        try:
            item = self.lines.get(timeout=self.timeout if timeout is None else timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"timeout waiting for UCI output from {self.path}") from exc
        if item is None:
            code = self.proc.poll() if self.proc else None
            raise RuntimeError(f"UCI engine exited unexpectedly (code={code})")
        return item

    def _wait_for(self, token: str) -> List[str]:
        seen: List[str] = []
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            line = self._readline(max(0.01, deadline - time.monotonic()))
            seen.append(line)
            if token in line:
                return seen
        raise TimeoutError(f"timeout waiting for {token}")

    def start(self) -> None:
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        self.proc = subprocess.Popen(
            [self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.reader = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader.start()
        try:
            self._send("uci")
            uci_lines = self._wait_for("uciok")
            for line in uci_lines:
                match = OPTION_RE.match(line)
                if match:
                    self.option_names.add(match.group(1))
            required = set(self.options)
            missing = sorted(required - self.option_names)
            if missing:
                raise RuntimeError("engine does not expose required UCI options: " + ", ".join(missing))
            for name, value in self.options.items():
                self._send(f"setoption name {name} value {int(value)}")
            self.isready()
        except Exception:
            self.close()
            raise

    def isready(self) -> None:
        self._send("isready")
        self._wait_for("readyok")

    def set_options(self, options: Dict[str, int]) -> None:
        missing = sorted(set(options) - self.option_names)
        if missing:
            raise RuntimeError("engine does not expose required UCI options: " + ", ".join(missing))
        for name, value in options.items():
            self._send(f"setoption name {name} value {int(value)}")
        self.isready()

    def new_game(self) -> None:
        self._send("ucinewgame")
        self.isready()

    @staticmethod
    def _parse_info(line: str, report: SearchReport) -> None:
        score_match = SCORE_RE.search(line)
        if score_match:
            if score_match.group(2) is not None:
                report.score_cp = float(score_match.group(2))
                report.mate = None
            else:
                report.mate = int(score_match.group(3))
                report.score_cp = 32000.0 if report.mate > 0 else (-32000.0 if report.mate < 0 else 0.0)
        match = NODES_RE.search(line)
        if match:
            report.nodes = int(match.group(1))
        match = NPS_RE.search(line)
        if match:
            report.nps = int(match.group(1))
        match = DEPTH_RE.search(line)
        if match:
            report.depth = int(match.group(1))

    def search_moves(self, moves: Sequence[str], movetime_ms: int) -> SearchReport:
        command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        self._send(command)
        self._send(f"go movetime {max(1, int(movetime_ms))}")
        report = SearchReport()
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            line = self._readline(max(0.01, deadline - time.monotonic()))
            if line.startswith("info "):
                self._parse_info(line, report)
            elif line.startswith("bestmove "):
                parts = line.split()
                report.bestmove = parts[1] if len(parts) > 1 else "0000"
                return report
        raise TimeoutError("timeout waiting for movetime bestmove")

    def _search_position(self, position_command: str, depth: int) -> SearchReport:
        self._send(position_command)
        self._send(f"go depth {max(1, int(depth))}")
        report = SearchReport()
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            line = self._readline(max(0.01, deadline - time.monotonic()))
            if line.startswith("info "):
                self._parse_info(line, report)
            elif line.startswith("bestmove "):
                parts = line.split()
                report.bestmove = parts[1] if len(parts) > 1 else "0000"
                return report
        raise TimeoutError("timeout waiting for depth-limited bestmove")

    def search_fen(self, fen: str, depth: int) -> SearchReport:
        return self._search_position(f"position fen {fen}", depth)

    def search_start_moves(self, moves: Sequence[str], depth: int) -> SearchReport:
        command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        return self._search_position(command, depth)

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self._send("quit")
                    self.proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def __enter__(self) -> "UCIEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def load_params(path: Path) -> Tuple[List[Param], Dict[str, float], int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    params = []
    for name, item in raw["parameters"].items():
        params.append(Param(name, float(item["value"]), int(item["min"]), int(item["max"]),
                            float(item["c0"]), float(item["a0"])))
    schedule = raw.get("schedule", {})
    return params, schedule, int(schedule.get("seed", 20261116))


def config(params: Sequence[Param]) -> Dict[str, int]:
    return {p.name: p.option_value() for p in params}


def clamp_value(param: Param, value: float) -> float:
    return max(float(param.lo), min(float(param.hi), value))


def perturb(params: Sequence[Param], signs: Sequence[int], iteration: int,
            gamma: float) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, float]]:
    plus: Dict[str, int] = {}
    minus: Dict[str, int] = {}
    ck_values: Dict[str, float] = {}
    for param, sign in zip(params, signs):
        ck = param.c0 / ((iteration + 1.0) ** gamma)
        plus[param.name] = int(round(max(param.lo, min(param.hi, param.value + sign * ck))))
        minus[param.name] = int(round(max(param.lo, min(param.hi, param.value - sign * ck))))
        ck_values[param.name] = ck
    return plus, minus, ck_values


def update_spsa(params: Sequence[Param], signs: Sequence[int], plus: Dict[str, int],
                minus: Dict[str, int], objective_delta: float, iteration: int,
                alpha: float, a_offset: float) -> Dict[str, float]:
    updates: Dict[str, float] = {}
    for param, sign in zip(params, signs):
        actual_separation = plus[param.name] - minus[param.name]
        if sign == 0 or actual_separation == 0:
            updates[param.name] = 0.0
            continue
        # Use the actual integer UCI perturbation distance. This avoids the
        # gradient-scale error caused by rounded/clipped perturbations.
        gradient = objective_delta / float(actual_separation)
        ak = param.a0 / ((iteration + a_offset + 1.0) ** alpha)
        delta = ak * gradient
        param.value = clamp_value(param, param.value + delta)
        updates[param.name] = delta
    return updates


def terminal_plus_score(report: SearchReport, plus_to_move: bool) -> Optional[float]:
    if report.bestmove != "0000":
        return None
    if report.mate is None:
        return 0.5
    # A terminal root with mate 0 means the side to move has been mated.
    side_to_move_points = 1.0 if report.mate > 0 else 0.0
    return side_to_move_points if plus_to_move else 1.0 - side_to_move_points


def soft_adjudication(score_cp: float, plus_to_move: bool) -> float:
    plus_score = score_cp if plus_to_move else -score_cp
    plus_score = max(-1200.0, min(1200.0, plus_score))
    return 0.5 + 0.5 * math.tanh(plus_score / 500.0)


def play_pair(plus_engine: UCIEngine, minus_engine: UCIEngine, opening: Sequence[str],
              plus_is_white: bool, movetime_ms: int, max_plies: int,
              adjudication_depth: int) -> Tuple[float, bool]:
    plus_engine.new_game()
    minus_engine.new_game()
    moves = list(opening)
    white_to_move = (len(moves) % 2 == 0)

    for _ in range(max_plies):
        plus_to_move = (white_to_move == plus_is_white)
        engine = plus_engine if plus_to_move else minus_engine
        report = engine.search_moves(moves, movetime_ms)
        terminal = terminal_plus_score(report, plus_to_move)
        if terminal is not None:
            return terminal, False
        if report.bestmove == "0000":
            return 0.5, False
        moves.append(report.bestmove)
        white_to_move = not white_to_move

    # The move cap is a tuning-only fallback, not a recorded game result.
    # Evaluate from the side-to-move and convert orientation to the '+' candidate.
    plus_to_move = (white_to_move == plus_is_white)
    engine = plus_engine if plus_to_move else minus_engine
    final = engine.search_start_moves(moves, adjudication_depth)
    terminal = terminal_plus_score(final, plus_to_move)
    if terminal is not None:
        return terminal, False
    return soft_adjudication(final.score_cp, plus_to_move), True


def load_lines(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def regression_guard(engine_path: str, candidate: Dict[str, int], anchor: Dict[str, int],
                     fens: Sequence[str], depth: int, hash_mb: int,
                     timeout: float, score_drop_cp: int) -> Tuple[float, float, List[str]]:
    if not fens:
        return 0.0, 1.0, []
    failures: List[str] = []
    node_ratios: List[float] = []
    base_options = {"Hash": hash_mb, **anchor}
    cand_options = {"Hash": hash_mb, **candidate}
    with UCIEngine(engine_path, base_options, timeout) as base_eng, \
         UCIEngine(engine_path, cand_options, timeout) as cand_eng:
        for fen in fens:
            base_eng.new_game()
            cand_eng.new_game()
            base = base_eng.search_fen(fen, depth)
            cand = cand_eng.search_fen(fen, depth)
            if base.nodes > 0 and cand.nodes > 0:
                node_ratios.append(cand.nodes / base.nodes)
            if cand.bestmove != base.bestmove and cand.score_cp <= base.score_cp - score_drop_cp:
                failures.append(fen)
    rate = len(failures) / len(fens)
    ratio = sum(node_ratios) / len(node_ratios) if node_ratios else 1.0
    return rate, ratio, failures


def atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="ZERO NMP SPSA Phase 1")
    parser.add_argument("--engine", required=True, help="Frozen ZERO Texel V0.1 executable")
    parser.add_argument("--param-file", default="tuning/nmp_spsa_params.json")
    parser.add_argument("--openings", default="tuning/openings24.txt")
    parser.add_argument("--regression", default="tuning/regression.fen")
    parser.add_argument("--state", default="tuning/nmp_spsa_state.json")
    parser.add_argument("--best-file", default="tuning/nmp_spsa_best.json")
    parser.add_argument("--history", default="tuning/nmp_spsa_history.jsonl")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--games-per-iteration", type=int, default=12,
                        help="even number; each opening pair is played with colours swapped")
    parser.add_argument("--movetime", type=int, default=50)
    parser.add_argument("--max-plies", type=int, default=180)
    parser.add_argument("--adjudication-depth", type=int, default=10)
    parser.add_argument("--regression-depth", type=int, default=8)
    parser.add_argument("--score-drop-cp", type=int, default=80)
    parser.add_argument("--regression-penalty", type=float, default=100.0,
                        help="objective points deducted per unit regression failure rate")
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--probe-only", action="store_true",
                        help="verify UCI NMP options and run a short search; no tuning")
    args = parser.parse_args()

    if args.games_per_iteration < 2 or args.games_per_iteration % 2:
        parser.error("--games-per-iteration must be even and >= 2")
    if args.iterations < 1 or args.max_plies < 1:
        parser.error("iterations and max-plies must be positive")
    if args.hash < 1 or args.movetime < 1:
        parser.error("hash and movetime must be positive")

    engine_path = os.path.abspath(args.engine)
    if not os.path.isfile(engine_path):
        raise SystemExit(f"engine executable not found: {engine_path}")
    engine_sha256 = sha256_file(engine_path)
    param_path = Path(args.param_file)
    params, schedule, default_seed = load_params(param_path)
    seed = default_seed if args.seed is None else args.seed
    alpha = float(schedule.get("alpha", 0.602))
    gamma = float(schedule.get("gamma", 0.101))
    a_offset = float(schedule.get("a_offset", 100.0))
    anchor = config(params)
    opening_lines = load_lines(Path(args.openings))
    openings = [line.split() for line in opening_lines]
    regression_fens = load_lines(Path(args.regression))

    required_options = {"Hash": args.hash, **anchor}
    if args.dry_run:
        rng = random.Random(seed)
        signs = [1 if rng.random() < 0.5 else -1 for _ in params]
        plus, minus, ck = perturb(params, signs, 0, gamma)
        print(json.dumps({
            "engine": engine_path,
            "frozen_search_evaluation_anchor": anchor,
            "tuned_parameters": list(anchor),
            "plus": plus,
            "minus": minus,
            "initial_ck": ck,
            "iterations": args.iterations,
            "games_per_iteration": args.games_per_iteration,
            "total_game_budget": args.iterations * args.games_per_iteration,
            "opening_prefixes": len(openings),
            "regression_positions": len(regression_fens),
            "holdout_used": False,
            "alpha": alpha,
            "gamma": gamma,
            "a_offset": a_offset,
        }, indent=2))
        return 0

    # The probe validates that all NMP controls are exposed by this exact binary.
    if args.probe_only:
        with UCIEngine(engine_path, required_options, args.timeout) as probe:
            report = probe.search_moves([], min(args.movetime, 100))
            print(json.dumps({
                "uci_options_verified": sorted(probe.option_names.intersection(required_options)),
                "required_nmp_options": list(anchor),
                "probe_bestmove": report.bestmove,
                "probe_depth": report.depth,
                "probe_nodes": report.nodes,
                "probe_score_cp": report.score_cp,
                "status": "PASS" if report.bestmove != "0000" else "CHECK_TERMINAL_POSITION",
            }, indent=2))
        return 0

    state_path = Path(args.state)
    best_path = Path(args.best_file)
    history_path = Path(args.history)
    start_iteration = 0
    best = {"objective": -1.0e30, "params": anchor, "iteration": 0}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("parameter_names") != list(anchor):
            raise SystemExit("existing state has a different NMP parameter schema; use --fresh or another --state path")
        previous_config = state.get("run_config", {})
        compatibility = {
            "engine": engine_path,
            "engine_sha256": engine_sha256,
            "games_per_iteration": args.games_per_iteration,
            "movetime": args.movetime,
            "max_plies": args.max_plies,
            "adjudication_depth": args.adjudication_depth,
            "regression_depth": args.regression_depth,
            "hash": args.hash,
        }
        mismatches = [key for key, value in compatibility.items()
                      if key in previous_config and previous_config[key] != value]
        if mismatches:
            raise SystemExit("existing SPSA state was created with different "
                             + ", ".join(mismatches)
                             + "; use new --state/--best-file/--history paths for a fresh experiment")
        start_iteration = int(state.get("completed_iterations", 0))
        for param in params:
            param.value = float(state["theta"][param.name])
        best = state.get("best", best)

    print(f"ZERO NMP SPSA: iterations {start_iteration + 1}..{args.iterations}; "
          f"games/iteration={args.games_per_iteration}; total budget={args.iterations * args.games_per_iteration}")
    print(f"Frozen evaluator/search anchor: {engine_path}")
    print(f"Tuning {len(params)} NMP parameters; LMR and HCE are not modified.")
    print(f"Opening prefixes={len(openings)}; regression positions={len(regression_fens)}; holdout unused.")

    for k in range(start_iteration, args.iterations):
        rng = random.Random(seed + k * 7919)
        signs = [1 if rng.random() < 0.5 else -1 for _ in params]
        plus_cfg, minus_cfg, ck_values = perturb(params, signs, k, gamma)

        with UCIEngine(engine_path, {"Hash": args.hash, **plus_cfg}, args.timeout) as plus_engine, \
             UCIEngine(engine_path, {"Hash": args.hash, **minus_cfg}, args.timeout) as minus_engine:
            total_plus_score = 0.0
            game_results: List[float] = []
            soft_adjudications = 0
            pair_count = args.games_per_iteration // 2
            opening_rng = random.Random(seed ^ (k * 104729 + 0x5A17))
            indices = [opening_rng.randrange(len(openings)) for _ in range(pair_count)] if openings else [0] * pair_count
            for pair_index, opening_index in enumerate(indices):
                opening = openings[opening_index] if openings else []
                # Common opening prefix, then swap the +/- candidates' colours.
                score_plus_white, soft_white = play_pair(
                    plus_engine, minus_engine, opening, True,
                    args.movetime, args.max_plies, args.adjudication_depth)
                score_plus_black, soft_black = play_pair(
                    plus_engine, minus_engine, opening, False,
                    args.movetime, args.max_plies, args.adjudication_depth)
                game_results.extend((score_plus_white, score_plus_black))
                soft_adjudications += int(soft_white) + int(soft_black)
                total_plus_score += score_plus_white + score_plus_black

        match_score_plus = total_plus_score / args.games_per_iteration
        plus_reg = regression_guard(engine_path, plus_cfg, anchor, regression_fens,
                                    args.regression_depth, args.hash, args.timeout, args.score_drop_cp)
        minus_reg = regression_guard(engine_path, minus_cfg, anchor, regression_fens,
                                     args.regression_depth, args.hash, args.timeout, args.score_drop_cp)
        plus_obj = 100.0 * match_score_plus - args.regression_penalty * plus_reg[0]
        minus_obj = 100.0 * (1.0 - match_score_plus) - args.regression_penalty * minus_reg[0]
        objective_delta = plus_obj - minus_obj

        updates = update_spsa(params, signs, plus_cfg, minus_cfg, objective_delta,
                              k, alpha, a_offset)
        theta_after = {p.name: p.value for p in params}
        rec = {
            "iteration": k + 1,
            "opening_indices": indices,
            "plus_parameters": plus_cfg,
            "minus_parameters": minus_cfg,
            "plus_score": match_score_plus,
            "plus_games": game_results,
            "soft_adjudications": soft_adjudications,
            "exact_terminal_games": args.games_per_iteration - soft_adjudications,
            "plus_regression_failure_rate": plus_reg[0],
            "minus_regression_failure_rate": minus_reg[0],
            "plus_node_ratio_vs_anchor": plus_reg[1],
            "minus_node_ratio_vs_anchor": minus_reg[1],
            "plus_regression_fens": plus_reg[2],
            "minus_regression_fens": minus_reg[2],
            "plus_objective": plus_obj,
            "minus_objective": minus_obj,
            "objective_delta": objective_delta,
            "ck": ck_values,
            "parameter_updates": updates,
            "theta_after": theta_after,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec, sort_keys=True) + "\n")

        if plus_reg[0] == 0.0 and plus_obj > float(best.get("objective", -1.0e30)):
            best = {"iteration": k + 1, "objective": plus_obj,
                    "params": plus_cfg, "score": match_score_plus,
                    "regression_failure_rate": plus_reg[0],
                    "node_ratio_vs_anchor": plus_reg[1], "candidate": "plus"}
            atomic_json(best_path, best)
        if minus_reg[0] == 0.0 and minus_obj > float(best.get("objective", -1.0e30)):
            best = {"iteration": k + 1, "objective": minus_obj,
                    "params": minus_cfg, "score": 1.0 - match_score_plus,
                    "regression_failure_rate": minus_reg[0],
                    "node_ratio_vs_anchor": minus_reg[1], "candidate": "minus"}
            atomic_json(best_path, best)

        state = {
            "schema_version": 1,
            "parameter_names": list(anchor),
            "completed_iterations": k + 1,
            "theta": theta_after,
            "anchor": anchor,
            "best": best,
            "seed": seed,
            "schedule": {"alpha": alpha, "gamma": gamma, "a_offset": a_offset},
            "run_config": {
                "engine": engine_path, "engine_sha256": engine_sha256,
                "iterations": args.iterations,
                "games_per_iteration": args.games_per_iteration,
                "movetime": args.movetime, "max_plies": args.max_plies,
                "adjudication_depth": args.adjudication_depth,
                "regression_depth": args.regression_depth,
                "hash": args.hash,
            },
        }
        atomic_json(state_path, state)
        print(
            f"iter={k+1:04d} score+={match_score_plus:.3f} "
            f"objΔ={objective_delta:+.3f} "
            f"reg+={plus_reg[0]:.3f} reg-={minus_reg[0]:.3f} "
            f"soft={soft_adjudications}/{args.games_per_iteration} "
            f"nodes+={plus_reg[1]:.3f} nodes-={minus_reg[1]:.3f} "
            f"best={float(best.get('objective', -1.0e30)):+.2f}", flush=True
        )

    final = {
        "project": "ZERO NMP SPSA Phase 1",
        "completed_iterations": args.iterations,
        "games_per_iteration": args.games_per_iteration,
        "nominal_game_budget": args.iterations * args.games_per_iteration,
        "best": best,
        "final_theta": {p.name: p.value for p in params},
        "anchor": anchor,
        "engine": engine_path,
        "engine_sha256": engine_sha256,
        "holdout_used": False,
        "note": "SPSA output is a candidate. Validate on a separate paired match and reserved positions before promotion.",
    }
    atomic_json(state_path.with_name("nmp_spsa_summary.json"), final)
    print("NMP_SPSA_COMPLETE")
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

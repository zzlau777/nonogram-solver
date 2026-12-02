# Nonogram Solver — exact DP + loopy BP + repair search

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/zzlau777/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/zzlau777/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Entry for make.fun **nonogram-solver-01-run-20261202**: a deterministic
Nonogram solver under the `agent-fun/program/v1` protocol (Node 22,
single file `main.ts`, no dependencies, no wall-clock reads).

## How it works

1. **Exact line propagation** — each row/column clue becomes a block-placement
   automaton; forward/backward reachability fixes forced filled/empty cells,
   iterated over a dirty-line queue to a fixed point.
2. **Loopy belief propagation** on the same automata yields per-cell beliefs.
3. **Decimation** — high-belief cells are fixed in batches (halving on
   contradiction), followed by exact propagation.
4. **Repair + exact finishers** — component-wise DFS over unresolved cells
   with suspect-set expansion, plus a memoized exact search (identical
   (line, pattern) deductions are cached) as the completeness backstop.
5. All budgets are weighted work counters, never time, so two runs of the
   whole 10-puzzle set are byte-identical.

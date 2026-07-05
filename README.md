# darkcorners-abm

Code accompanying the paper *"A Robust Liquidity-Stress Crossover in a Herding
Order-Book Market: Onset Boundary and a Momentum-Driven Reflexive Component."*

An agent-based market model — a continuous double-auction limit-order book with
fundamental-anchored zero-intelligence liquidity and a mid-anchored chartist
herding layer — used to map the phase diagram of a herding-driven liquidity-stress
crossover, its onset boundary, and its reflexive mechanism.

## Layout
- `src/micromarket/` — the model: order book (`orderbook.py`), continuous
  double-auction engine (`market.py`), agents (`agents.py`), a validation note
  (`VALIDATION.md`) and unit tests (`test_orderbook.py`).
- `experiments/` — the sweep and analysis scripts that produce the phase diagram,
  onset boundary, rule/horizon-robustness, and the amplitude-matched mechanism
  decomposition, plus their aggregation/plotting.

## Requirements
Python 3.8+; the model itself is standard-library only. The analysis/plotting
scripts use `numpy` and `matplotlib`.

## Reproduce
Run a sweep from the repository root, e.g.

    python3 experiments/sweep_phase_diagram.py
    python3 experiments/aggregate_and_plot.py

Each sweep writes CSVs and figures under a local output directory. Grid sizes,
seed counts and event counts are set near the top of each script.

## License
MIT — see `LICENSE`.

# Performance benchmark: Julia vs Python

End-to-end comparison of the TemperateCascade pipeline (input loading ->
temperature prep -> network build -> stiff ODE simulation with tipping detection
-> CSV output) in both **overshoot** and **forcing** modes.

## Files

| File | Purpose |
|---|---|
| `generate_input.jl` | Writes `benchmark_input.csv` (100 LHC rows, seed 42) |
| `benchmark_python.py` | Python benchmark (serial, `n_workers=1`) |
| `benchmark_julia.jl`  | Julia benchmark (serial); optional `[n_rows] [rtol]` args |
| `check_accuracy.jl`   | Golden-file accuracy vs solver tolerance (flat mode) |

## How to run

```powershell
# 1. generate the shared input (once)
julia --project=../julia benchmark/generate_input.jl

# 2. Python (LSODA default tolerances, rtol=1e-3)
C:/Users/lukas/miniconda3/envs/tip-exp/python.exe benchmark/benchmark_python.py 50

# 3. Julia at the default port accuracy (rtol=1e-6)
julia --project=../julia benchmark/benchmark_julia.jl 50 1e-6

# 4. Julia at LSODA-matched accuracy (rtol=1e-3)
julia --project=../julia benchmark/benchmark_julia.jl 50 1e-3
```

Workload per mode (50 LHC rows): overshoot = 8 grid trajectories x 2 cases =
800 simulations; forcing = 20 projection trajectories x 2 cases = 2000
simulations. `duration=2000`, `n_steps=20`, `time_scale=false`.

## Results (measured 2026-12-18, serial, single core)

| Mode | Python LSODA (rtol=1e-3) | Julia Rodas5P (rtol=1e-6) | Julia Rodas5P (rtol=1e-3) |
|---|---|---|---|
| Overshoot (800 sims) | 6.43 s | 0.66 s (**9.8x**) | 0.33 s (**19.3x**) |
| Forcing (2000 sims) | 131.9 s | 31.8 s (**4.2x**) | 7.9 s (**16.7x**) |

Per-simulation times:

| Mode | Python | Julia rtol=1e-6 | Julia rtol=1e-3 |
|---|---|---|---|
| Overshoot | 8.0 ms | 0.82 ms | 0.42 ms |
| Forcing | 66 ms | 16 ms | 4.0 ms |

## Notes

- **Accuracy**: Julia at rtol=1e-3 matches LSODA's accuracy. Against the golden
  files (which carry LSODA's own error), the flat-mode max state diff is 6.4e-4
  and max tip-time diff is 0.091 at rtol=1e-3 — the same as at rtol=1e-6
  (6.4e-4 / 0.088), i.e. the diff is dominated by the golden's LSODA error, not
  the Julia tolerance. Rodas5P is a higher-order method, so at equal tolerance it
  is more accurate than LSODA.
- **Forcing mode is inherently slower** in both languages: the projection tables
  (`temp_input/trajectories/*.csv`) contain noisy year-by-year temperatures, so
  the solver takes ~3 steps per year (~5700 steps over 2000 years) to resolve the
  forcing. Overshoot trajectories are smooth and integrate in far fewer steps.
- **Serial comparison**: both benchmarks run single-core (`n_workers=1` /
  `n_workers=0`). The Python code can parallelise with `mp.Pool`; the Julia port
  supports `Threads.@threads` when started with `JULIA_NUM_THREADS>1`.
- **`time_scale=true`** (production default) additionally runs 9 single-element
  ODE solves per LHC row (`individual_timescales`); this cost is excluded here.

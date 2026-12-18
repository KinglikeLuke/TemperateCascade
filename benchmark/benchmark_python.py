"""End-to-end performance benchmark for the Python implementation.

Runs the full pipeline (input loading -> temperature prep -> network build ->
simulation -> CSV output) for the overshoot and forcing modes, serial (n_workers=1),
and prints wall times. Uses the shared benchmark/benchmark_input.csv.

Run:  C:/Users/lukas/miniconda3/envs/tip-exp/python.exe benchmark/benchmark_python.py [n_rows]
"""
import importlib.util
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "MAIN_cluster_earth_system_complete_no_enso.py"
INPUT_FILE = ROOT / "benchmark" / "benchmark_input.csv"
LIMITS_FILE = ROOT / "start_ensemble" / "limits.json"
FORCING_PATH = ROOT / "temp_input" / "trajectories"

N_ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 100

# Load the module (no import-time side effects in the current version).
spec = importlib.util.spec_from_file_location("mc", SCRIPT)
mc = importlib.util.module_from_spec(spec)
sys.modules["mc"] = mc
spec.loader.exec_module(mc)


class _NullProgress:
    def __init__(self, *a, **k):
        pass

    def update(self, *a, **k):
        pass

    def close(self, *a, **k):
        pass


mc.tqdm = _NullProgress  # suppress the progress bar


def run_benchmark(mode):
    out = Path(tempfile.mkdtemp())
    run = mc.RunSettings(
        temperature_trajectory_kind=mode,
        duration=2000,
        n_steps=20,
        time_scale=False,
        long_save_name=out,
        limit_filename=LIMITS_FILE,
        input_file=INPUT_FILE,
        n_workers=1,
        startdate="2026-01-01",
    )
    overshoot_cfg = mc.OvershootConfig(
        overshoot_mode="grid",
        T_0=1.0,
        T_peak=(2.0, 3.0),
        T_lim=(1.5, 2.0),
        t_conv=(100.0, 500.0),
        T_peak_step=1.0,
        T_lim_step=0.5,
        t_conv_step=400.0,
    )
    forcing_cfg = mc.ForcingConfig(projection_path=FORCING_PATH)
    simulation_cfg = mc.SimulationConfig()
    cases = (
        mc.SimulationCase(index_values=("GIS", 1, 1.0), intervention="GIS", intervention_state=1),
        mc.SimulationCase(index_values=("none", 0, 1.0)),
    )
    spec = mc.ExperimentSpec("bench", ("intervention", "state", "strength"), cases)

    # limit the input file to N_ROWS
    df = mc.load_input_file(run)
    df = df.head(N_ROWS)
    real_read_csv = mc.pd.read_csv

    def fake_read_csv(p, **kwargs):
        if str(p).replace("\\", "/").endswith("benchmark_input.csv"):
            return df
        return real_read_csv(p, **kwargs)

    mc.pd.read_csv = fake_read_csv
    try:
        t0 = time.perf_counter()
        mc.run_model_experiment(spec, run, overshoot_cfg=overshoot_cfg,
                                forcing_cfg=forcing_cfg, simulation_cfg=simulation_cfg, n_workers=1)
        dt = time.perf_counter() - t0
    finally:
        mc.pd.read_csv = real_read_csv
    return dt


if __name__ == "__main__":
    print(f"Python benchmark: {N_ROWS} LHC rows, serial (n_workers=1), duration=2000, n_steps=20")
    for mode in ("overshoot", "forcing"):
        dt = run_benchmark(mode)
        print(f"  {mode:10s}: {dt:8.3f} s")

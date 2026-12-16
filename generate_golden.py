"""
Regenerate golden/dataframe.csv + golden/timing_dataframe.csv from the CURRENT (pre-refactor) code.

Run:  C:/Users/lukas/miniconda3/envs/tip-exp/python.exe generate_golden.py

The golden files are the regression anchor for test_golden_outputs_unchanged in
test_main_cluster.py. They must be produced by the pre-refactor code, i.e. run this
script BEFORE the refactor (or from a clean checkout).
"""
import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).with_name("MAIN_cluster_earth_system_complete_no_enso.py")
GOLDEN_DIR = Path(__file__).with_name("golden")

TINY = dict(
    duration=2000,
    n_steps=20,
    startdate="2026-01-01",
    experiment_name="eq",
    case_index_names=("intervention", "state", "strength"),
    case=dict(index_values=("GIS", 1, 1.0), intervention="GIS", intervention_state=1),
)


def _small_input_df() -> pd.DataFrame:
    """One deterministic LHC row with every earth-system column (midpoints of ELEMENTS)."""
    from start_ensemble.latin_probability_distribution import ELEMENTS

    row = {}
    for name, (lo, hi) in ELEMENTS.items():
        if name.startswith("pf_"):
            row[name] = 10 ** ((np.log10(lo) + np.log10(hi)) / 2)
        else:
            row[name] = (lo + hi) / 2
    return pd.DataFrame([row])


def _load_current():
    """Import the current script, neutralising its import-time side effects."""
    small_df = _small_input_df()
    real_read_csv = pd.read_csv

    def fake_read_csv(p, **kwargs):
        if str(p).replace("\\", "/").endswith("sobol_prob.txt"):
            return small_df
        return real_read_csv(p, **kwargs)

    fake = types.ModuleType("start_ensemble.latin_probability_distribution")
    fake.update_limits = lambda: None

    pd.read_csv = fake_read_csv
    sys.modules["start_ensemble.latin_probability_distribution"] = fake
    try:
        spec = importlib.util.spec_from_file_location("main_cluster_current", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules["main_cluster_current"] = module
        spec.loader.exec_module(module)
    finally:
        pd.read_csv = real_read_csv
        sys.modules.pop("start_ensemble.latin_probability_distribution", None)
    return module


def main():
    mc = _load_current()
    out = Path(tempfile.mkdtemp())
    mc.DURATION = TINY["duration"]
    mc.N_STEPS = TINY["n_steps"]
    mc.TEMPERATURE_TRAJECTORY_KIND = "overshoot"
    mc.time_scale = False
    mc.long_save_name = str(out)
    mc.startdate = TINY["startdate"]
    spec = mc.ExperimentSpec(
        name=TINY["experiment_name"],
        temperature_mode="flat",
        case_index_names=TINY["case_index_names"],
        cases=(mc.SimulationCase(**TINY["case"]),),
    )
    folder = Path(mc.prepare_folder(spec.name))
    mc.run_model_experiment(spec, n_workers=1)

    GOLDEN_DIR.mkdir(exist_ok=True)
    shutil.copy2(folder / "dataframe.csv", GOLDEN_DIR / "dataframe.csv")
    shutil.copy2(folder / "timing_dataframe.csv", GOLDEN_DIR / "timing_dataframe.csv")
    print(f"Golden files written to {GOLDEN_DIR}")


if __name__ == "__main__":
    main()

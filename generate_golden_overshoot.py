"""Generate golden/overshoot_*.csv from the CURRENT (pre-refactor) Python code.

Runs a small overshoot grid (T_peak x T_lim x t_conv) with two cases
(GIS intervened to state 1, and no intervention) and writes the outputs to
golden/overshoot_dataframe.csv + golden/overshoot_timing_dataframe.csv.

Run:  C:/Users/lukas/miniconda3/envs/tip-exp/python.exe generate_golden_overshoot.py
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
    experiment_name="eq_overshoot",
    case_index_names=("intervention", "state", "strength"),
    cases=(
        dict(index_values=("GIS", 1, 1.0), intervention="GIS", intervention_state=1),
        dict(index_values=("none", 0, 1.0), intervention=None, intervention_state=None),
    ),
    overshoot=dict(
        overshoot_mode="grid",
        T_0=1.0,
        T_peak=(2.0, 3.0),
        T_lim=(1.5, 2.0),
        t_conv=(100.0, 500.0),
        T_peak_step=1.0,
        T_lim_step=0.5,
        t_conv_step=400.0,
    ),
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
    """Import the current script, keeping the small_df patch active for the whole run."""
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
        spec = importlib.util.spec_from_file_location("main_cluster_overshoot", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules["main_cluster_overshoot"] = module
        spec.loader.exec_module(module)
    except Exception:
        pd.read_csv = real_read_csv
        sys.modules.pop("start_ensemble.latin_probability_distribution", None)
        raise
    return module, real_read_csv


def main():
    mc, real_read_csv = _load_current()
    try:
        out = Path(tempfile.mkdtemp())
        run = mc.RunSettings(
            temperature_trajectory_kind="overshoot",
            duration=TINY["duration"],
            n_steps=TINY["n_steps"],
            time_scale=False,
            long_save_name=str(out),
            startdate=TINY["startdate"],
            n_workers=1,
        )
        overshoot_cfg = mc.OvershootConfig(**TINY["overshoot"])
        spec = mc.ExperimentSpec(
            name=TINY["experiment_name"],
            case_index_names=TINY["case_index_names"],
            cases=tuple(mc.SimulationCase(**c) for c in TINY["cases"]),
        )
        folder = Path(mc.prepare_folder(spec.name, run))
        mc.run_model_experiment(spec, run, overshoot_cfg=overshoot_cfg, n_workers=1)
    finally:
        pd.read_csv = real_read_csv
        sys.modules.pop("start_ensemble.latin_probability_distribution", None)

    GOLDEN_DIR.mkdir(exist_ok=True)
    shutil.copy2(folder / "dataframe.csv", GOLDEN_DIR / "overshoot_dataframe.csv")
    shutil.copy2(folder / "timing_dataframe.csv", GOLDEN_DIR / "overshoot_timing_dataframe.csv")
    print(f"Overshoot golden files written to {GOLDEN_DIR}")


if __name__ == "__main__":
    main()

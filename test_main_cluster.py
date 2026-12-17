"""
Characterization + equivalence tests for MAIN_cluster_earth_system_complete_no_enso.py.

Purpose: pin down the CURRENT behaviour so the refactor (config dataclasses handed through
methods, like data_analysis.py) can be checked against it.

Two equivalence mechanisms:
  1. Frozen snapshot: MAIN_cluster_earth_system_complete_no_enso_original.py is run next to
     the (refactored) main module with an identical tiny deterministic config; the resulting
     dataframes must be identical.
  2. Golden files: golden/dataframe.csv + golden/timing_dataframe.csv were produced by the
     pre-refactor code (run generate_golden.py); the refactored module must reproduce them.

Run from the folder containing the script:
    pytest test_main_cluster.py -v

The script's import-time side effects (update_limits() file write, module-level
pd.read_csv / json.load) are neutralised when loading the modules under test.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # must happen before pyplot is imported anywhere

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).with_name("MAIN_cluster_earth_system_complete_no_enso.py")
ORIGINAL = Path(__file__).with_name("MAIN_cluster_earth_system_complete_no_enso_original.py")
GOLDEN_DIR = Path(__file__).with_name("golden")

# Tiny deterministic experiment used by the equivalence + golden tests.
TINY = dict(
    duration=2000,
    n_steps=20,
    startdate="2026-01-01",
    experiment_name="eq",
    case_index_names=("intervention", "state", "strength"),
    case=dict(index_values=("GIS", 1, 1.0), intervention="GIS", intervention_state=1),
)
N_INDEX_LEVELS = 8  # lhc, T_peak, T_lim, t_conv, intervention, state, strength, component


# --------------------------------------------------------------------------- #
# Loading the scripts as modules (import side effects neutralised)
# --------------------------------------------------------------------------- #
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


def _load_module(name: str, path: Path, small_df: pd.DataFrame):
    """Import `path` as module `name`, neutralising the script's import-time side effects."""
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
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        pd.read_csv = real_read_csv
        sys.modules.pop("start_ensemble.latin_probability_distribution", None)
    return module


@pytest.fixture(scope="session")
def small_df():
    return _small_input_df()


@pytest.fixture(scope="session")
def mc(small_df):
    """The module under test (current or refactored)."""
    return _load_module("main_cluster", SCRIPT, small_df)


@pytest.fixture(scope="session")
def orig(small_df):
    """The frozen pre-refactor snapshot."""
    if not ORIGINAL.is_file():
        pytest.skip("frozen snapshot MAIN_cluster_earth_system_complete_no_enso_original.py not present")
    return _load_module("main_cluster_original", ORIGINAL, small_df)


# --------------------------------------------------------------------------- #
# Tiny deterministic experiment drivers (old API vs new API)
# --------------------------------------------------------------------------- #
def _read_results(folder: Path):
    state = pd.read_csv(folder / "dataframe.csv", index_col=list(range(N_INDEX_LEVELS)))
    timing = pd.read_csv(folder / "timing_dataframe.csv", index_col=list(range(N_INDEX_LEVELS)))
    return state, timing


def run_tiny_old(orig, out_dir: Path):
    """Drive the pre-refactor API with the tiny deterministic config."""
    orig.DURATION = TINY["duration"]
    orig.N_STEPS = TINY["n_steps"]
    orig.TEMPERATURE_TRAJECTORY_KIND = "overshoot"
    orig.time_scale = False
    orig.long_save_name = str(out_dir)
    orig.startdate = TINY["startdate"]
    spec = orig.ExperimentSpec(
        name=TINY["experiment_name"],
        temperature_mode="flat",
        case_index_names=TINY["case_index_names"],
        cases=(orig.SimulationCase(**TINY["case"]),),
    )
    folder = Path(orig.prepare_folder(spec.name))
    orig.run_model_experiment(spec, n_workers=1)
    return _read_results(folder)


def run_tiny_new(mc, out_dir: Path, small_df, monkeypatch):
    """Drive the refactored API with the tiny deterministic config."""
    monkeypatch.setattr(mc, "load_input_file", lambda run: small_df)
    run = mc.RunSettings(
        temperature_trajectory_kind="overshoot",
        duration=TINY["duration"],
        n_steps=TINY["n_steps"],
        time_scale=False,
        long_save_name=out_dir,
        startdate=TINY["startdate"],
        n_workers=1,
    )
    overshoot_cfg = mc.OvershootConfig(overshoot_mode="flat", T_lim=(1.5, 2.5), T_lim_step=0.5)
    forcing_cfg = mc.ForcingConfig()
    simulation_cfg = mc.SimulationConfig()
    spec = mc.ExperimentSpec(
        name=TINY["experiment_name"],
        case_index_names=TINY["case_index_names"],
        cases=(mc.SimulationCase(**TINY["case"]),),
    )
    folder = Path(mc.prepare_folder(spec.name, run, forcing_cfg))
    mc.run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg)
    return _read_results(folder)


def run_tiny_forcing_old(orig, out_dir: Path, projection_dir: Path):
    """Drive the pre-refactor API with the tiny deterministic forcing config."""
    orig.DURATION = TINY["duration"]
    orig.N_STEPS = TINY["n_steps"]
    orig.TEMPERATURE_TRAJECTORY_KIND = "forcing"
    orig.time_scale = False
    orig.long_save_name = str(out_dir)
    orig.startdate = TINY["startdate"]
    orig.FORCING_PROJECTION_PATH = str(projection_dir)
    orig.FORCING_TIME_COLUMN = "timebounds"
    orig.FORCING_TEMPERATURE_COLUMN = "*"
    orig.FORCING_TIME_ZERO = 2020.0
    orig.FORCING_EXTRAPOLATION = "edge"
    spec = orig.ExperimentSpec(
        name=TINY["experiment_name"],
        temperature_mode="flat",   # ignored in forcing mode
        case_index_names=TINY["case_index_names"],
        cases=(orig.SimulationCase(**TINY["case"]),),
    )
    folder = Path(orig.prepare_folder(spec.name))
    orig.run_model_experiment(spec, n_workers=1)
    return _read_results(folder)


def run_tiny_forcing_new(mc, out_dir: Path, projection_dir: Path, small_df, monkeypatch):
    """Drive the refactored API with the tiny deterministic forcing config."""
    monkeypatch.setattr(mc, "load_input_file", lambda run: small_df)
    run = mc.RunSettings(
        temperature_trajectory_kind="forcing",
        duration=TINY["duration"],
        n_steps=TINY["n_steps"],
        time_scale=False,
        long_save_name=out_dir,
        startdate=TINY["startdate"],
        n_workers=1,
    )
    forcing_cfg = mc.ForcingConfig(projection_path=projection_dir, time_column="timebounds",
                                   temperature_column="*", time_zero=2020.0, extrapolation="edge")
    overshoot_cfg = mc.OvershootConfig()
    simulation_cfg = mc.SimulationConfig()
    spec = mc.ExperimentSpec(
        name=TINY["experiment_name"],
        case_index_names=TINY["case_index_names"],
        cases=(mc.SimulationCase(**TINY["case"]),),
    )
    folder = Path(mc.prepare_folder(spec.name, run, forcing_cfg))
    mc.run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg)
    return _read_results(folder)


def _assert_same(a: pd.DataFrame, b: pd.DataFrame):
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12, check_dtype=False)


# =========================================================================== #
# Characterization: prepare_overshoots
# =========================================================================== #
class TestPrepareOvershoots:
    def test_flat(self, mc):
        T_0s, T_lims, T_peaks, t_convs = mc.prepare_overshoots(mc.OvershootConfig(overshoot_mode="flat"))
        expected = np.arange(0.0, 2.25, 0.5)   # T_lim range (0, 2) with step 0.5
        np.testing.assert_array_equal(T_0s, expected)
        np.testing.assert_array_equal(T_peaks, expected)
        np.testing.assert_array_equal(T_lims, expected)
        np.testing.assert_array_equal(t_convs, np.zeros_like(expected))

    def test_flat_old_values_reproducible(self, mc):
        # The pre-refactor flat scenarios [1.5, 2.0, 2.5] are reproduced by choosing the T_lim range.
        cfg = mc.OvershootConfig(overshoot_mode="flat", T_lim=(1.5, 2.5), T_lim_step=0.5)
        T_0s, T_lims, T_peaks, t_convs = mc.prepare_overshoots(cfg)
        np.testing.assert_array_equal(T_0s, [1.5, 2.0, 2.5])
        np.testing.assert_array_equal(T_peaks, [1.5, 2.0, 2.5])
        np.testing.assert_array_equal(T_lims, [1.5, 2.0, 2.5])
        np.testing.assert_array_equal(t_convs, [0.0, 0.0, 0.0])

    def test_grid(self, mc):
        T_0s, T_lims, T_peaks, t_convs = mc.prepare_overshoots(mc.OvershootConfig(overshoot_mode="grid"))
        T_peaks_grid = np.arange(2.0, 6.1, 0.5)
        T_lims_grid = np.arange(0.0, 2.1, 0.5)
        t_convs_grid = np.arange(100, 1001, 100)
        T_peaks_mesh, T_lims_mesh, t_convs_mesh = np.meshgrid(
            T_peaks_grid, T_lims_grid, t_convs_grid, indexing="ij")
        np.testing.assert_array_equal(T_peaks, T_peaks_mesh.flatten())
        np.testing.assert_array_equal(T_lims, T_lims_mesh.flatten())
        np.testing.assert_array_equal(t_convs, t_convs_mesh.flatten())
        np.testing.assert_array_equal(T_0s, np.full_like(T_peaks, 1.0))

    def test_random_uses_lhs_and_rounding(self, mc, monkeypatch):
        monkeypatch.setattr(mc, "lhs", lambda n, samples, seed=None: np.array([[0.25, 0.5, 0.75]]))
        T_0s, T_lims, T_peaks, t_convs = mc.prepare_overshoots(mc.OvershootConfig(overshoot_mode="random"))
        np.testing.assert_array_equal(T_peaks, [3.0])    # round(4*0.25 + 2, 2)
        np.testing.assert_array_equal(T_lims, [1.0])     # round(2*0.5, 0)
        np.testing.assert_array_equal(t_convs, [775.0])  # round(900*0.75 + 100, 0)
        np.testing.assert_array_equal(T_0s, [1.0])

    # invalid overshoot_mode is rejected by OvershootConfig.__post_init__ (see TestOvershootConfig)


# =========================================================================== #
# Characterization: projection inputs
# =========================================================================== #
class TestPrepareProjectionInputs:
    @pytest.fixture
    def projection_dir(self, tmp_path):
        (tmp_path / "temperature_HL.csv").write_text(
            "timebounds,temperature\n2020,0.0\n2021,1.0\n2022,2.0\n")
        return tmp_path

    def test_loads_single_projection(self, mc, projection_dir):
        cfg = mc.ForcingConfig(projection_path=projection_dir, time_column="timebounds",
                               temperature_column="*", time_zero=2020.0, extrapolation="edge")
        inputs = mc.prepare_projection_inputs(cfg)
        assert len(inputs) == 1
        inp = inputs[0]
        assert inp["T_peak"] == 2.0
        assert inp["T_lim"] == 2.0
        assert inp["t_conv"] == "HL"          # QUIRK: t_conv is the file-stem suffix
        assert callable(inp["forcing"])
        assert inp["forcing"](0.0) == 0.0
        assert inp["forcing"](1.0) == 1.0
        assert inp["forcing"](2.0) == 2.0

    def test_projection_paths_file(self, mc, tmp_path):
        f = tmp_path / "a.csv"
        f.write_text("x\n")
        assert mc.projection_paths(mc.ForcingConfig(projection_path=f)) == [f]

    def test_projection_paths_missing_raises(self, mc, tmp_path):
        with pytest.raises(FileNotFoundError, match="No forcing projection files"):
            mc.projection_paths(mc.ForcingConfig(projection_path=tmp_path / "nope"))


# =========================================================================== #
# Characterization: pure helpers
# =========================================================================== #
class TestPureHelpers:
    def test_temperature_case_index(self, mc):
        temperature_input = {"T_peak": 3.0, "T_lim": 1.0, "t_conv": 550.0, "forcing": lambda t: t}
        case = mc.SimulationCase(index_values=("GIS", 1, 1.0), intervention="GIS", intervention_state=1)
        assert mc.temperature_case_index(7, temperature_input, case) == (7, 3.0, 1.0, 550.0, "GIS", 1, 1.0)

    def test_earth_params_for_case_isolated(self, mc):
        base = {"pf_GIS_to_AMOC": 2.0, "pf_AMOC_to_GIS": 2.0}
        limits = {"pf_GIS_to_AMOC": [1.0, 10.0], "pf_AMOC_to_GIS": [0.1, 1.0]}
        case = mc.SimulationCase(index_values=("GIS", 1, 0.0), intervention="GIS",
                                 intervention_state=1, isolated_intervention=True)
        params = mc.earth_params_for_case(base, case, limits)
        assert params["pf_GIS_to_AMOC"] == 2.0   # outgoing links of the intervention are kept
        assert params["pf_AMOC_to_GIS"] == 1.0   # everything else is neutralised

    def test_earth_params_for_case_not_isolated(self, mc):
        base = {"pf_GIS_to_AMOC": 2.0, "pf_AMOC_to_GIS": 2.0}
        limits = {"pf_GIS_to_AMOC": [1.0, 10.0], "pf_AMOC_to_GIS": [0.1, 1.0]}
        case = mc.SimulationCase(index_values=("GIS", 1, 1.0), intervention="GIS", intervention_state=1)
        params = mc.earth_params_for_case(base, case, limits)
        assert params == base

    def test_state_results_to_df(self, mc):
        run = mc.RunSettings()
        state_output = {(0, 3.0, 1.0, 550.0, "GIS"): np.ones(run.n_steps + 1)}
        tipping_df, _ = mc.empty_result_frames(["lhc", "T_peak", "T_lim", "t_conv", "component"])
        result = mc.state_results_to_df(state_output, tipping_df, run, mc.SimulationConfig())
        assert list(result.columns) == [1000, run.duration]
        assert result.index.names == ["lhc", "T_peak", "T_lim", "t_conv", "component"]
        assert result.iloc[0, 0] == 1.0

    def test_timing_results_to_df_drops_nan(self, mc):
        timing_output = {(0, 3.0, 1.0, 550.0, "GIS"): 123.0,
                         (0, 3.0, 1.0, 550.0, "AMOC"): np.nan}
        _, timing_df = mc.empty_result_frames(["lhc", "T_peak", "T_lim", "t_conv", "component"])
        result = mc.timing_results_to_df(timing_output, timing_df)
        assert list(result.index) == [(0, 3.0, 1.0, 550.0, "GIS")]
        assert result["values"].iloc[0] == 123.0

    def test_prepare_folder_overshoot(self, mc, tmp_path):
        run = mc.RunSettings(long_save_name=tmp_path, startdate="2026-01-01",
                             temperature_trajectory_kind="overshoot")
        folder = Path(mc.prepare_folder("exp", run, mc.ForcingConfig()))
        assert folder == tmp_path / "exp" / "2026-01-01_1"
        os.makedirs(folder)
        assert Path(mc.prepare_folder("exp", run, mc.ForcingConfig())) == tmp_path / "exp" / "2026-01-01_2"

    def test_prepare_folder_forcing(self, mc, tmp_path):
        run = mc.RunSettings(long_save_name=tmp_path, startdate="2026-01-01",
                             temperature_trajectory_kind="forcing")
        forcing_cfg = mc.ForcingConfig(projection_path=tmp_path / "trajectories")
        assert Path(mc.prepare_folder("exp", run, forcing_cfg)) == tmp_path / "exp" / "2026-01-01_trajectories_1"

    def test_prepare_earth_params_time_scale_off(self, mc):
        run = mc.RunSettings(time_scale=False)
        sys_var = (0, pd.Series({f"{e}_time": 100.0 for e in
                                 ("GIS", "AMOC", "WAIS", "Amazonas", "NINO", "REEF", "WAM", "AWSI", "PERM")}))
        params = mc.prepare_earth_params(sys_var, run)
        for e in ("GIS", "Amazonas", "NINO", "AMOC", "WAIS"):
            assert params[f"{e}_time"] == 1.0
        for e in ("REEF", "WAM", "AWSI", "PERM"):
            assert params[f"{e}_time"] == 100.0

    def test_prepare_temperature_inputs_dispatch(self, mc, monkeypatch):
        run = mc.RunSettings(temperature_trajectory_kind="overshoot")
        monkeypatch.setattr(mc, "prepare_overshoot_inputs", lambda cfg: [{"mode": cfg.overshoot_mode}])
        assert mc.prepare_temperature_inputs(run, mc.OvershootConfig(overshoot_mode="flat")) == [{"mode": "flat"}]
        run = mc.RunSettings(temperature_trajectory_kind="forcing")
        monkeypatch.setattr(mc, "prepare_projection_inputs", lambda cfg: [{"kind": "forcing"}])
        assert mc.prepare_temperature_inputs(run, mc.OvershootConfig(), mc.ForcingConfig()) == [{"kind": "forcing"}]
        bogus = mc.RunSettings(temperature_trajectory_kind="forcing")
        object.__setattr__(bogus, "temperature_trajectory_kind", "bogus")  # bypass frozen validation
        with pytest.raises(ValueError, match="temperature_trajectory_kind"):
            mc.prepare_temperature_inputs(bogus, mc.OvershootConfig(), mc.ForcingConfig())

    def test_experiment_spec_index_names(self, mc):
        spec = mc.ExperimentSpec(name="x",
                                 case_index_names=("intervention", "state", "strength"), cases=())
        assert spec.index_names == ["lhc", "T_peak", "T_lim", "t_conv",
                                    "intervention", "state", "strength", "component"]

    def test_simulation_case_defaults(self, mc):
        case = mc.SimulationCase(index_values=("GIS", 1, 1.0))
        assert case.strength == 1.0
        assert case.intervention is None
        assert case.intervention_state is None
        assert case.isolated_intervention is False


# =========================================================================== #
# Characterization: simulate_network on a tiny hand-built network
# =========================================================================== #
class TestSimulateNetwork:
    def test_tiny_network(self, mc):
        from core.tipping_element import cusp
        from core.tipping_network import tipping_network

        net = tipping_network()
        net.add_element(cusp(a=-1.0, b=1.0, c=0.0))
        run = mc.RunSettings()
        state_results, tip_times = mc.simulate_network(net, np.array([-1.0]), run, mc.SimulationConfig())
        assert state_results.shape == (2, run.n_steps + 1)   # 1 node + "total" row
        assert len(tip_times) == 1
        assert np.isnan(tip_times[0])                        # never tips
        np.testing.assert_allclose(state_results[0], -1.0)   # stays at the stable state


# =========================================================================== #
# New config API (fails until the refactor lands)
# =========================================================================== #
class TestRunSettings:
    def test_defaults(self, mc):
        run = mc.RunSettings()
        assert run.temperature_trajectory_kind == "forcing"
        assert run.duration == 50_000
        assert run.n_steps == 1_000
        assert run.time_scale is True
        assert run.components == ("GIS", "AMOC", "WAIS", "Amazonas", "REEF", "AWSI", "PERM", "WAM", "NINO")
        assert run.n_workers is None
        assert run.chunksize == 4
        assert run.startdate is None
        assert run.debugging_mode is False
        assert run.profiler is False

    def test_components_match_build_earth(self, mc):
        from earth_sys.build_earth import COMPONENTS
        assert list(mc.RunSettings().components) == COMPONENTS

    def test_frozen(self, mc):
        with pytest.raises(dataclasses.FrozenInstanceError):
            mc.RunSettings().duration = 1

    def test_invalid_trajectory_kind_raises(self, mc):
        with pytest.raises(ValueError, match="temperature_trajectory_kind"):
            mc.RunSettings(temperature_trajectory_kind="bogus")

    def test_profiler_limits_input_to_one_line(self, mc, tmp_path, monkeypatch):
        """profiler=True runs only the first input-file line, forces one worker, saves nothing."""
        input_df = pd.DataFrame({"a": [1, 2, 3]})
        monkeypatch.setattr(mc, "load_input_file", lambda run: input_df)
        monkeypatch.setattr(mc, "load_limits", lambda run: {})
        monkeypatch.setattr(mc, "prepare_folder", lambda *a, **k: tmp_path)
        monkeypatch.setattr(mc, "prepare_temperature_inputs", lambda *a, **k: [])
        monkeypatch.setattr(mc, "save_progress", lambda *a, **k: None)

        def no_pool(*a, **k):
            raise AssertionError("profiler must force n_workers=1")

        monkeypatch.setattr(mc.mp, "Pool", no_pool)
        seen = {}

        def fake_iter_tasks(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg,
                            temperature_inputs, input_file, limits):
            seen["input_file"] = input_file
            return iter(())

        monkeypatch.setattr(mc, "_iter_tasks", fake_iter_tasks)
        run = mc.RunSettings(profiler=True, n_workers=4)
        spec = mc.ExperimentSpec(name="x", case_index_names=("intervention", "state", "strength"), cases=())
        mc.run_model_experiment(spec, run, mc.OvershootConfig(), mc.ForcingConfig(), mc.SimulationConfig())
        assert len(seen["input_file"]) == 1
        assert list(seen["input_file"]["a"]) == [1]
        assert list(tmp_path.iterdir()) == []   # no tipping_properties.csv either

    def test_save_progress_profiler_does_not_save(self, mc, tmp_path):
        run = mc.RunSettings(profiler=True)
        tipping_df, timing_df = mc.empty_result_frames(["lhc"])
        mc.save_progress(tmp_path, tipping_df, timing_df, run)
        assert not (tmp_path / "dataframe.csv").exists()
        assert not (tmp_path / "timing_dataframe.csv").exists()


class TestOvershootConfig:
    def test_defaults(self, mc):
        cfg = mc.OvershootConfig()
        assert cfg.overshoot_mode == "random"
        assert cfg.T_0 == 1.0
        assert cfg.T_lim == (0.0, 2.0)
        assert cfg.T_peak == (2.0, 6.0)
        assert cfg.t_conv == (100.0, 1000.0)
        assert cfg.n_overshoots == 450
        assert cfg.T_lim_step == 0.5
        assert cfg.T_peak_step == 0.5
        assert cfg.t_conv_step == 100.0
        assert cfg.T_lim_decimals == 0
        assert cfg.T_peak_decimals == 2
        assert cfg.t_conv_decimals == 0
        assert cfg.seed is None

    def test_invalid_mode_raises(self, mc):
        with pytest.raises(ValueError, match="overshoot_mode"):
            mc.OvershootConfig(overshoot_mode="bogus")


class TestForcingConfig:
    def test_defaults(self, mc):
        cfg = mc.ForcingConfig()
        assert cfg.projection_path == Path("temp_input/trajectories")
        assert cfg.time_column == "timebounds"
        assert cfg.temperature_column == "*"
        assert cfg.time_zero == 2020.0
        assert cfg.extrapolation == "edge"


class TestSimulationConfig:
    def test_defaults(self, mc):
        cfg = mc.SimulationConfig()
        assert cfg.solver_method == "LSODA"
        assert cfg.initial_state == -1.0
        assert cfg.saved_times is None
        assert cfg.strengths == (1.0,)
        assert cfg.interventions == ("GIS", "WAIS", "AMOC")
        assert cfg.intervention_states == (-1, 1)
        assert cfg.isolated_interventions is False


def test_temperature_mode_is_renamed(mc):
    assert "temperature_mode" not in mc.ExperimentSpec.__dataclass_fields__
    assert "overshoot_mode" in mc.OvershootConfig.__dataclass_fields__


# =========================================================================== #
# Structural: import must be free of side effects (fails until the refactor)
# =========================================================================== #
def test_import_has_no_side_effects(monkeypatch):
    """Importing must not read the script's data files or call update_limits()."""
    real_read_csv = pd.read_csv
    real_json_load = json.load

    def fake_read_csv(p, **kwargs):
        if str(p).replace("\\", "/").endswith("sobol_prob.txt"):
            raise AssertionError("import read start_ensemble/sobol_prob.txt")
        return real_read_csv(p, **kwargs)

    def fake_json_load(fp, *a, **k):
        if getattr(fp, "name", "").endswith("limits.json"):
            raise AssertionError("import read start_ensemble/limits.json")
        return real_json_load(fp, *a, **k)

    fake = types.ModuleType("start_ensemble.latin_probability_distribution")

    def boom_update():
        raise AssertionError("import called update_limits()")

    fake.update_limits = boom_update

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(json, "load", fake_json_load)
    monkeypatch.setitem(sys.modules, "start_ensemble.latin_probability_distribution", fake)

    spec = importlib.util.spec_from_file_location("main_cluster_fresh", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "main_cluster_fresh", module)
    spec.loader.exec_module(module)


# =========================================================================== #
# Equivalence: old vs new, and golden files
# =========================================================================== #
@pytest.mark.slow
def test_equivalence_old_vs_new(mc, orig, small_df, tmp_path, monkeypatch):
    if not hasattr(mc, "RunSettings"):
        pytest.skip("refactor not yet implemented")
    old_state, old_timing = run_tiny_old(orig, tmp_path / "old")
    new_state, new_timing = run_tiny_new(mc, tmp_path / "new", small_df, monkeypatch)
    _assert_same(old_state, new_state)
    _assert_same(old_timing, new_timing)


@pytest.mark.slow
def test_golden_outputs_unchanged(mc, small_df, tmp_path, monkeypatch):
    if not hasattr(mc, "RunSettings"):
        pytest.skip("refactor not yet implemented")
    if not (GOLDEN_DIR / "dataframe.csv").is_file():
        pytest.skip("golden files not generated yet (run generate_golden.py)")
    state, timing = run_tiny_new(mc, tmp_path / "new", small_df, monkeypatch)
    golden_state = pd.read_csv(GOLDEN_DIR / "dataframe.csv", index_col=list(range(N_INDEX_LEVELS)))
    golden_timing = pd.read_csv(GOLDEN_DIR / "timing_dataframe.csv", index_col=list(range(N_INDEX_LEVELS)))
    _assert_same(state, golden_state)
    _assert_same(timing, golden_timing)


@pytest.mark.slow
def test_equivalence_old_vs_new_forcing(mc, orig, small_df, tmp_path, monkeypatch):
    """Same equivalence check through the forcing (projection) temperature path."""
    if not hasattr(mc, "RunSettings"):
        pytest.skip("refactor not yet implemented")
    projection_dir = tmp_path / "projections"
    projection_dir.mkdir()
    (projection_dir / "temperature_HL.csv").write_text(
        "timebounds,temperature\n2020,0.0\n2021,1.0\n2022,2.0\n")
    old_state, old_timing = run_tiny_forcing_old(orig, tmp_path / "old", projection_dir)
    new_state, new_timing = run_tiny_forcing_new(mc, tmp_path / "new", projection_dir, small_df, monkeypatch)
    _assert_same(old_state, new_state)
    _assert_same(old_timing, new_timing)

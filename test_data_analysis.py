"""
Characterization tests for data_analysis.py (state_plot, intervention_matrix, network_effects).

Purpose: pin down the CURRENT behaviour so the refactor can be checked against it.
These tests deliberately assert what the code does today, including a few quirks
(marked "QUIRK") that you may or may not want to keep.

Run from the folder containing data_analysis.py:
    pip install pytest
    pytest test_data_analysis.py -v

How the import problem is handled
---------------------------------
The script has no import-time side effects, so `da` simply loads it by path. The paper
style (rcParams) is applied per test via `apply_paper_style(usetex=False)`, i.e. the real
style minus LaTeX, so no LaTeX install, data files, or Windows paths are needed. Nothing
is ever written outside pytest's tmp_path.
"""
from __future__ import annotations

import json
import dataclasses
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # must happen before pyplot is imported anywhere

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from plotly import graph_objects as go

SCRIPT = Path(__file__).with_name("data_analysis.py")
TIME = 50_000
PROPS = ["T_lim", "T_peak", "t_conv"]
SINGLE_POINT = (1.0, 3.0, 300.0)  # (T_lim, T_peak, t_conv)


# --------------------------------------------------------------------------- #
# Loading the script as a module
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def da():
    spec = importlib.util.spec_from_file_location("data_analysis", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["data_analysis"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _plot_env(da):
    da.apply_paper_style(usetex=False)  # real paper style, minus the LaTeX requirement
    yield
    plt.close("all")


def test_import_has_no_side_effects(monkeypatch):
    """Importing must not read files or touch matplotlib's global style."""
    def boom(*a, **k):
        raise AssertionError("import tried to read a file")

    monkeypatch.setattr(pd, "read_csv", boom)
    plt.rcdefaults()
    spec = importlib.util.spec_from_file_location("data_analysis_fresh", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "data_analysis_fresh", module)  # dataclasses needs this
    spec.loader.exec_module(module)
    assert plt.rcParams["text.usetex"] is False
    assert plt.rcParams["font.size"] == matplotlib.rcParamsDefault["font.size"]


def test_apply_paper_style_sets_paper_rcparams(da):
    plt.rcdefaults()
    da.apply_paper_style(usetex=False)
    assert plt.rcParams["font.size"] == 8
    assert plt.rcParams["figure.constrained_layout.use"] is True
    assert plt.rcParams["text.usetex"] is False
    da.apply_paper_style()
    assert plt.rcParams["text.usetex"] is True
    plt.rcParams["text.usetex"] = False  # don't leak into other tests


@pytest.fixture
def run(da, tmp_path):
    """Run settings that save into tmp_path and never open windows."""
    return da.RunSettings(folder=tmp_path, output_dir=tmp_path, plotname="HL", show=False)


@pytest.fixture
def no_show(monkeypatch):
    """Count plt.show() calls without opening anything."""
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    return calls


# --------------------------------------------------------------------------- #
# Synthetic data builders
# --------------------------------------------------------------------------- #
def _index_names(with_intervention: bool) -> list[str]:
    base = ["component", "strength", "lhc", *PROPS]
    return ["intervention", "state", *base] if with_intervention else base


def probabilistic_state_df(
    p_tip,                      # f(component, strength) -> probability of tipping
    comps=("AMOC", "Amazonas", "GIS", "WAIS"),
    tlims=(0.0, 1.0, 2.0),
    tpeaks=(2.0, 3.0, 4.0, 5.0),
    tconvs=(100.0, 200.0, 300.0, 400.0, 500.0),
    n_lhc=20,
    seed=0,
) -> pd.DataFrame:
    """Grid-aligned data WITHOUT intervention/state levels (what state_plot needs)."""
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [comps, (0.0, 1.0), range(n_lhc), tlims, tpeaks, tconvs],
        names=_index_names(False),
    )
    comp = idx.get_level_values("component")
    strength = idx.get_level_values("strength")
    p = np.array([p_tip(c, s) for c, s in zip(comp, strength)])
    tipped = rng.random(len(idx)) < p
    return pd.DataFrame({TIME: np.where(tipped, 1.0, -1.0)}, index=idx)


def random_overshoot_state_df(p_tip, n_points=3000, seed=0) -> pd.DataFrame:
    """Off-grid data (one random point per lhc) for random_overshoot=True."""
    rng = np.random.default_rng(seed)
    pts = pd.DataFrame({
        "lhc": range(n_points),
        "T_lim": rng.choice([0.0, 1.0, 2.0], n_points),
        "T_peak": rng.uniform(2, 6, n_points),
        "t_conv": rng.uniform(100, 1000, n_points),
    })
    comps = ("AMOC", "Amazonas", "GIS", "WAIS")
    frames = []
    for comp in comps:
        for strength in (0.0, 1.0):
            f = pts.copy()
            f["component"], f["strength"] = comp, strength
            f[TIME] = np.where(rng.random(n_points) < p_tip(comp, strength), 1.0, -1.0)
            frames.append(f)
    return pd.concat(frames).set_index(_index_names(False)).sort_index()


def deterministic_grid_df(counts: dict, n_lhc=10, comps=("AMOC", "Amazonas", "GIS", "WAIS")) -> pd.DataFrame:
    """Grid data without intervention/state: {(component, strength): n_tipped of n_lhc}, others never tip."""
    idx = pd.MultiIndex.from_product(
        [comps, (0.0, 1.0), range(n_lhc), (0.0, 1.0, 2.0), (2.0, 3.0, 4.0, 5.0), (100.0, 200.0, 300.0, 400.0, 500.0)],
        names=_index_names(False))
    comp, strength, lhc = (idx.get_level_values(n) for n in ("component", "strength", "lhc"))
    k = np.array([counts.get((c, s_), 0) for c, s_ in zip(comp, strength)])
    return pd.DataFrame({TIME: np.where(lhc < k, 1.0, -1.0)}, index=idx)


def counted_state_df(
    counts: dict,                 # {(intervention, state, component): n_tipped_of_n_lhc}
    comps=("AMOC", "GIS", "WAIS", "total"),
    n_lhc=10,
    point=SINGLE_POINT,
    strengths=(0.0, 1.0),
) -> pd.DataFrame:
    """
    Deterministic data with intervention/state levels on ONE grid point.
    Sample `lhc` is tipped iff lhc < count, so fractions are exact (count / n_lhc).
    Anything not listed in `counts` never tips. Same values for every strength.
    """
    rows = []
    interventions = [c for c in comps if c != "total"]
    for intervention in interventions:
        for state in (-1, 1):
            for comp in comps:
                n_tipped = counts.get((intervention, state, comp), 0)
                for strength in strengths:
                    for lhc in range(n_lhc):
                        tipped = (lhc < n_tipped) or comp == "total"
                        rows.append((intervention, state, comp, strength, lhc, *point,
                                     1.0 if tipped else -1.0))
    df = pd.DataFrame(rows, columns=[*_index_names(True), TIME])
    return df.set_index(_index_names(True))


def multi_point_state_df(tpeaks, n_lhc=8, seed=0) -> pd.DataFrame:
    """Random data with intervention/state levels on several grid points."""
    rng = np.random.default_rng(seed)
    comps = ("AMOC", "GIS", "WAIS", "total")
    idx = pd.MultiIndex.from_product(
        [comps[:-1], (-1, 1), comps, (0.0, 1.0), range(n_lhc), (1.0,), tpeaks, (300.0,)],
        names=_index_names(True),
    )
    return pd.DataFrame({TIME: rng.choice([-1.0, 1.0], len(idx))}, index=idx)


def tiny_sobol_state_df(y=None) -> pd.DataFrame:
    """Two-parameter Saltelli layout, with two temperatures per lhc."""
    if y is None:
        # A=f(p0), B=f(p0), AB_p0=f(B_p0), AB_p1=f(A_p0)
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1], dtype=float)
    rows = []
    for lhc, value in enumerate(y):
        for t_peak, tipped in ((2.0, value), (3.0, 0.0)):
            rows.append(("GIS", 1, "AMOC", 1.0, lhc, 1.0, t_peak, 300.0, 1.0 if tipped else -1.0))
    df = pd.DataFrame(rows, columns=[*_index_names(True), TIME])
    return df.set_index(_index_names(True))


def tiny_sobol_config(da, path: Path, bootstrap=0):
    info = {"mode": "sobol", "n_base": 4, "names": ["p0", "p1"], "block_order": ["A", "B", "AB_p0", "AB_p1"]}
    path.write_text(json.dumps(info))
    return da.SobolConfig(design_info_file=path, bootstrap=bootstrap)


# Used by most intervention_matrix tests (single grid point, exact fractions with n_lhc=10):
#   GIS  -> AMOC : 0.2 (no tip) -> 0.7 (tip)   ATE +0.5   PF 3.5
#   WAIS -> AMOC : 0.5          -> 0.5         ATE  0.0   PF 1.0
#   AMOC -> WAIS : 0.0          -> 1.0         ATE +1.0   PF nan (divide by zero)
#   everything else never tips                 ATE  0.0   PF 1.0 (0/0 is defined as 1)
COUNTS = {
    ("GIS", -1, "AMOC"): 2, ("GIS", 1, "AMOC"): 7,
    ("WAIS", -1, "AMOC"): 5, ("WAIS", 1, "AMOC"): 5,
    ("AMOC", -1, "WAIS"): 0, ("AMOC", 1, "WAIS"): 10,
}
INTERVENTIONS = ["AMOC", "GIS", "WAIS"]          # sorted by component order
COMPONENTS = ["AMOC", "GIS", "WAIS"]             # 'total' is now included in the grid

# Total is the last component in the grid
_N_COMPONENTS = len(COMPONENTS)  # 3 without total, 4 with total


def _comp_matrix(fig):
    """(interventions x components) heatmap of the first intervention_matrix figure."""
    return np.ma.filled(fig.axes[0].images[0].get_array().astype(float), np.nan)


def _total_matrix(fig):
    """Extract the total column from the merged grid (last column)."""
    full_matrix = _comp_matrix(fig)
    # Total is the last column in the merged grid
    return full_matrix[:, -1:]


def im(da, run, df, *, mode="PF", timing=None, **cfg_kwargs):
    """intervention_matrix with the config built from keyword arguments."""
    cfg = da.InfluenceMatrixConfig(mode=mode, amoc_timing=timing, **cfg_kwargs)
    return da.intervention_matrix(df, run, cfg)


# =========================================================================== #
# sobol_analysis
# =========================================================================== #
class TestSobolAnalysis:
    def test_temperature_is_averaged_before_sobol_blocks_are_estimated(self, da, run, tmp_path):
        cfg = tiny_sobol_config(da, tmp_path / "sobol_prob_info.json")
        response = da.sobol_response_table(tiny_sobol_state_df(), run, cfg)

        assert all(level not in response.index.names for level in ("T_lim", "T_peak", "t_conv"))
        assert response.loc[("GIS", 1, "AMOC", 1.0, 0)] == pytest.approx(0.0)
        assert response.loc[("GIS", 1, "AMOC", 1.0, 2)] == pytest.approx(0.5)

    def test_identifies_the_driving_parameter(self, da, run, tmp_path):
        cfg = tiny_sobol_config(da, tmp_path / "sobol_prob_info.json")
        result = da.sobol_analysis(tiny_sobol_state_df(), run, cfg)

        p0 = result.loc[("GIS", 1, "AMOC", 1.0, "p0")]
        p1 = result.loc[("GIS", 1, "AMOC", 1.0, "p1")]
        assert p0["S1"] == pytest.approx(1.0)
        assert p0["ST"] == pytest.approx(1.0)
        assert p1["S1"] == pytest.approx(0.0)
        assert p1["ST"] == pytest.approx(0.0)
        assert p0["response_mean"] == pytest.approx(0.25)

    def test_missing_lhc_rows_are_rejected(self, da, run, tmp_path):
        cfg = tiny_sobol_config(da, tmp_path / "sobol_prob_info.json")
        df = tiny_sobol_state_df().drop(15, level="lhc")

        with pytest.raises(ValueError, match="missing=\\[15\\]"):
            da.sobol_analysis(df, run, cfg)

    def test_constant_response_returns_nan_indices(self, da, run, tmp_path):
        cfg = tiny_sobol_config(da, tmp_path / "sobol_prob_info.json")
        result = da.sobol_analysis(tiny_sobol_state_df(np.zeros(16)), run, cfg)
        row = result.loc[("GIS", 1, "AMOC", 1.0, "p0")]

        assert np.isnan(row["S1"])
        assert np.isnan(row["ST"])
        assert row["response_variance"] == pytest.approx(0.0)


# =========================================================================== #
# state_plot
# =========================================================================== #
def _drive_amoc(component, strength):
    """AMOC tips much more often at strength 1; everything else is a coin flip."""
    if component == "AMOC":
        return 0.8 if strength == 1.0 else 0.2
    return 0.5


@pytest.fixture(scope="module")
def state_plot_result(da):
    df = probabilistic_state_df(_drive_amoc)
    return da.state_plot(df, da.RunSettings(folder=Path("."), show=False))


@pytest.fixture(scope="module")
def z_plot_result(da):
    df = probabilistic_state_df(_drive_amoc)
    cfg = da.StatePlotConfig(plot_value="z_score")
    return da.state_plot(df, da.RunSettings(folder=Path("."), show=False), cfg)


def _t_lim_dependent_df(tlims=(0.0, 1.0, 2.0)) -> pd.DataFrame:
    """AMOC impact is 0.5 everywhere except at T_lim == 0, where it is 0 (grid data, 10 samples)."""
    df = deterministic_grid_df({("AMOC", 1.0): 7, ("AMOC", 0.0): 2})
    if tuple(tlims) != (0.0, 1.0, 2.0):
        extra = [df.rename(index={2.0: t}, level="T_lim") for t in tlims if t not in (0.0, 1.0, 2.0)]
        df = pd.concat([df, *extra]).sort_index()
    idx = df.index.to_frame(index=False)
    flip = ((idx["component"] == "AMOC") & (idx["strength"] == 1.0) & (idx["T_lim"] == 0.0)).to_numpy()
    same_as_baseline = (idx["lhc"] < 2).to_numpy()
    df.loc[flip, TIME] = np.where(same_as_baseline[flip], 1.0, -1.0)
    return df


def _panel(axes, i):
    return np.ma.filled(axes[i].images[0].get_array().astype(float), np.nan)


class TestStatePlot:

    def test_returns_figure_and_six_axes(self, state_plot_result):
        fig, axes = state_plot_result
        assert isinstance(fig, matplotlib.figure.Figure)
        assert len(axes) == 6

    def test_panel_titles(self, state_plot_result):
        _, axes = state_plot_result
        top = [ax.get_title(loc="left") for ax in axes[:3]]
        assert [t[:3] for t in top] == ["a) ", "b) ", "c) "]
        for t, tlim in zip(top, (0, 1, 2)):
            assert fr"T_{{\mathrm{{lim}}}}={tlim}^\circ C" in t
        assert [ax.get_title(loc="left") for ax in axes[3:]] == ["d) AMOC", "e) Amazonas", "f) GIS"]

    def test_every_panel_is_tpeak_by_tconv_grid(self, state_plot_result):
        _, axes = state_plot_result
        for ax in axes:
            assert ax.images[0].get_array().shape == (4, 5)  # (T_peak, t_conv)

    def test_axis_labels(self, state_plot_result):
        fig, _ = state_plot_result
        assert fig._supxlabel.get_text() == "Convergence time / a"
        assert fig._supylabel.get_text() == r"Peak temperature / $^\circ C$"

    def test_x_ticks_are_rounded_not_truncated(self, state_plot_result):
        # Was a QUIRK: truncation gave positions 0,1,2,4. Rounding gives 0,1,3,4 (labels 100,200,400,500).
        _, axes = state_plot_result
        ax = axes[-1]
        assert list(ax.get_xticks()) == [0, 1, 3, 4]
        assert [t.get_text() for t in ax.get_xticklabels()] == ["100", "200", "400", "500"]

    def test_y_ticks_have_no_duplicates_on_small_grids(self, state_plot_result):
        # 4 T_peak values with 5 requested ticks used to give positions 0,0,1,2,3 (duplicate label)
        _, axes = state_plot_result
        assert list(axes[0].get_yticks()) == [0, 1, 2, 3]
        assert [t.get_text() for t in axes[0].get_yticklabels()] == ["2.0", "3.0", "4.0", "5.0"]

    def test_default_plots_the_impact_itself(self, state_plot_result):
        # AMOC tips with p=0.8 (strength 1) vs 0.2 (strength 0): impact ~ +0.6, never beyond +-1
        _, axes = state_plot_result
        amoc = _panel(axes, 3)
        assert 0.45 < np.nanmean(amoc) < 0.75
        assert np.nanmax(np.abs(amoc)) <= 1.0

    def test_undriven_components_have_impact_near_zero(self, state_plot_result):
        _, axes = state_plot_result
        for i in (4, 5):  # Amazonas, GIS
            assert abs(np.nanmean(_panel(axes, i))) < 0.15

    def test_total_panels_reflect_extra_tipped_component(self, state_plot_result):
        # total = number of tipped components, so AMOC being driven shows up as ~ +0.6
        _, axes = state_plot_result
        for i in range(3):
            assert 0.35 < np.nanmean(_panel(axes, i)) < 0.85

    def test_z_score_mode_driven_component_is_strongly_positive(self, z_plot_result):
        _, axes = z_plot_result
        assert np.nanmean(_panel(axes, 3)) > 3

    def test_z_score_mode_undriven_components_are_near_zero(self, z_plot_result):
        _, axes = z_plot_result
        for i in (4, 5):
            assert abs(np.nanmean(_panel(axes, i))) < 1

    def test_z_score_mode_total_panels_are_positive(self, z_plot_result):
        _, axes = z_plot_result
        for i in range(3):
            assert np.nanmean(_panel(axes, i)) > 0

    def test_two_colorbars(self, state_plot_result):
        fig, _ = state_plot_result
        # 6 image axes + 2 colorbars
        assert len(fig.axes) == 8

    def test_never_shows_or_saves_by_itself(self, da, run, no_show, tmp_path):
        df = probabilistic_state_df(_drive_amoc, n_lhc=5)
        da.state_plot(df, replace(run, show=True))
        assert no_show == [] and list(tmp_path.iterdir()) == []
    @pytest.fixture
    def tick_spy(self, da, monkeypatch):
        """
        Replace calculate_clean_ticks with a recorder. In random_overshoot mode the real one is
        fed absurd ranges (see the QUIRK test below) and can allocate tens of GB.
        """
        calls = []

        def spy(vmin, vmax, target_ticks=5):
            calls.append((vmin, vmax))
            return np.array([vmin, vmax])

        monkeypatch.setattr(da, "calculate_clean_ticks", spy)
        return calls

    def test_random_overshoot_resamples_onto_fixed_grid(self, da, run, tick_spy):
        df = random_overshoot_state_df(_drive_amoc)
        cfg = da.StatePlotConfig(resample=da.ResampleConfig(), plot_value="z_score")
        fig, axes = da.state_plot(df, run, cfg)
        # T_peak: arange(2, 6.1, 0.25) -> 17 rows; t_conv: arange(100, 1001, 37.5) -> 25 cols
        assert all(ax.images[0].get_array().shape == (17, 25) for ax in axes)
        amoc = np.ma.filled(axes[3].images[0].get_array().astype(float), np.nan)
        assert np.nanmean(amoc) > 1
        assert np.isfinite(amoc).mean() > 0.5   # cells outside the kernel support are NaN

    def test_sparse_edge_cells_are_masked_so_z_scores_stay_moderate(self, da, run, tick_spy):
        # Was a QUIRK: edge cells with a standard error ~ 0 gave z ~ 1e7 and an out-of-memory tick array.
        df = random_overshoot_state_df(_drive_amoc)
        cfg = da.StatePlotConfig(resample=da.ResampleConfig(), plot_value="z_score")
        da.state_plot(df, run, cfg)
        assert max(vmax - vmin for vmin, vmax in tick_spy) < 1e3

    def test_min_neff_zero_switches_the_mask_off(self, da, run, tick_spy):
        df = random_overshoot_state_df(_drive_amoc)
        cfg = da.StatePlotConfig(resample=da.ResampleConfig(), plot_value="z_score", min_neff=0.0)
        da.state_plot(df, run, cfg)
        assert max(vmax - vmin for vmin, vmax in tick_spy) > 1e4

    def test_min_neff_blanks_more_cells_on_sparse_data(self, da, run, tick_spy):
        df = random_overshoot_state_df(_drive_amoc, n_points=800)
        blank = lambda m: np.isnan(_panel(da.state_plot(df, run, da.StatePlotConfig(
            resample=da.ResampleConfig(), min_neff=m))[1], 3)).sum()
        assert blank(3.0) > blank(0.0)

    def test_min_neff_does_not_touch_well_sampled_grid_data(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=5)          # every cell has n_eff = 5
        _, default = da.state_plot(df, run)
        _, at_limit = da.state_plot(df, run, da.StatePlotConfig(min_neff=5.0))
        for i in range(6):
            np.testing.assert_array_equal(_panel(default, i), _panel(at_limit, i))

    def test_custom_time_column(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=8).rename(columns={TIME: 1234})
        fig, axes = da.state_plot(df, replace(run, time=1234))
        assert len(axes) == 6

    def test_missing_required_component_raises(self, da, run):
        df = probabilistic_state_df(_drive_amoc, comps=("AMOC", "GIS", "WAIS"), n_lhc=5)
        with pytest.raises(KeyError):
            da.state_plot(df, run)  # needs "Amazonas"

    def test_fewer_than_three_tlims_works_if_detail_t_lim_exists(self, da, run):
        # Was a QUIRK (IndexError from a hardcoded index 2): detail_t_lim is looked up by value now.
        df = probabilistic_state_df(_drive_amoc, tlims=(0.0, 1.0), n_lhc=5)
        with pytest.raises(ValueError, match="detail_t_lim=2.0"):
            da.state_plot(df, run)
        _, axes = da.state_plot(df, run, da.StatePlotConfig(detail_t_lim=1.0))
        assert [ax.get_visible() for ax in axes] == [True, True, False, True, True, True]


class TestStatePlotConfigOptions:
    def test_baseline_and_treated_strength_define_the_sign_of_the_impact(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=15)
        swapped = replace(run, interaction_strength=1.0, treated_strength=0.0)
        _, axes = da.state_plot(df, swapped, da.StatePlotConfig(plot_value="z_score"))
        assert np.nanmean(_panel(axes, 3)) < -3
        _, axes = da.state_plot(df, swapped)                      # impact mode: sign flips as well
        assert np.nanmean(_panel(axes, 3)) < -0.45

    def test_detail_components_choose_the_lower_row(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=5)
        cfg = da.StatePlotConfig(detail_components=("WAIS", "GIS", "AMOC"))
        _, axes = da.state_plot(df, run, cfg)
        assert [ax.get_title(loc="left") for ax in axes[3:]] == ["d) WAIS", "e) GIS", "f) AMOC"]

    def test_detail_t_lim_selects_the_lower_row_by_value(self, da, run):
        df = _t_lim_dependent_df()
        _, axes = da.state_plot(df, run, da.StatePlotConfig(detail_t_lim=2.0))
        np.testing.assert_allclose(_panel(axes, 3), 0.5)
        _, axes = da.state_plot(df, run, da.StatePlotConfig(detail_t_lim=0.0))
        np.testing.assert_allclose(_panel(axes, 3), 0.0)

    def test_detail_t_lim_must_exist_in_the_data(self, da, run):
        with pytest.raises(ValueError, match=r"detail_t_lim=2.5 is not one of the T_lim values"):
            da.state_plot(_t_lim_dependent_df(), run, da.StatePlotConfig(detail_t_lim=2.5))

    def test_t_lims_choose_the_top_row_panels(self, da, run):
        _, axes = da.state_plot(_t_lim_dependent_df(), run, da.StatePlotConfig(t_lims=(1.0, 2.0), detail_t_lim=0.0))
        titles = [ax.get_title(loc="left") for ax in axes[:3]]
        assert "T_{\\mathrm{lim}}=1^" in titles[0] and "T_{\\mathrm{lim}}=2^" in titles[1]
        assert titles[0].startswith("a) ") and titles[1].startswith("b) ")
        assert [ax.get_visible() for ax in axes[:3]] == [True, True, False]    # unused third panel is hidden
        assert all(ax.get_visible() for ax in axes[3:])

    def test_more_than_three_tlims_in_the_data_need_an_explicit_choice(self, da, run):
        # Was a QUIRK: the extra matrices spilled into the lower row and were drawn over.
        df = _t_lim_dependent_df(tlims=(0.0, 1.0, 2.0, 3.0))
        with pytest.raises(ValueError, match="at most three"):
            da.state_plot(df, run, da.StatePlotConfig(detail_t_lim=3.0))
        _, axes = da.state_plot(df, run, da.StatePlotConfig(t_lims=(0.0, 1.0, 3.0), detail_t_lim=3.0))
        assert len(axes) == 6 and all(ax.get_visible() for ax in axes)

    def test_unknown_t_lims_value_raises(self, da, run):
        with pytest.raises(ValueError, match="t_lims=7.0"):
            da.state_plot(_t_lim_dependent_df(), run, da.StatePlotConfig(t_lims=(0.0, 7.0)))

    def test_exclude_components_are_removed_before_the_total(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=20)
        _, with_all = da.state_plot(df, run)
        _, without = da.state_plot(df, run, da.StatePlotConfig(exclude_components=("WAIS",)))
        total = lambda axes: np.ma.filled(axes[0].images[0].get_array().astype(float), np.nan)
        assert not np.array_equal(total(with_all), total(without), equal_nan=True)

    def test_custom_resample_axes_define_the_output_grid(self, da, run, tick_spy):
        df = random_overshoot_state_df(_drive_amoc, n_points=1500)
        axes_cfg = {"T_lim": np.arange(0, 2.1, 1), "T_peak": np.arange(2, 6.1, 0.5),
                    "t_conv": np.arange(100, 1001, 100)}
        cfg = da.StatePlotConfig(resample=da.ResampleConfig(axes=axes_cfg))
        _, axes = da.state_plot(df, run, cfg)
        assert axes[0].images[0].get_array().shape == (9, 10)

    @pytest.fixture
    def tick_spy(self, da, monkeypatch):
        monkeypatch.setattr(da, "calculate_clean_ticks", lambda vmin, vmax, n=5: np.array([vmin, vmax]))

    def test_resample_kernel_bandwidth_and_grid_reach_the_smoother(self, da, run, monkeypatch):
        seen = {}

        def spy(df, axes, **kwargs):
            seen["axes"], seen["kwargs"] = axes, kwargs
            raise RuntimeError("stop after capturing the call")

        monkeypatch.setattr(da, "smooth_to_grid", spy)
        grid = {"T_lim": np.arange(0, 2.1, 1), "T_peak": np.arange(2, 6.1, 0.5), "t_conv": np.arange(100, 1001, 100)}
        bandwidth = {"T_lim": 1, "T_peak": 1.5, "t_conv": 2.0}
        cfg = da.StatePlotConfig(resample=da.ResampleConfig(axes=grid, kernel="gaussian", bandwidth=bandwidth))
        with pytest.raises(RuntimeError, match="stop after"):
            da.state_plot(random_overshoot_state_df(_drive_amoc, n_points=50), run, cfg)
        assert seen["kwargs"]["kernel"] == "gaussian"
        assert seen["kwargs"]["bandwidth"] == bandwidth
        assert list(seen["axes"]) == ["T_lim", "T_peak", "t_conv"]
        np.testing.assert_array_equal(seen["axes"]["T_peak"], grid["T_peak"])

    def test_exact_mode_uses_the_data_own_grid(self, da, run, monkeypatch):
        seen = {}

        def spy(df, axes, **kwargs):
            seen["axes"], seen["kwargs"] = axes, kwargs
            raise RuntimeError("stop")

        monkeypatch.setattr(da, "smooth_to_grid", spy)
        with pytest.raises(RuntimeError):
            da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=2), run)
        assert seen["kwargs"]["kernel"] == "exact" and seen["kwargs"]["bandwidth"] is None
        assert list(seen["axes"]["T_peak"]) == [2.0, 3.0, 4.0, 5.0]

    def test_detail_components_must_be_exactly_three(self, da):
        with pytest.raises(ValueError, match="exactly three"):
            da.StatePlotConfig(detail_components=("AMOC", "GIS"))


# =========================================================================== #
# intervention_matrix
# =========================================================================== #
class TestInterventionMatrixValues:
    @pytest.fixture
    def state_df(self):
        return counted_state_df(COUNTS)

    def test_returns_one_figure_with_two_axes_for_single_grid_point(self, da, state_df, run):
        figs = im(da, run, state_df, mode="ATE")
        assert isinstance(figs, list) and len(figs) == 1
        assert len(figs[0].axes) == 2  # components grid, its cbar

    def test_axis_labels_order_with_total_in_grid(self, da, state_df, run):
        fig = im(da, run, state_df, mode="ATE")[0]
        comp_ax, _ = fig.axes
        # Total is now included in the components grid
        all_labels = [t.get_text() for t in comp_ax.get_xticklabels()]
        assert "total" in all_labels
        assert [t.get_text() for t in comp_ax.get_yticklabels()] == INTERVENTIONS

    def test_ate_values(self, da, state_df, run):
        fig = im(da, run, state_df, mode="ATE")[0]
        m = _comp_matrix(fig)                       # rows: AMOC, GIS, WAIS  cols: AMOC, GIS, WAIS
        assert m[1, 0] == pytest.approx(0.5)        # GIS  -> AMOC
        assert m[2, 0] == pytest.approx(0.0)        # WAIS -> AMOC
        assert m[0, 2] == pytest.approx(1.0)        # AMOC -> WAIS
        assert m[0, 1] == pytest.approx(0.0)        # AMOC -> GIS
        assert m[2, 1] == pytest.approx(0.0)        # WAIS -> GIS

    def test_diagonal_is_nan(self, da, state_df, run):
        fig = im(da, run, state_df, mode="ATE")[0]
        assert np.isnan(np.diag(_comp_matrix(fig))).all()

    def test_total_effect_counts_other_components_excluding_intervention(self, da, state_df, run):
        fig = im(da, run, state_df, mode="ATE")[0]
        total = _total_matrix(fig)[:, 0]            # AMOC, GIS, WAIS
        # AMOC: GIS(0)+WAIS(0->1) = +1.0 ; GIS: AMOC 0.2->0.7 = +0.5 ; WAIS: AMOC 0.5->0.5 = 0
        assert total == pytest.approx([1.0, 0.5, 0.0])

    def test_pf_values_are_plotted_as_log2(self, da, state_df, run):
        fig = im(da, run, state_df, mode="PF")[0]
        m = _comp_matrix(fig)
        assert m[1, 0] == pytest.approx(np.log2(0.7 / 0.2))   # GIS -> AMOC, ratio 3.5
        assert m[2, 0] == pytest.approx(0.0)                  # ratio 1
        assert m[0, 1] == pytest.approx(0.0)                  # 0/0 is defined as ratio 1
        assert np.isnan(m[0, 2])                              # x/0 -> NaN

    def test_pf_is_the_default_mode(self, da, state_df, run):
        default = _comp_matrix(im(da, run, state_df)[0])
        pf = _comp_matrix(im(da, run, state_df, mode="PF")[0])
        np.testing.assert_array_equal(default, pf)

    def test_unknown_mode_raises(self, da, state_df, run):
        with pytest.raises(ValueError, match="Unknown mode"):
            im(da, run, state_df, mode="XYZ")

    def test_mode_is_case_insensitive(self, da, state_df, run):
        # extract_influences upper-cases the mode, plot_influence_matrix does too -> "ate" works
        fig = im(da, run, state_df, mode="ate")[0]
        assert _comp_matrix(fig)[1, 0] == pytest.approx(0.5)

    @pytest.fixture
    def two_strengths(self):
        # strength 0.0 rows say GIS->AMOC goes 0.2 -> 0.7, strength 1.0 rows say 0 -> 0
        s0 = counted_state_df(COUNTS, strengths=(0.0,))
        s1 = counted_state_df({}, strengths=(1.0,))
        return pd.concat([s0, s1])

    def test_uses_interaction_strength_only(self, da, run, two_strengths):
        fig = im(da, run, two_strengths, mode="ATE")[0]
        assert _comp_matrix(fig)[1, 0] == pytest.approx(0.5)

    def test_interaction_strength_is_configurable(self, da, run, two_strengths):
        fig = im(da, replace(run, interaction_strength=1.0), two_strengths, mode="ATE")[0]
        assert _comp_matrix(fig)[1, 0] == pytest.approx(0.0)

    def test_exclude_components_can_be_changed(self, da, run):
        base = counted_state_df(COUNTS, comps=("AMOC", "GIS", "WAIS", "REEF", "total"))
        fig = im(da, run, base, mode="ATE", exclude_components=())[0]
        assert "REEF" in [t.get_text() for t in fig.axes[0].get_xticklabels()]
        fig = im(da, run, base, mode="ATE", exclude_components=("REEF", "GIS"))[0]
        labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
        assert "GIS" not in labels and "REEF" not in labels

    def test_reef_is_dropped_as_component_and_intervention(self, da, run):
        base = counted_state_df(COUNTS, comps=("AMOC", "GIS", "WAIS", "REEF", "total"))
        fig = im(da, run, base, mode="ATE")[0]
        comp_ax = fig.axes[0]
        assert "REEF" not in [t.get_text() for t in comp_ax.get_xticklabels()]
        assert "REEF" not in [t.get_text() for t in comp_ax.get_yticklabels()]

    def test_never_shows_or_saves_by_itself(self, da, run, state_df, no_show, tmp_path):
        im(da, replace(run, show=True), state_df, mode="ATE")
        assert no_show == [] and list(tmp_path.iterdir()) == []
    def test_missing_time_column_raises(self, da, state_df, run):
        with pytest.raises(KeyError):
            im(da, replace(run, time=999), state_df)


class TestInterventionMatrixOutputs:
    def test_returns_figures_without_writing_files(self, da, run, tmp_path):
        im(da, run, counted_state_df(COUNTS), mode="ATE")
        assert list(tmp_path.iterdir()) == []
    def test_few_grid_points_give_one_figure_per_point_again(self, da, run):
        assert len(im(da, run, multi_point_state_df(tpeaks=(2.0, 3.0)), mode="ATE")) == 2
    def test_few_grid_points_give_one_figure_per_point(self, da, run):
        df = multi_point_state_df(tpeaks=(2.0, 3.0, 4.0))
        figs = im(da, run, df, mode="ATE")
        assert len(figs) == 3

    def test_multiple_figures_get_numbered_files(self, da, run, tmp_path):
        # Was a QUIRK (all figures overwrote one file). save_results numbers them now.
        df = multi_point_state_df(tpeaks=(2.0, 3.0, 4.0))
        figs = im(da, run, df, mode="ATE")
        paths = da.save_results({"intervention_matrix": figs}, run, da.InfluenceMatrixConfig(mode="ATE"))
        assert sorted(p.name for p in paths) == sorted(
            f"ATE,HL,{run.time},{i}.{ext}" for i in range(3) for ext in ("pdf", "png"))
        assert len(list(tmp_path.glob("*.png"))) == 3
    def test_five_or_more_grid_points_collapse_to_one_averaged_figure(self, da, run):
        df = multi_point_state_df(tpeaks=(2.0, 3.0, 4.0, 5.0, 6.0, 7.0))
        figs = im(da, run, df, mode="ATE")
        assert len(figs) == 1

    def test_properties_without_t_conv_use_the_remaining_levels(self, da, run):
        # external-forcing use case: t_conv is dropped from the grid definition and from the data
        df = counted_state_df(COUNTS).droplevel("t_conv")
        fig = im(da, replace(run, properties=("T_lim", "T_peak")), df, mode="ATE")[0]
        assert _comp_matrix(fig)[1, 0] == pytest.approx(0.5)

    def test_max_panels_sets_the_collapse_threshold(self, da, run):
        df = multi_point_state_df(tpeaks=(2.0, 3.0, 4.0))
        assert len(im(da, run, df, mode="ATE", max_panels=4)) == 3   # 3 points < 4 -> one each
        assert len(im(da, run, df, mode="ATE", max_panels=3)) == 1   # 3 points >= 3 -> averaged



class TestAmocTimingConfig:
    """Validation now happens when the AmocTiming object is built."""

    def test_requires_timing_dataframe(self, da):
        with pytest.raises(ValueError, match="timing_dataframe is required"):
            da.AmocTiming(None, "fixed_cutoff", 10)

    def test_unknown_mode_raises(self, da):
        with pytest.raises(ValueError, match="fixed_cutoff"):
            da.AmocTiming(pd.Series([1.0]), "nonsense")

    def test_fixed_cutoff_requires_cutoff(self, da):
        with pytest.raises(ValueError, match="cutoff is required"):
            da.AmocTiming(pd.Series([1.0]), "fixed_cutoff")

    def test_causal_completion_needs_no_cutoff(self, da):
        assert da.AmocTiming(pd.Series([1.0]), "causal_completion").cutoff is None

    def test_mode_is_lower_cased_and_interventions_become_a_tuple(self, da):
        timing = da.AmocTiming(pd.Series([1.0]), "FIXED_Cutoff", 5, causal_interventions=["GIS"])
        assert timing.mode == "fixed_cutoff"
        assert timing.causal_interventions == ("GIS",)


class TestInterventionMatrixTiming:
    """AMOC's tipped/stable signal replaced by tipping times."""

    @pytest.fixture
    def state_df(self):
        return counted_state_df(COUNTS)

    @staticmethod
    def timing_for(state_df, default=1000.0) -> pd.Series:
        return pd.Series(default, index=state_df[TIME].index, name="values")

    def test_fixed_cutoff_before_tipping_time_marks_amoc_stable(self, da, run, state_df):
        # AMOC tips at t=100 but cutoff is 50 -> all treated AMOC rows count as NOT tipped.
        timing = da.AmocTiming(self.timing_for(state_df, default=100.0), "fixed_cutoff", 50)
        m = _comp_matrix(im(da, run, state_df, mode="ATE", timing=timing)[0])
        assert m[1, 0] == pytest.approx(0.0 - 0.2)   # GIS  -> AMOC: tip 0, no-tip stays 0.2
        assert m[2, 0] == pytest.approx(0.0 - 0.5)   # WAIS -> AMOC

    def test_fixed_cutoff_after_tipping_time_marks_amoc_tipped(self, da, run, state_df):
        timing = da.AmocTiming(self.timing_for(state_df, default=100.0), "fixed_cutoff", 200)
        m = _comp_matrix(im(da, run, state_df, mode="ATE", timing=timing)[0])
        assert m[1, 0] == pytest.approx(1.0 - 0.2)
        assert m[2, 0] == pytest.approx(1.0 - 0.5)

    def test_fixed_cutoff_leaves_other_components_untouched(self, da, run, state_df):
        timing = da.AmocTiming(self.timing_for(state_df, default=100.0), "fixed_cutoff", 50)
        m = _comp_matrix(im(da, run, state_df, mode="ATE", timing=timing)[0])
        assert m[0, 2] == pytest.approx(1.0)         # AMOC -> WAIS unchanged

    def test_causal_completion_compares_against_intervention_tipping_time(self, da, run, state_df):
        times = self.timing_for(state_df)
        idx = times.index.to_frame(index=False)
        times[((idx["component"] == "AMOC") & (idx["state"] == 1)).to_numpy()] = 100.0
        times[(idx["component"] == "GIS").to_numpy()] = 200.0    # GIS tips AFTER AMOC
        times[(idx["component"] == "WAIS").to_numpy()] = 50.0    # WAIS tips BEFORE AMOC
        timing = da.AmocTiming(times, "causal_completion")
        m = _comp_matrix(im(da, run, state_df, mode="ATE", timing=timing)[0])
        assert m[1, 0] == pytest.approx(1.0 - 0.2)   # GIS:  AMOC (100) <= GIS (200) -> tipped
        assert m[2, 0] == pytest.approx(0.0 - 0.5)   # WAIS: AMOC (100) >  WAIS (50) -> stable
        assert m[0, 2] == pytest.approx(1.0)         # AMOC as intervention: unchanged

    def test_causal_completion_ignores_interventions_not_in_list(self, da, run, state_df):
        timing = da.AmocTiming(self.timing_for(state_df, default=1000.0), "causal_completion",
                               causal_interventions=("GIS",))
        m = _comp_matrix(im(da, run, state_df, mode="ATE", timing=timing)[0])
        assert m[1, 0] == pytest.approx(1.0 - 0.2)   # GIS: equal times count as tipped (<=)
        assert m[2, 0] == pytest.approx(0.0)         # WAIS not in list -> original 0.5 -> 0.5

    def test_timing_accepts_dataframe_with_values_column(self, da, run, state_df):
        frame = self.timing_for(state_df, default=100.0).to_frame("values")
        timing = da.AmocTiming(frame, "fixed_cutoff", 200)
        m = _comp_matrix(im(da, run, state_df, mode="ATE", timing=timing)[0])
        assert m[1, 0] == pytest.approx(1.0 - 0.2)

    def test_timing_dataframe_with_strength_level_is_sliced_to_interaction_strength(self, da, run, state_df):
        # state_df[TIME] still carries `strength`; the timing series is xs'd to the baseline strength
        series = self.timing_for(state_df, default=100.0)
        assert "strength" in series.index.names
        timing = da.AmocTiming(series, "fixed_cutoff", 200)
        im(da, run, state_df, timing=timing)

    def test_timing_missing_index_levels_raises(self, da, run, state_df):
        series = self.timing_for(state_df).droplevel("lhc")
        series = series[~series.index.duplicated()]
        timing = da.AmocTiming(series, "fixed_cutoff", 200)
        with pytest.raises(ValueError, match="missing index levels"):
            im(da, run, state_df, timing=timing)

    def test_input_dataframe_is_not_mutated(self, da, run, state_df):
        before = state_df.copy()
        timing = da.AmocTiming(self.timing_for(state_df, default=100.0), "fixed_cutoff", 50)
        im(da, run, state_df, timing=timing)
        pd.testing.assert_frame_equal(state_df, before)


# =========================================================================== #
# network_effects
# =========================================================================== #
N_LHC = 10
# Per (intervention, component): how many of N_LHC samples fall in each (Y0, Y1) cell.
# Keys: n00 (never), n01 (destabilised by tipping the cause), n10 (protected), n11 (always tips)
CELLS = {
    ("GIS", "AMOC"):  dict(n00=5, n01=2, n10=1, n11=2),
    ("WAIS", "AMOC"): dict(n00=4, n01=3, n10=0, n11=3),
    ("AMOC", "WAIS"): dict(n00=6, n01=0, n10=2, n11=2),
}
EXPECTED = {   # transition matrix [[P00, P01], [P10, P11]]
    key: np.array([[c["n00"], c["n01"]], [c["n10"], c["n11"]]]) / N_LHC for key, c in CELLS.items()
}
# strength 1.0 is "network effect": use different cells so the two columns are distinguishable
CELLS_NETWORK = {
    ("GIS", "AMOC"):  dict(n00=2, n01=5, n10=0, n11=3),
    ("WAIS", "AMOC"): dict(n00=3, n01=4, n10=1, n11=2),
    ("AMOC", "WAIS"): dict(n00=5, n01=1, n10=1, n11=3),
}
EXPECTED_NETWORK = {
    key: np.array([[c["n00"], c["n01"]], [c["n10"], c["n11"]]]) / N_LHC
    for key, c in CELLS_NETWORK.items()
}


def network_state_df(cells_pairwise=CELLS, cells_network=CELLS_NETWORK) -> pd.DataFrame:
    rows = []
    comps = ("AMOC", "GIS", "WAIS", "NINO")
    for intervention in comps:
        for component in comps:
            for strength, cells in ((0.0, cells_pairwise), (1.0, cells_network)):
                c = cells.get((intervention, component), dict(n00=N_LHC, n01=0, n10=0, n11=0))
                # build (Y0, Y1) per lhc sample
                pairs = ([(0, 0)] * c["n00"] + [(0, 1)] * c["n01"]
                         + [(1, 0)] * c["n10"] + [(1, 1)] * c["n11"])
                for lhc, (y0, y1) in enumerate(pairs):
                    for state, y in ((-1, y0), (1, y1)):
                        rows.append((intervention, state, component, strength, lhc,
                                     *SINGLE_POINT, 1.0 if y else -1.0))
    df = pd.DataFrame(rows, columns=[*_index_names(True), TIME])
    return df.set_index(_index_names(True))


@pytest.fixture(scope="module")
def net_df():
    return network_state_df()


class TestTransitionMatrix:
    def test_matches_hand_built_cells(self, da, net_df):
        tip = net_df[TIME] > 0
        for (intervention, component), expected in EXPECTED.items():
            got = da.transition_matrix(tip, da.NetworkTransition(intervention, component), 0.0)
            np.testing.assert_allclose(got, expected)
        got = da.transition_matrix(tip, da.NetworkTransition("GIS", "AMOC"), 1.0)
        np.testing.assert_allclose(got, EXPECTED_NETWORK[("GIS", "AMOC")])

    def test_matrix_sums_to_one(self, da, net_df):
        tip = net_df[TIME] > 0
        m = da.transition_matrix(tip, da.NetworkTransition("WAIS", "AMOC"), 1.0)
        assert m.sum() == pytest.approx(1.0)


@pytest.fixture(scope="module")
def network_result(da, tmp_path_factory):
    out = tmp_path_factory.mktemp("net")
    run = da.RunSettings(folder=out, output_dir=out, plotname="test", show=False)
    fig, sankey = da.network_effects(network_state_df(), run)
    return fig, sankey, out


class TestNetworkEffects:
    def test_returns_matplotlib_and_plotly_figures(self, network_result):
        fig, sankey, _ = network_result
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(sankey, go.Figure)

    def test_grid_is_one_row_per_combination_and_two_columns(self, network_result):
        fig, _, _ = network_result
        assert len(fig.axes) == 6

    def test_column_headers(self, network_result):
        fig, _, _ = network_result
        assert [t.get_text() for t in fig.axes[0].texts] == ["Pairwise effect"]
        assert [t.get_text() for t in fig.axes[1].texts] == ["Network effect"]

    def test_axis_labels_and_ticks(self, network_result):
        fig, _, _ = network_result
        ax = fig.axes[0]
        assert ax.get_ylabel() == r"$P(\mathrm{AMOC}\ \mathrm{tips})$"
        assert fig.axes[2].get_ylabel() == r"$P(\mathrm{AMOC}\ \mathrm{tips})$"
        assert fig.axes[4].get_ylabel() == r"$P(\mathrm{WAIS}\ \mathrm{tips})$"
        assert fig.axes[1].get_ylabel() == ""            # y label only in left column
        assert [t.get_text() for t in ax.get_xticklabels()] == ["stable", "tipped"]
        assert [a.get_xlabel() for a in fig.axes[::2]] == ["GIS", "WAIS", "AMOC"]

    @pytest.mark.parametrize("axis_index, key, expected_dict", [
        (0, ("GIS", "AMOC"), EXPECTED),
        (1, ("GIS", "AMOC"), EXPECTED_NETWORK),
        (2, ("WAIS", "AMOC"), EXPECTED),
        (5, ("AMOC", "WAIS"), EXPECTED_NETWORK),
    ])
    def test_bars_encode_transition_matrix(self, network_result, axis_index, key, expected_dict):
        # axes are ordered row-major: (row0,col0), (row0,col1), (row1,col0), ...
        fig, _, _ = network_result
        ax = fig.axes[axis_index]
        M = expected_dict[key]
        independent, protective, destabilizing = ax.containers
        assert [b.get_height() for b in independent] == pytest.approx([M[1, 1], M[1, 1]])
        assert protective[0].get_height() == pytest.approx(M[1, 0])
        assert protective[0].get_y() == pytest.approx(M[1, 1])
        assert destabilizing[0].get_height() == pytest.approx(M[0, 1])
        assert destabilizing[0].get_y() == pytest.approx(M[1, 1])
        # protective bar sits over "stable" (x=0), destabilizing over "tipped" (x=1)
        assert protective[0].get_x() + protective[0].get_width() / 2 == pytest.approx(0)
        assert destabilizing[0].get_x() + destabilizing[0].get_width() / 2 == pytest.approx(1)

    def test_y_axis_is_shared_and_sized_to_tallest_stack(self, network_result):
        fig, _, _ = network_result
        tallest = max(
            M[1, 1] + max(M[0, 1], M[1, 0])
            for M in [*EXPECTED.values(), *EXPECTED_NETWORK.values()]
        )
        for ax in fig.axes:
            assert ax.get_ylim()[1] == pytest.approx(1.05 * tallest)
            assert ax.get_ylim()[0] == 0

    def test_legend_lists_three_categories(self, network_result):
        fig, _, _ = network_result
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [
            "Independent", "Protective", "Destabilizing"]

    def test_sankey_uses_default_transition_and_strength(self, network_result):
        _, sankey, _ = network_result
        M = EXPECTED_NETWORK[("WAIS", "AMOC")]    # default sankey: WAIS -> AMOC at strength 1.0
        link = sankey.data[0].link
        assert list(link.source) == [0, 0, 1, 1]
        assert list(link.target) == [2, 3, 2, 3]
        assert list(link.value) == pytest.approx([M[0, 0], M[0, 1], M[1, 0], M[1, 1]])
        assert sankey.data[0].node.label[0] == "AMOC stable when WAIS stable (Y_0=0)"
        assert sankey.layout.title.text == "Intervention transition structure"

    def test_does_not_write_files_by_itself(self, network_result):
        _, _, out = network_result
        assert list(out.iterdir()) == []
    def test_custom_sankey_transition_and_strength(self, da, net_df, run):
        cfg = da.NetworkEffectsConfig(
            sankey_transition=da.NetworkTransition("GIS", "AMOC"), sankey_strength=0.0)
        _, sankey = da.network_effects(net_df, run, cfg)
        M = EXPECTED[("GIS", "AMOC")]
        assert list(sankey.data[0].link.value) == pytest.approx([M[0, 0], M[0, 1], M[1, 0], M[1, 1]])

    def test_single_combination_gives_single_row(self, da, net_df, run):
        cfg = da.NetworkEffectsConfig(combinations=(da.NetworkTransition("GIS", "AMOC"),))
        fig, _ = da.network_effects(net_df, run, cfg)
        assert len(fig.axes) == 2

    def test_never_writes_files(self, da, net_df, run, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        da.network_effects(net_df, run)
        assert list(tmp_path.iterdir()) == []
    def test_plotname_none_is_omitted_from_the_filename(self, da, net_df, run, tmp_path):
        # Was a QUIRK ("transfer_matrix,None.pdf"); fixed by save_figure.
        fig, _ = da.network_effects(net_df, replace(run, plotname=None))
        da.save_figure(fig, replace(run, plotname=None), "transfer_matrix")
        assert (tmp_path / f"transfer_matrix,{run.time}.pdf").is_file()
        assert not list(tmp_path.glob("*None*"))
    def test_never_shows_by_itself(self, da, net_df, run, monkeypatch, no_show):
        sankey_calls = []
        monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: sankey_calls.append(1))
        da.network_effects(net_df, replace(run, show=True))
        assert no_show == [] and sankey_calls == []
    def test_missing_combination_raises_keyerror(self, da, net_df, run):
        cfg = da.NetworkEffectsConfig(combinations=(da.NetworkTransition("GIS", "Amazonas"),))
        with pytest.raises(KeyError):
            da.network_effects(net_df, run, cfg)

    def test_input_dataframe_is_not_mutated(self, da, net_df, run):
        before = net_df.copy()
        da.network_effects(net_df, run)
        pd.testing.assert_frame_equal(net_df, before)

    def test_analysis_plotter_class_is_gone(self, da):
        assert not hasattr(da, "AnalysisPlotter")
        for name in ("imshow_grid", "state_plot", "plot_influence_matrix", "network_effects", "sankey"):
            assert callable(getattr(da, name))

    def test_baseline_and_treated_strength_choose_the_columns(self, da, net_df, run):
        swapped = replace(run, interaction_strength=1.0, treated_strength=0.0)
        fig, sankey = da.network_effects(net_df, swapped)
        M = EXPECTED_NETWORK[("GIS", "AMOC")]          # left column now shows strength 1.0
        protective = fig.axes[0].containers[1][0]
        assert protective.get_height() == pytest.approx(M[1, 0])
        destabilizing = fig.axes[0].containers[2][0]
        assert destabilizing.get_height() == pytest.approx(M[0, 1])
        # sankey follows treated_strength (0.0) when sankey_strength is not set
        Ms = EXPECTED[("WAIS", "AMOC")]
        assert list(sankey.data[0].link.value) == pytest.approx([Ms[0, 0], Ms[0, 1], Ms[1, 0], Ms[1, 1]])

    def test_exclude_components_can_be_changed(self, da, net_df, run):
        cfg = da.NetworkEffectsConfig(exclude_components=("AMOC",))
        with pytest.raises(KeyError):                  # GIS -> AMOC is no longer available
            da.network_effects(net_df, run, cfg)

    def test_custom_time_column(self, da, net_df, run):
        renamed = net_df.rename(columns={TIME: 1234})
        fig, _ = da.network_effects(renamed, replace(run, time=1234))
        assert len(fig.axes) == 6
        with pytest.raises(KeyError):
            da.network_effects(renamed, run)               # default time 50000 is not a column

    def test_default_config_carries_no_paths(self, da):
        # Previously the default config froze the hardcoded output folder at import time.
        cfg = da.NetworkEffectsConfig()
        assert not hasattr(cfg, "output_dir") and not hasattr(cfg, "plotname")
        assert cfg.exclude_components == ("NINO",)
        assert cfg.sankey_strength is None


class TestCleanTicks:
    @pytest.mark.parametrize("vmin, vmax, target, expected", [
        (-0.4, 1.4, 3, [-0.4, -0.0, 0.5, 1.0, 1.4]),
        (0, 1, 3, [0.0, 0.25, 0.5, 0.75, 1.0]),
        (-0.03, 0.9, 3, [-0.03, 0.25, 0.5, 0.75, 0.9]),
        (-100, 250, 3, [-100.0, 0.0, 100.0, 200.0, 250.0]),
        (-0.2, 0.2, 3, [-0.2, -0.1, 0.0, 0.1, 0.2]),
        (3, 3.0000001, 3, [3.0]),
    ])
    def test_typical_ranges_are_unchanged(self, da, vmin, vmax, target, expected):
        assert da.calculate_clean_ticks(vmin, vmax, target).tolist() == expected

    def test_non_finite_bounds_give_no_ticks(self, da):
        assert da.calculate_clean_ticks(np.nan, 1.0).size == 0

    @pytest.mark.parametrize("vmin, vmax", [(-29824266.9, 22781337.0), (0, 1e12), (-5e4, 5e4)])
    def test_huge_ranges_are_capped(self, da, vmin, vmax):
        # Was a QUIRK: -3e7..2e7 produced 526,058 ticks.
        ticks = da.calculate_clean_ticks(vmin, vmax, 3)
        assert len(ticks) <= 24
        assert ticks[0] == vmin and ticks[-1] == vmax and (np.diff(ticks) > 0).all()

    def test_max_ticks_is_adjustable(self, da):
        assert len(da.calculate_clean_ticks(0, 1000, 3, max_ticks=5)) <= 8


@pytest.mark.parametrize("n_cells, n_ticks, expected", [
    (5, 4, [0, 1, 3, 4]), (4, 5, [0, 1, 2, 3]), (2, 4, [0, 1]), (1, 4, [0]), (25, 4, [0, 8, 16, 24]),
])
def test_spread_ticks(da, n_cells, n_ticks, expected):
    assert list(da._spread_ticks(n_cells, n_ticks)) == expected


class TestStatePlotTimeColumn:
    def test_value_and_standard_error_come_from_the_same_named_column(self, da, run):
        # Was a QUIRK: the value was read from the FIRST column but the standard error from f"{time}_se".
        noise = probabilistic_state_df(lambda c, s: 0.5, seed=5)
        driven = probabilistic_state_df(_drive_amoc, seed=0)
        frame = pd.DataFrame({TIME: noise[TIME], 1234: driven[TIME]})     # driven column is NOT first
        _, axes = da.state_plot(frame, replace(run, time=1234))
        assert 0.45 < np.nanmean(_panel(axes, 3)) < 0.75
        _, axes = da.state_plot(frame, run)                                  # default time 50000: noise
        assert abs(np.nanmean(_panel(axes, 3))) < 0.15


class TestStatePlotValue:
    def test_default_is_impact_and_unknown_values_are_rejected(self, da):
        assert da.StatePlotConfig().plot_value == "impact"
        with pytest.raises(ValueError, match="plot_value"):
            da.StatePlotConfig(plot_value="zscore")

    def test_impact_equals_the_treated_minus_baseline_probability(self, da, run):
        # exact grid, 10 samples: AMOC tips in 7 (strength 1) vs 2 (strength 0) -> impact exactly 0.5
        df = deterministic_grid_df({("AMOC", 1.0): 7, ("AMOC", 0.0): 2})
        _, axes = da.state_plot(df, run)
        np.testing.assert_allclose(_panel(axes, 3), 0.5)       # AMOC
        np.testing.assert_allclose(_panel(axes, 4), 0.0)       # Amazonas never tips
        np.testing.assert_allclose(_panel(axes, 0), 0.5)       # total: only AMOC contributes

    def test_impact_sums_over_components_in_the_total(self, da, run):
        df = deterministic_grid_df({("AMOC", 1.0): 7, ("AMOC", 0.0): 2, ("WAIS", 1.0): 10, ("WAIS", 0.0): 6})
        _, axes = da.state_plot(df, run)
        np.testing.assert_allclose(_panel(axes, 0), 0.5 + 0.4)

    def test_z_score_and_impact_have_the_same_sign(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=20)
        _, imp = da.state_plot(df, run)
        _, z = da.state_plot(df, run, da.StatePlotConfig(plot_value="z_score"))
        a, b = _panel(imp, 3), _panel(z, 3)
        both = np.isfinite(a) & np.isfinite(b) & (a != 0)
        assert (np.sign(a[both]) == np.sign(b[both])).all()
        assert np.nanmax(np.abs(b)) > 1 >= np.nanmax(np.abs(a))

    @pytest.mark.parametrize("plot_value, prefix", [("impact", "Impact on"), ("z_score", "z-score of impact on")])
    def test_colorbar_labels_follow_the_plotted_value(self, da, run, plot_value, prefix):
        df = probabilistic_state_df(_drive_amoc, n_lhc=5)
        fig, _ = da.state_plot(df, run, da.StatePlotConfig(plot_value=plot_value))
        labels = [ax.get_ylabel() for ax in fig.axes[6:]]
        assert labels == [f"{prefix} total", f"{prefix} element"]

    def test_random_overshoot_default_plots_impact(self, da, run, monkeypatch):
        monkeypatch.setattr(da, "calculate_clean_ticks", lambda a, b, n=5: np.array([a, b]))
        df = random_overshoot_state_df(_drive_amoc, n_points=2000)
        _, axes = da.state_plot(df, run, da.StatePlotConfig(resample=da.ResampleConfig()))
        amoc = _panel(axes, 3)
        assert 0.3 < np.nanmean(amoc) < 0.9 and np.nanmax(np.abs(amoc)) <= 1.0 + 1e-9


@pytest.fixture
def fake_overshoot_module(monkeypatch):
    """Stand-in for the sibling overshoot_characterisation.py (records how it is called)."""
    import types
    calls = {}
    module = types.ModuleType("overshoot_characterisation")

    def fit_parameters(n, **kwargs):
        calls["fit"] = (n, kwargs)
        return {"scale": 1.0}

    module.fit_parameters = fit_parameters
    module.overshoot_trajectory = lambda t, f, scale=1.0: 4.0 * np.exp(-(((np.asarray(t) - 150) / 120) ** 2))
    monkeypatch.setitem(sys.modules, "overshoot_characterisation", module)
    return calls


class TestOvershootInset:
    @staticmethod
    def indicator(ax):
        from matplotlib.inset import InsetIndicator
        found = [c for c in ax.get_children() if isinstance(c, InsetIndicator)]
        return found[0] if found else None

    def test_default_draws_no_inset_and_needs_no_module(self, da, run, monkeypatch):
        monkeypatch.setitem(sys.modules, "overshoot_characterisation", None)   # import would fail
        _, axes = da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=3), run)
        assert axes[-1].child_axes == [] and self.indicator(axes[-1]) is None

    def test_inset_is_drawn_in_the_last_panel_only(self, da, run, fake_overshoot_module):
        cfg = da.StatePlotConfig(overshoot_inset=da.OvershootIllustration())
        _, axes = da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=3), run, cfg)
        assert len(axes[-1].child_axes) == 1 and all(ax.child_axes == [] for ax in axes[:-1])
        assert axes[-1].child_axes[0].get_title() == "Overshoot"

    def test_default_illustration_highlights_the_original_cell(self, da, run, fake_overshoot_module):
        # T_peak=4 (row 2), t_conv=300 (column 2) -> the cell that used to be hardcoded as (1.5, 1.5, 1, 1)
        cfg = da.StatePlotConfig(overshoot_inset=da.OvershootIllustration())
        _, axes = da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=3), run, cfg)
        rect = self.indicator(axes[-1]).rectangle
        assert (rect.get_x(), rect.get_y(), rect.get_width(), rect.get_height()) == (1.5, 1.5, 1.0, 1.0)

    def test_illustration_values_move_the_highlight_and_reach_the_schematic(self, da, run, fake_overshoot_module):
        ill = da.OvershootIllustration(T_lim=2.0, T_peak=5.0, t_conv=500.0)
        _, axes = da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=3), run,
                                da.StatePlotConfig(overshoot_inset=ill))
        rect = self.indicator(axes[-1]).rectangle
        assert (rect.get_x(), rect.get_y()) == (3.5, 2.5)        # column 4 (t_conv 500), row 3 (T_peak 5)
        assert fake_overshoot_module["fit"] == (1, {"T_lim": 2.0, "t_conv": 500.0, "T_max": 5.0})

    def test_nearest_cell_is_used_on_a_resampled_grid(self, da, run, fake_overshoot_module, monkeypatch):
        monkeypatch.setattr(da, "calculate_clean_ticks", lambda a, b, n=5: np.array([a, b]))
        cfg = da.StatePlotConfig(resample=da.ResampleConfig(), overshoot_inset=da.OvershootIllustration())
        _, axes = da.state_plot(random_overshoot_state_df(_drive_amoc, n_points=1500), run, cfg)
        rect = self.indicator(axes[-1]).rectangle
        # T_peak 4.0 -> row 8 of arange(2, 6.1, 0.25); t_conv 300 -> nearest of 100 + 37.5 k is k=5 (287.5)
        assert (rect.get_x() + 0.5, rect.get_y() + 0.5) == (5, 8)

    def test_illustration_outside_the_grid_fails_before_drawing(self, da, run, fake_overshoot_module):
        cfg = da.StatePlotConfig(overshoot_inset=da.OvershootIllustration(t_conv=5000.0))
        with pytest.raises(ValueError, match="t_conv=5000.0 lies outside"):
            da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=3), run, cfg)

    def test_missing_overshoot_module_raises_import_error(self, da, run, monkeypatch):
        monkeypatch.setitem(sys.modules, "overshoot_characterisation", None)
        cfg = da.StatePlotConfig(overshoot_inset=da.OvershootIllustration())
        with pytest.raises(ImportError):
            da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=3), run, cfg)


# =========================================================================== #
# save_figure / save_results / show_results
# =========================================================================== #
def _tiny_fig():
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    return fig


class TestSaveFigure:
    def test_writes_every_format_named_stem_comma_plotname(self, da, run, tmp_path):
        paths = da.save_figure(_tiny_fig(), run, "stem")
        assert [p.name for p in paths] == [f"stem,HL,{run.time}.pdf", f"stem,HL,{run.time}.png"]
        assert all(p.is_file() and p.parent == tmp_path for p in paths)

    def test_suffix_is_appended(self, da, run):
        assert [p.name for p in da.save_figure(_tiny_fig(), run, "stem", suffix=2)] == [f"stem,HL,{run.time},2.pdf", f"stem,HL,{run.time},2.png"]

    @pytest.mark.parametrize("plotname", [None, ""])
    def test_empty_plotname_is_left_out(self, da, run, plotname):
        paths = da.save_figure(_tiny_fig(), replace(run, plotname=plotname), "stem", suffix="a")
        assert [p.name for p in paths] == [f"stem,{run.time},a.pdf", f"stem,{run.time},a.png"]

    def test_formats_come_from_run_settings(self, da, run):
        paths = da.save_figure(_tiny_fig(), replace(run, formats=("svg",)), "stem")
        assert [p.name for p in paths] == [f"stem,HL,{run.time}.svg"]

    def test_output_dir_none_writes_nothing(self, da, run, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert da.save_figure(_tiny_fig(), replace(run, output_dir=None), "stem") == []
        assert list(tmp_path.iterdir()) == []

    def test_creates_missing_directories(self, da, run, tmp_path):
        paths = da.save_figure(_tiny_fig(), replace(run, output_dir=tmp_path / "a" / "b"), "stem")
        assert all(p.is_file() for p in paths)

    def test_plotly_figures_are_saved_as_html(self, da, run, tmp_path):
        paths = da.save_figure(go.Figure(go.Sankey(node=dict(label=["a", "b"]), link=dict(source=[0], target=[1], value=[1]))),
                               run, "sankey")
        assert [p.name for p in paths] == [f"sankey,HL,{run.time}.html"]
        assert "plotly" in paths[0].read_text()


class TestSaveResults:
    def test_state_plot(self, da, run):
        fig, axes = da.state_plot(probabilistic_state_df(_drive_amoc, n_lhc=3), run)
        paths = da.save_results({"state_plot": (fig, axes)}, run)
        assert [p.name for p in paths] == [f"state_plot,HL,{run.time}.pdf", f"state_plot,HL,{run.time}.png"]

    def test_single_intervention_matrix_uses_the_mode_as_stem(self, da, run):
        figs = im(da, run, counted_state_df(COUNTS), mode="ATE")
        paths = da.save_results({"intervention_matrix": figs}, run, da.InfluenceMatrixConfig(mode="ATE"))
        assert [p.name for p in paths] == [f"ATE,HL,{run.time}.pdf", f"ATE,HL,{run.time}.png"]

    def test_intervention_matrix_defaults_to_pf(self, da, run):
        figs = im(da, run, counted_state_df(COUNTS))
        assert [p.name for p in da.save_results({"intervention_matrix": figs}, run)][0] == f"PF,HL,{run.time}.pdf"

    def test_network_effects_saves_figure_and_sankey(self, da, run, net_df):
        result = da.network_effects(net_df, run)
        paths = da.save_results({"network_effects": result}, run)
        assert [p.name for p in paths] == [f"transfer_matrix,HL,{run.time}.pdf", f"transfer_matrix,HL,{run.time}.png",
                                           f"sankey,HL,{run.time}.html"]

    def test_nothing_is_saved_without_output_dir(self, da, run, net_df):
        result = da.network_effects(net_df, run)
        assert da.save_results({"network_effects": result}, replace(run, output_dir=None)) == []

    def test_run_analyses_then_save_results_end_to_end(self, da, run, tmp_path):
        df = counted_state_df(COUNTS)
        results = da.run_analyses(df, run, ("intervention_matrix",), influence_cfg=da.InfluenceMatrixConfig(mode="ATE"))
        da.save_results(results, run, da.InfluenceMatrixConfig(mode="ATE"))
        assert sorted(p.name for p in tmp_path.iterdir()) == [f"ATE,HL,{run.time}.pdf", f"ATE,HL,{run.time}.png"]


class TestShowResults:
    def test_shows_matplotlib_and_sankey_figures(self, da, no_show, monkeypatch):
        calls = []

        class FakeSankey:
            def show(self):
                calls.append("sankey")

        da.show_results({"network_effects": (object(), FakeSankey())})
        assert no_show == [1] and calls == ["sankey"]

    def test_without_network_effects_only_matplotlib(self, da, no_show):
        da.show_results({"state_plot": (object(), [])})
        assert no_show == [1]


# =========================================================================== #
# settings objects, run_analyses and main
# =========================================================================== #
class TestSettings:
    def test_run_settings_defaults(self, da, tmp_path):
        run = da.RunSettings(folder=tmp_path)
        assert (run.output_dir, run.plotname, run.time, run.show) == (None, "HL", 50_000, True)
        assert (run.interaction_strength, run.treated_strength) == (0.0, 1.0)

    def test_run_settings_are_frozen(self, da, tmp_path):
        with pytest.raises(dataclasses.FrozenInstanceError):
            da.RunSettings(folder=tmp_path).time = 1

    def test_resample_defaults_match_the_original_grids(self, da):
        cfg = da.ResampleConfig()
        assert cfg.kernel == "epanechnikov" and cfg.bandwidth is None
        assert list(cfg.axes) == ["T_lim", "T_peak", "t_conv"]
        assert [len(a) for a in cfg.axes.values()] == [3, 17, 25]

    def test_resample_axes_are_not_shared_between_instances(self, da):
        a, b = da.ResampleConfig(), da.ResampleConfig()
        assert a.axes is not b.axes

    def test_properties_default_and_are_immutable(self, da, tmp_path):
        assert da.RunSettings(folder=tmp_path).properties == ("T_lim", "T_peak", "t_conv")
        assert isinstance(da.OVERSHOOT_PROPERTIES, tuple)

    def test_influence_config_defaults(self, da):
        cfg = da.InfluenceMatrixConfig()
        assert (cfg.mode, cfg.exclude_components, cfg.amoc_timing, cfg.max_panels) == ("PF", ("REEF",), None, 5)


class TestRunAnalyses:
    @pytest.fixture
    def calls(self, da, monkeypatch):
        calls = []
        for name in ("state_plot", "intervention_matrix", "network_effects"):
            monkeypatch.setattr(da, name, lambda df, run, cfg=None, _n=name: calls.append((_n, run, cfg)) or _n.upper())
        return calls

    def test_runs_only_the_selected_analyses_in_the_given_order(self, da, run, calls):
        results = da.run_analyses("df", run, ("network_effects", "state_plot"))
        assert [c[0] for c in calls] == ["network_effects", "state_plot"]
        assert results == {"network_effects": "NETWORK_EFFECTS", "state_plot": "STATE_PLOT"}

    def test_passes_run_and_matching_config_to_each_analysis(self, da, run, calls):
        sp, im_cfg, ne = da.StatePlotConfig(), da.InfluenceMatrixConfig(), da.NetworkEffectsConfig()
        da.run_analyses("df", run, ("state_plot", "intervention_matrix", "network_effects"), sp, im_cfg, ne)
        assert calls == [("state_plot", run, sp), ("intervention_matrix", run, im_cfg), ("network_effects", run, ne)]

    def test_no_analyses_does_nothing(self, da, run, calls):
        assert da.run_analyses("df", run, ()) == {} and calls == []

    def test_unknown_analysis_raises_before_running_anything(self, da, run, calls):
        with pytest.raises(ValueError, match="Unknown analyses"):
            da.run_analyses("df", run, ("state_plot", "nope"))
        assert calls == []


class TestMain:
    @pytest.fixture
    def recorded(self, da, monkeypatch):
        rec = {"style": 0, "loads": [], "run": None}
        monkeypatch.setattr(da, "apply_paper_style", lambda *a, **k: rec.__setitem__("style", rec["style"] + 1))
        monkeypatch.setattr(da, "load_longform_df", lambda path: rec["loads"].append(Path(path)) or "STATE_DF")
        return rec

    def test_main_applies_style_loads_data_dispatches_saves_and_shows(self, da, recorded, monkeypatch):
        recorded["saved"], recorded["shown"] = [], []
        monkeypatch.setattr(da, "run_analyses", lambda *args: recorded.__setitem__("run", args) or {"r": 1})
        monkeypatch.setattr(da, "save_results", lambda *a: recorded["saved"].append(a))
        monkeypatch.setattr(da, "show_results", lambda r: recorded["shown"].append(r))
        da.main()
        assert recorded["style"] == 1
        assert [p.name for p in recorded["loads"]] == ["dataframe.csv"]   # timing data only loaded when needed
        state_df, run, analyses, sp_cfg, im_cfg, ne_cfg = recorded["run"]
        assert state_df == "STATE_DF"
        assert isinstance(run, da.RunSettings) and run.folder == recorded["loads"][0].parent
        # assert tuple(analyses) == ("state_plot",)
        assert sp_cfg.resample is not None            # same as the former random_overshoot=True
        assert im_cfg.mode == "ATE" and im_cfg.amoc_timing is None
        assert isinstance(ne_cfg, da.NetworkEffectsConfig)
        assert recorded["saved"] == [({"r": 1}, run, im_cfg)]      # saving is main's job now
        assert recorded["shown"] == [{"r": 1}]

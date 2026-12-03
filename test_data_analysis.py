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
COMPONENTS = ["AMOC", "GIS", "WAIS"]             # 'total' is plotted separately


def _comp_matrix(fig):
    """(interventions x components) heatmap of the first intervention_matrix figure."""
    return np.ma.filled(fig.axes[0].images[0].get_array().astype(float), np.nan)


def _total_matrix(fig):
    return np.ma.filled(fig.axes[2].images[0].get_array().astype(float), np.nan)


def im(da, run, df, *, mode="PF", timing=None, **cfg_kwargs):
    """intervention_matrix with the config built from keyword arguments."""
    cfg = da.InfluenceMatrixConfig(mode=mode, amoc_timing=timing, **cfg_kwargs)
    return da.intervention_matrix(df, run, cfg)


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

    def test_x_ticks_use_four_evenly_spaced_tconv_values(self, state_plot_result):
        # QUIRK: linspace(0, 4, 4) is truncated to int16 -> positions 0,1,2,4 (not evenly spaced)
        _, axes = state_plot_result
        ax = axes[-1]
        assert list(ax.get_xticks()) == [0, 1, 2, 4]
        assert [t.get_text() for t in ax.get_xticklabels()] == ["100", "200", "300", "500"]

    def test_driven_component_has_strongly_positive_z_score(self, state_plot_result):
        _, axes = state_plot_result
        amoc = np.ma.filled(axes[3].images[0].get_array().astype(float), np.nan)
        assert np.nanmean(amoc) > 3

    def test_undriven_components_have_z_scores_near_zero(self, state_plot_result):
        _, axes = state_plot_result
        for ax in axes[4:]:  # Amazonas, GIS
            z = np.ma.filled(ax.images[0].get_array().astype(float), np.nan)
            assert abs(np.nanmean(z)) < 1

    def test_total_panels_reflect_extra_tipped_component(self, state_plot_result):
        # total = number of tipped components, so AMOC being driven shows up as positive impact
        _, axes = state_plot_result
        for ax in axes[:3]:
            z = np.ma.filled(ax.images[0].get_array().astype(float), np.nan)
            assert np.nanmean(z) > 0

    def test_two_colorbars(self, state_plot_result):
        fig, _ = state_plot_result
        # 6 image axes + 2 colorbars
        assert len(fig.axes) == 8

    def test_show_flag_controls_plt_show(self, da, run, no_show):
        df = probabilistic_state_df(_drive_amoc, n_lhc=5)
        da.state_plot(df, run)
        assert no_show == []
        da.state_plot(df, replace(run, show=True))
        assert no_show == [1]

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
        cfg = da.StatePlotConfig(resample=da.ResampleConfig())
        fig, axes = da.state_plot(df, run, cfg)
        # T_peak: arange(2, 6.1, 0.25) -> 17 rows; t_conv: arange(100, 1001, 37.5) -> 25 cols
        assert all(ax.images[0].get_array().shape == (17, 25) for ax in axes)
        amoc = np.ma.filled(axes[3].images[0].get_array().astype(float), np.nan)
        assert np.nanmean(amoc) > 1
        assert np.isfinite(amoc).mean() > 0.5   # cells outside the kernel support are NaN

    def test_quirk_random_overshoot_z_scores_can_explode(self, da, run, tick_spy):
        # QUIRK: near-empty cells at the edge of the kernel support get a standard error ~ 0,
        # so z = impact / se is astronomically large (1e6..1e8). calculate_clean_ticks then builds
        # a tick array with that many entries and the real function runs out of memory.
        # Fix idea: mask cells with n_eff < some minimum, or cap the number of ticks.
        df = random_overshoot_state_df(_drive_amoc)
        da.state_plot(df, run, da.StatePlotConfig(resample=da.ResampleConfig()))
        widest = max(vmax - vmin for vmin, vmax in tick_spy)
        assert widest > 1e4

    def test_custom_time_column(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=8).rename(columns={TIME: 1234})
        fig, axes = da.state_plot(df, replace(run, time=1234))
        assert len(axes) == 6

    def test_missing_required_component_raises(self, da, run):
        df = probabilistic_state_df(_drive_amoc, comps=("AMOC", "GIS", "WAIS"), n_lhc=5)
        with pytest.raises(KeyError):
            da.state_plot(df, run)  # needs "Amazonas"

    def test_fewer_than_three_tlims_raises(self, da, run):
        # QUIRK: tlim_index = 2 is hardcoded for the lower row
        df = probabilistic_state_df(_drive_amoc, tlims=(0.0, 1.0), n_lhc=5)
        with pytest.raises(IndexError):
            da.state_plot(df, run)


class TestStatePlotConfigOptions:
    def test_baseline_and_treated_strength_define_the_sign_of_the_impact(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=15)
        swapped = replace(run, baseline_strength=1.0, treated_strength=0.0)
        _, axes = da.state_plot(df, swapped)
        amoc = np.ma.filled(axes[3].images[0].get_array().astype(float), np.nan)
        assert np.nanmean(amoc) < -3

    def test_detail_components_choose_the_lower_row(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=5)
        cfg = da.StatePlotConfig(detail_components=("WAIS", "GIS", "AMOC"))
        _, axes = da.state_plot(df, run, cfg)
        assert [ax.get_title(loc="left") for ax in axes[3:]] == ["d) WAIS", "e) GIS", "f) AMOC"]

    def test_tlim_index_selects_the_lower_row_panel(self, da, run):
        df = probabilistic_state_df(_drive_amoc, n_lhc=5)
        _, axes = da.state_plot(df, run, da.StatePlotConfig(tlim_index=0))
        assert axes[3].images[0].get_array().shape == (4, 5)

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

    def test_returns_one_figure_with_four_axes_for_single_grid_point(self, da, state_df, run):
        figs = im(da, run, state_df, mode="ATE")
        assert isinstance(figs, list) and len(figs) == 1
        assert len(figs[0].axes) == 4  # components, its cbar, total, its cbar

    def test_axis_labels_order_and_total_split_off(self, da, state_df, run):
        fig = im(da, run, state_df, mode="ATE")[0]
        comp_ax, _, total_ax, _ = fig.axes
        assert [t.get_text() for t in comp_ax.get_xticklabels()] == COMPONENTS
        assert [t.get_text() for t in comp_ax.get_yticklabels()] == INTERVENTIONS
        assert [t.get_text() for t in total_ax.get_xticklabels()] == ["total"]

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

    def test_uses_baseline_strength_only(self, da, run, two_strengths):
        fig = im(da, run, two_strengths, mode="ATE")[0]
        assert _comp_matrix(fig)[1, 0] == pytest.approx(0.5)

    def test_baseline_strength_is_configurable(self, da, run, two_strengths):
        fig = im(da, replace(run, baseline_strength=1.0), two_strengths, mode="ATE")[0]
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

    def test_show_flag_controls_plt_show(self, da, state_df, run, no_show):
        im(da, run, state_df, mode="ATE")
        assert no_show == []
        im(da, replace(run, show=True), state_df, mode="ATE")
        assert no_show == [1]

    def test_missing_time_column_raises(self, da, state_df, run):
        with pytest.raises(KeyError):
            im(da, replace(run, time=999), state_df)


class TestInterventionMatrixOutputs:
    def test_png_is_saved_as_mode_comma_HL(self, da, run):
        im(da, run, counted_state_df(COUNTS), mode="ATE")
        assert [p.name for p in run.output_dir.iterdir()] == ["ATE,HL.png"]
        im(da, run, counted_state_df(COUNTS), mode="PF")
        assert sorted(p.name for p in run.output_dir.iterdir()) == ["ATE,HL.png", "PF,HL.png"]

    def test_output_dir_is_created_if_missing(self, da, run, tmp_path):
        target = tmp_path / "does" / "not" / "exist"
        im(da, replace(run, output_dir=target), counted_state_df(COUNTS), mode="ATE")
        assert (target / "ATE,HL.png").is_file()

    def test_few_grid_points_give_one_figure_per_point(self, da, run):
        df = multi_point_state_df(tpeaks=(2.0, 3.0, 4.0))
        figs = im(da, run, df, mode="ATE")
        assert len(figs) == 3

    def test_quirk_all_figures_share_one_filename(self, da, run):
        # QUIRK: with 3 figures only ONE png exists, because every figure is saved to the same
        # path and the last one wins. Decide in the refactor whether that is intended.
        df = multi_point_state_df(tpeaks=(2.0, 3.0, 4.0))
        im(da, run, df, mode="ATE")
        assert len(list(run.output_dir.glob("*.png"))) == 1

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

    def test_no_output_dir_or_no_plotname_saves_nothing(self, da, run, tmp_path):
        im(da, replace(run, output_dir=None), counted_state_df(COUNTS), mode="ATE")
        im(da, replace(run, plotname=None), counted_state_df(COUNTS), mode="ATE")
        assert list(tmp_path.iterdir()) == []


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

    def test_timing_dataframe_with_strength_level_is_sliced_to_baseline_strength(self, da, run, state_df):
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

    def test_saves_pdf_and_png(self, network_result):
        _, _, out = network_result
        assert sorted(p.name for p in out.iterdir()) == [
            "transfer_matrix,test.pdf", "transfer_matrix,test.png"]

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

    def test_no_output_dir_writes_nothing(self, da, net_df, run, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        da.network_effects(net_df, replace(run, output_dir=None))
        assert list(tmp_path.iterdir()) == []

    def test_quirk_plotname_none_ends_up_in_filename(self, da, net_df, run, tmp_path):
        # QUIRK: plotname=None is formatted into the file name
        da.network_effects(net_df, replace(run, plotname=None))
        assert (tmp_path / "transfer_matrix,None.pdf").is_file()

    def test_output_dir_is_created(self, da, net_df, run, tmp_path):
        da.network_effects(net_df, replace(run, output_dir=tmp_path / "a" / "b", plotname="x"))
        assert (tmp_path / "a" / "b" / "transfer_matrix,x.png").is_file()

    def test_show_flag_shows_both_figures(self, da, net_df, run, monkeypatch, no_show):
        sankey_calls = []
        monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: sankey_calls.append(1))
        da.network_effects(net_df, run)
        assert no_show == [] and sankey_calls == []
        da.network_effects(net_df, replace(run, show=True))
        assert no_show == [1] and sankey_calls == [1]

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
        swapped = replace(run, baseline_strength=1.0, treated_strength=0.0)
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


# =========================================================================== #
# settings objects, run_analyses and main
# =========================================================================== #
class TestSettings:
    def test_run_settings_defaults(self, da, tmp_path):
        run = da.RunSettings(folder=tmp_path)
        assert (run.output_dir, run.plotname, run.time, run.show) == (None, "HL", 50_000, True)
        assert (run.baseline_strength, run.treated_strength) == (0.0, 1.0)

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
        monkeypatch.setattr(da, "run_analyses", lambda *args: rec.__setitem__("run", args))
        return rec

    def test_main_applies_style_loads_data_and_dispatches(self, da, recorded):
        da.main()
        assert recorded["style"] == 1
        assert [p.name for p in recorded["loads"]] == ["dataframe.csv"]   # timing data only loaded when needed
        state_df, run, analyses, sp_cfg, im_cfg, ne_cfg = recorded["run"]
        assert state_df == "STATE_DF"
        assert isinstance(run, da.RunSettings) and run.folder == recorded["loads"][0].parent
        assert tuple(analyses) == ("state_plot",)
        assert sp_cfg.resample is not None            # same as the former random_overshoot=True
        assert im_cfg.mode == "ATE" and im_cfg.amoc_timing is None
        assert isinstance(ne_cfg, da.NetworkEffectsConfig)
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from plotly import graph_objects as go

from scipy.spatial import cKDTree
import scipy.sparse as sp

OVERSHOOT_PROPERTIES = ["T_lim", "T_peak", "t_conv"]

PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "font.sans-serif": ["Latin Modern"],
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "figure.constrained_layout.use": True,
    "legend.frameon": False,
    "figure.dpi": 200,
}


def apply_paper_style(usetex: bool = True) -> None:
    """Set the matplotlib style for the paper figures. Call once from main()."""
    plt.rcParams.update({**PAPER_STYLE, "text.usetex": usetex})


KERNELS = {
    "gaussian":     lambda r: np.exp(-0.5 * r**2),     # bandwidth = sigma, truncated at `truncate` sigmas
    "epanechnikov": lambda r: 1 - r**2,                # compact, support r < 1
    "tricube":      lambda r: (1 - r**3) ** 3,
    "triangular":   lambda r: 1 - r,
    "box":          lambda r: np.ones_like(r),
}

@dataclass(frozen=True)
class FigureSize:
    width_type: str = "article"
    fraction: float = 1
    subplots: tuple[int, int] = (1, 1)

    def inches(self) -> tuple[float, float]:
        widths_pt = {
            "article": 418.25,
            "thesis": 398.33864,
            "report": 345.0,
            "prb": (3 + 3 / 8) * 72.27,
        }
        try:
            width = widths_pt[self.width_type]
        except KeyError as exc:
            raise ValueError(f"Unknown width type: {self.width_type}") from exc

        fig_width = width * self.fraction / 72.27
        golden_ratio = (5 ** 0.5 - 1) / 2
        fig_height = fig_width * golden_ratio * np.sqrt(self.subplots[0] / self.subplots[1])
        return fig_width, fig_height


@dataclass(frozen=True)
class MatrixGrid:
    matrices: list[np.ndarray]
    titles: list[str]
    x_ticks: np.ndarray | None = None
    x_ticklabels: np.ndarray | None = None
    y_ticks: np.ndarray | None = None
    y_ticklabels: np.ndarray | None = None

    @classmethod
    def from_impact_frame(
        cls,
        impact_df: pd.DataFrame,
        t_limits: Iterable[float] | None = None,
    ) -> "MatrixGrid":
        tlim_options = impact_df.index.get_level_values("T_lim").unique().sort_values()
        if t_limits is None:
            t_limits = tlim_options

        tconv = impact_df.index.get_level_values("t_conv").unique().sort_values()
        matrices = []
        titles = []

        for tlim in t_limits:
            df_slice = impact_df.xs(tlim, level="T_lim")
            matrices.append(df_slice.unstack("t_conv").sort_index().values)
            decimal = int(tlim - int(tlim) != 0)
            titles.append(fr"$T_{{\mathrm{{lim}}}}={tlim:.{decimal}f}^\circ C$")

        tpeak = df_slice.index.get_level_values("T_peak").unique().sort_values()
        x_ticks = np.int16(np.linspace(0, len(tconv) - 1, 4, endpoint=True))
        y_ticks = np.int16(np.linspace(0, len(tpeak) - 1, 5, endpoint=True))
        return cls(
            matrices=matrices,
            titles=titles,
            x_ticks=x_ticks,
            x_ticklabels=np.int16(tconv.round(0))[x_ticks],
            y_ticks=y_ticks,
            y_ticklabels=tpeak.round(1)[y_ticks],
        )

    def with_titles(self, titles: list[str]) -> "MatrixGrid":
        return MatrixGrid(
            matrices=self.matrices,
            titles=titles,
            x_ticks=self.x_ticks,
            x_ticklabels=self.x_ticklabels,
            y_ticks=self.y_ticks,
            y_ticklabels=self.y_ticklabels,
        )


@dataclass(frozen=True)
class GridPlotConfig:
    nrows: int
    ncols: int
    size: FigureSize
    xlabel: str | None = None
    ylabel: str | None = None
    cbar_label: str | None = None
    cbar_axis: int | None = None
    cmap: str = "inferno"


@dataclass(frozen=True)
class InfluenceResult:
    influences: dict[str, dict[str, pd.DataFrame]]
    matrix: np.ndarray
    temperatures: np.ndarray


@dataclass(frozen=True)
class InfluenceMatrixPlotConfig:
    mode: str = "ATE"
    plotname: str | None = None
    output_dir: Path | None = None


@dataclass(frozen=True)
class NetworkTransition:
    intervention: str
    component: str


@dataclass(frozen=True)
class NetworkEffectsConfig:
    combinations: tuple[NetworkTransition, ...] = (
        NetworkTransition("GIS", "AMOC"),
        NetworkTransition("WAIS", "AMOC"),
        NetworkTransition("AMOC", "WAIS"),
    )
    sankey_transition: NetworkTransition = NetworkTransition("WAIS", "AMOC")
    sankey_strength: float | None = None          # None -> RunSettings.treated_strength
    exclude_components: tuple[str, ...] = ("NINO",)


@dataclass(frozen=True)
class RunSettings:
    """Everything that is chosen once per run and shared by all analyses (set in main())."""
    folder: Path                                  # where dataframe.csv / timing_dataframe.csv live
    output_dir: Path | None = None                # None -> nothing is saved
    plotname: str | None = "HL"                   # suffix of saved file names
    time: int = 50_000                            # which time column of the data to analyse
    show: bool = True
    # Strength levels. state_plot plots (treated - baseline); intervention_matrix uses the baseline
    # strength only; network_effects shows baseline (left column) and treated (right column).
    baseline_strength: float = 0.0
    treated_strength: float = 1.0


def _default_resample_axes() -> dict[str, np.ndarray]:
    return {"T_lim": np.arange(0, 2.1, 1),
            "T_peak": np.arange(2, 6.1, 1 / 3 * 0.75),
            "t_conv": np.arange(100, 1001, 50 * 0.75)}


@dataclass(frozen=True, eq=False)
class ResampleConfig:
    """Kernel-smooth randomly sampled overshoot parameters onto a regular grid."""
    axes: dict[str, np.ndarray] = field(default_factory=_default_resample_axes)
    kernel: str = "epanechnikov"
    bandwidth: dict[str, float] | None = None     # None -> one grid spacing per axis


@dataclass(frozen=True, eq=False)
class StatePlotConfig:
    resample: ResampleConfig | None = None        # None -> data already lies on a grid ("exact")
    detail_components: tuple[str, ...] = ("AMOC", "Amazonas", "GIS")   # lower row, exactly three
    tlim_index: int = 2                           # which T_lim panel the lower row shows
    exclude_components: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.detail_components) != 3:
            raise ValueError("detail_components must name exactly three components (2x3 layout).")


@dataclass(frozen=True, eq=False)
class AmocTiming:
    """
    Take AMOC's tipped/stable signal from tipping times instead of the final state.

    ``fixed_cutoff``: AMOC counts as tipped when its tipping time is at or before ``cutoff``.
    ``causal_completion``: AMOC counts as tipped when it tips at or before the corresponding
    tipping time of the intervened component (only for ``causal_interventions``).
    """
    timing_dataframe: pd.DataFrame | pd.Series | str | Path
    mode: str
    cutoff: float | None = None
    causal_interventions: tuple[str, ...] = ("GIS", "WAIS")

    def __post_init__(self) -> None:
        if self.timing_dataframe is None:
            raise ValueError("timing_dataframe is required for AMOC timing.")
        mode = self.mode.lower()
        if mode not in {"fixed_cutoff", "causal_completion"}:
            raise ValueError("AmocTiming.mode must be 'fixed_cutoff' or 'causal_completion'.")
        if mode == "fixed_cutoff" and self.cutoff is None:
            raise ValueError("AmocTiming.cutoff is required when mode='fixed_cutoff'.")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "causal_interventions", tuple(self.causal_interventions))


@dataclass(frozen=True, eq=False)
class InfluenceMatrixConfig:
    mode: str = "PF"                              # "PF" (probability factor, plotted as log2) or "ATE"
    exclude_components: tuple[str, ...] = ("REEF",)   # dropped as component AND as intervention
    amoc_timing: AmocTiming | None = None
    max_panels: int = 5                           # fewer grid points -> one figure each, else averaged


def calculate_clean_ticks(vmin: float, vmax: float, target_ticks: int = 5) -> np.ndarray:
    bounds = np.asarray([vmin, vmax], dtype=float)
    if not np.all(np.isfinite(bounds)):
        return np.array([])

    vmin, vmax = np.sort(bounds)
    if np.isclose(vmin, vmax):
        return np.array([vmin])

    data_range = vmax - vmin
    acceptable_intervals = [0.1, 0.2, 0.25, 0.5, 1, 10, 20, 50, 100]
    preferred_interval = acceptable_intervals[0]
    for interval in acceptable_intervals:
        if interval >= data_range:
            break
        if np.ceil(data_range / interval) >= target_ticks:
            preferred_interval = interval

    start = np.ceil(vmin / preferred_interval) * preferred_interval
    ticks = np.round(np.array([vmin, *np.arange(start, vmax, preferred_interval), vmax]), 2)
    ticks = np.unique(ticks[np.isfinite(ticks)])
    if len(ticks) > 2 and ticks[1] - vmin < preferred_interval / 4:
        ticks = np.delete(ticks, 1)
    if len(ticks) > 2 and vmax - ticks[-2] < preferred_interval / 4:
        ticks = np.delete(ticks, -2)
    return ticks


def load_longform_df(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    index_value_demarcation = df.columns.get_loc("component") + 1
    long_idx = pd.MultiIndex.from_frame(df.drop(columns=df.columns[index_value_demarcation:]))
    long_df = pd.DataFrame(
        {key: df[key].to_numpy() for key in df.columns[index_value_demarcation:]},
        index=long_idx,
    )
    long_df = long_df.loc[~long_df.index.duplicated(), :]

    try:
        long_df.columns = np.int32(np.float32(long_df.columns))
    except ValueError:
        if "year" in long_idx.names:
            long_df = long_df.unstack("year")
            long_df.columns = long_df.columns.get_level_values(1)
    return long_df


def hatch_nan_cells(ax: Axes, values: np.ndarray, hatch: str = "////", edgecolor: str = "white") -> None:
    nan_rows, nan_cols = np.where(np.isnan(values))
    for row, col in zip(nan_rows, nan_cols):
        ax.add_patch(Rectangle(
            (col - 0.5, row - 0.5),
            1,
            1,
            facecolor="none",
            edgecolor=edgecolor,
            hatch=hatch,
            linewidth=0.0,
            antialiased=False,
            zorder=3,
        ))


def extract_overshoot_grid(df: pd.DataFrame | pd.Series) -> np.ndarray:
    return df.index.to_frame(index=False)[OVERSHOOT_PROPERTIES].drop_duplicates().to_numpy()

def with_total_count(state_df, threshold=0.0, total_label="total", component_level="component"):
    """Indicator per component, plus a 'total' component = number of tipped components per sample."""
    if isinstance(state_df, pd.Series):
        state_df = state_df.to_frame(state_df.name or "value")

    parts = state_df.drop(total_label, level=component_level, errors="ignore")
    ind = (parts > threshold).astype(float)            # NaN -> False, as in your (x > 0)

    keys = [n for n in ind.index.names if n != component_level]
    total = ind.groupby(keys).sum()                    # sum over components, per sample
    total[component_level] = total_label
    total = total.set_index(component_level, append=True).reorder_levels(ind.index.names)

    return pd.concat([ind, total]).sort_index()

def smooth_to_grid(
    state_df,
    axes: dict,                      # {"T_lim": arr, "T_peak": arr, "t_conv": arr}
    kernel: str = "epanechnikov",    # any of KERNELS, or "exact" (grid-aligned data only)
    bandwidth: dict | None = None,   # per axis, in units of grid spacing; 0 = exact match on that axis
    norm: str = "euclidean",         # or "chebyshev"
    threshold: float | None = 0.0,   # indicator (value > threshold); None = average raw values
    group_levels: list | None = None,  # default: all levels except lhc and the properties
    component_level: str = "component",
    out_order=("T_peak", "T_lim", "t_conv"),
    min_weight: float = 1e-12,       # total kernel weight below this -> NaN
    truncate: float = 3.0,           # gaussian cutoff in sigmas
    tol: float = 1e-6,               # alignment tolerance (fraction of spacing) for exact matching
    verbose: bool = True,
    uncertainty: bool = True,
):
    """
    Smoothes randomly placed data points to a grid, using a kernel. Kernel "exact" makes it work for grid aligned data.
    Equivalent to cell clipping with
    kernel="box",
    bandwidth={"T_peak": 0.5, "t_conv": 0.5},
    norm="chebyshev",
    Args:
        state_df:
        axes:
        kernel:
        bandwidth:
        norm:
        threshold:
        group_levels:
        total_label:
        component_level:
        out_order:
        min_weight:
        truncate:
        tol:
        verbose:

    Returns:

    """
    names = list(axes)
    axes_arr = {n: np.asarray(axes[n], float) for n in names}
    spacing = {n: (np.median(np.diff(a)) if len(a) > 1 else 1.0) for n, a in axes_arr.items()}

    # default: T_lim is discrete -> exact match; other axes smooth over one grid spacing
    bw = {n: (0.0 if n == "T_lim" else 1.0) for n in names}
    bw.update(bandwidth or {})

    # ---- long-format data with a point id per unique (T_lim, T_peak, t_conv) ----
    if isinstance(state_df, pd.Series):
        state_df = state_df.to_frame(state_df.name or "value")
    idx_names = list(state_df.index.names)
    df = state_df.reset_index()
    value_cols = [c for c in df.columns if c not in idx_names]
    if group_levels is None:
        group_levels = [n for n in idx_names if n not in names and n != "lhc"]

    grouped = df.groupby(names, sort=True)
    df["_pid"] = grouped.ngroup()
    P = grouped.size().index.to_frame(index=False)[names].to_numpy(float)   # (n_pts, 3)
    G = np.stack(np.meshgrid(*[axes_arr[n] for n in names], indexing="ij"), -1).reshape(-1, len(names))

    # ---- sparse weight matrix W (n_grid x n_pts), built once ----
    cont = [n for n in names if bw[n] > 0]
    exact_mode = kernel == "exact" or not cont
    if exact_mode:
        cont, exact_axes = names, []
        scale = np.array([spacing[n] for n in cont])
        radius, kern = tol, KERNELS["box"]
        p = np.inf
    else:
        exact_axes = [n for n in names if bw[n] == 0]
        scale = np.array([spacing[n] * bw[n] for n in cont])
        radius = truncate if kernel == "gaussian" else 1.0
        kern = KERNELS[kernel]
        p = np.inf if norm.lower() in ("chebyshev", "inf") else 2

    ci = [names.index(n) for n in cont]
    pairs = cKDTree(G[:, ci] / scale).sparse_distance_matrix(
        cKDTree(P[:, ci] / scale), radius, p=p, output_type="ndarray")
    gi, pj, r = pairs["i"], pairs["j"], pairs["v"]

    for n in exact_axes:                       # discrete axes: require equal values
        j = names.index(n)
        keep = np.isclose(G[gi, j], P[pj, j], rtol=0, atol=tol * spacing[n])
        gi, pj, r = gi[keep], pj[keep], r[keep]

    w = kern(r)
    keep = w > 0
    W = sp.csr_matrix((w[keep], (gi[keep], pj[keep])), shape=(len(G), len(P)))
    W2 = W.multiply(W).tocsr()

    uncovered = int((np.asarray(W.sum(axis=0)).ravel() == 0).sum())
    if verbose and uncovered:
        print(f"Warning: {uncovered} of {len(P)} data points get zero weight in every grid cell "
              f"(off-grid for kernel='exact', or outside the kernel support).")

    # ---- kernel-weighted mean per group ----
    def smooth(d, gcols):
        d = d.copy()
        gcols = gcols or ["_all"]
        if "_all" in gcols:
            d["_all"] = 0
        v = d[value_cols]
        v = (v > threshold).astype(float) if threshold is not None else v.astype(float)
        tmp = pd.concat([d[gcols + ["_pid"]], v], axis=1)

        base = tmp.groupby(gcols).size().index
        gframe = base.to_frame(index=False)
        n_g, n_grid = len(gframe), len(G)

        def to_mat(s):
            return (s.unstack("_pid", fill_value=0)
                    .reindex(index=base, columns=range(len(P)), fill_value=0)
                    .to_numpy())

        res = gframe.loc[gframe.index.repeat(n_grid)].reset_index(drop=True)
        res = pd.concat([res, pd.DataFrame(np.tile(G, (n_g, 1)), columns=names)], axis=1)

        se_cols, neff_cols = {}, {}
        for c in value_cols:
            tmp["_sq"] = tmp[c] ** 2
            grp = tmp.groupby(gcols + ["_pid"])
            s1 = to_mat(grp[c].sum())  # per (group, point): sum of values
            s2 = to_mat(grp["_sq"].sum())  # sum of squares
            cnt = to_mat(grp[c].count())  # number of rows

            den = (W @ cnt.T).T  # sum of w * n
            num = (W @ s1.T).T  # sum of w * x
            valid = den > min_weight
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(valid, num / den, np.nan)
            res[c] = mean.ravel()

            if uncertainty:
                den2 = (W2 @ cnt.T).T  # sum of w^2 * n
                num2 = (W @ s2.T).T  # sum of w * x^2
                with np.errstate(invalid="ignore", divide="ignore"):
                    n_eff = np.where(valid, den ** 2 / den2, np.nan)
                    var_b = np.maximum(num2 / den - mean ** 2, 0.0)  # weighted variance (biased)
                    # unbiased: var_b * n_eff/(n_eff-1); SE^2 = var_unbiased / n_eff = var_b/(n_eff-1)
                    se = np.where(n_eff > 1, np.sqrt(var_b / (n_eff - 1)), np.nan)
                se_cols[f"{c}_se"] = se.ravel()
                neff_cols[f"{c}_neff"] = n_eff.ravel()

        if uncertainty:
            res = pd.concat([res, pd.DataFrame(se_cols), pd.DataFrame(neff_cols)], axis=1)
        return res.drop(columns="_all", errors="ignore")

    out = smooth(df, list(group_levels))

    order = [n for n in out_order if n in names] + list(group_levels)
    out = out.set_index(order).sort_index()
    if verbose:
        n_nan = int(out[value_cols].isna().any(axis=1).sum())
        print(f"{n_nan} of {len(out)} (cell, group) entries have no data in range -> NaN")
    return out

def _value_series(data: pd.DataFrame | pd.Series | str | Path) -> pd.Series:
    if isinstance(data, (str, Path)):
        data = load_longform_df(data)
    if isinstance(data, pd.Series):
        return data
    if "values" in data.columns:
        return data["values"]
    if data.shape[1] == 1:
        return data.iloc[:, 0]
    raise ValueError("timing_dataframe must be a Series, contain a 'values' column, or have exactly one column.")


def _timing_series_for_state(
    timing_dataframe: pd.DataFrame | pd.Series | str | Path,
    state_series: pd.Series,
    strength: float,
) -> pd.Series:
    timing_series = _value_series(timing_dataframe)
    if "strength" in timing_series.index.names:
        timing_series = timing_series.xs(strength, level="strength")
    timing_series = timing_series.loc[~timing_series.index.duplicated()]

    missing_levels = [level for level in state_series.index.names if level not in timing_series.index.names]
    if missing_levels:
        raise ValueError(
            "timing_dataframe is missing index levels needed to align with state_df: "
            f"{missing_levels}"
        )

    extra_levels = [level for level in timing_series.index.names if level not in state_series.index.names]
    for level in extra_levels:
        values = timing_series.index.get_level_values(level).unique()
        if len(values) != 1:
            raise ValueError(
                f"timing_dataframe has multiple values for extra level '{level}'. "
                "Slice timing_dataframe to the same scenario as state_df before calling intervention_matrix()."
            )
        timing_series = timing_series.xs(values[0], level=level)

    return timing_series.reorder_levels(state_series.index.names).sort_index()


def _reference_timing_index(index: pd.MultiIndex, reference_component: pd.Series) -> pd.MultiIndex:
    frame = index.to_frame(index=False)
    frame["component"] = reference_component.to_numpy()
    return pd.MultiIndex.from_frame(frame[index.names])


def _with_amoc_timing_signal(state_series: pd.Series, timing: AmocTiming, strength: float) -> pd.Series:
    mode = timing.mode  # already validated and lower-cased by AmocTiming
    timing_series = _timing_series_for_state(timing.timing_dataframe, state_series, strength)
    state_frame = state_series.index.to_frame(index=False)
    target_mask = state_frame["component"].eq("AMOC")
    target_mask &= state_frame["state"].eq(1)
    if mode == "causal_completion":
        target_mask &= state_frame["intervention"].isin(timing.causal_interventions)

    target_index = state_series.index[target_mask.to_numpy()]
    if target_index.empty:
        return state_series

    amoc_times = timing_series.reindex(target_index)
    if mode == "fixed_cutoff":
        tipped = amoc_times.le(float(timing.cutoff)).fillna(False)
    else:
        reference_components = target_index.to_frame(index=False)["intervention"]
        reference_index = _reference_timing_index(target_index, reference_components)
        reference_times = timing_series.reindex(reference_index)
        tipped = (amoc_times.to_numpy() <= reference_times.to_numpy()) & np.isfinite(reference_times.to_numpy())
        tipped = pd.Series(tipped, index=target_index)

    adjusted_state = state_series.copy()
    adjusted_state.loc[target_index] = np.where(tipped.to_numpy(), 1, -1)
    return adjusted_state


def overshoot_plot(ax: Axes) -> None:
    from overshoot_characterisation import overshoot_trajectory, fit_parameters
    vals = {"T_lim": 1.0, "t_conv": 300, "T_max": 4.0}
    params = fit_parameters(1, **vals)
    forcing = lambda t: overshoot_trajectory(t, 1.0, **params)
    time = np.linspace(0, 500, 100)
    inner_color = "w"
    arrowprops = dict(arrowstyle="-", color=inner_color, shrinkA=0, shrinkB=1, lw=0.5)

    ax.plot(time, forcing(time), c=inner_color)
    ax.vlines(vals["t_conv"], ymin=0, ymax=forcing(vals["t_conv"]), color=inner_color, ls=":")
    ax.hlines(vals["T_max"], xmin=0, xmax=time[np.argmax(forcing(time))], color=inner_color, ls=":")
    ax.axhline(vals["T_lim"], ls=":", c=inner_color)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 4.6)
    ax.annotate(
        r"$T_\mathrm{lim}$",
        (500, vals["T_lim"]),
        (440, vals["T_lim"] + 0.55),
        arrowprops=arrowprops,
        fontsize="x-small",
        ha="right",
        color=inner_color,
    )
    ax.annotate(
        r"$T_\mathrm{peak}$",
        (time[np.argmax(forcing(time))], vals["T_max"]),
        (time[np.argmax(forcing(time))] + 90, vals["T_max"] - 0.1),
        arrowprops=arrowprops,
        fontsize="x-small",
        color=inner_color,
    )
    ax.annotate(
        r"$t_\mathrm{conv}$",
        (vals["t_conv"], 0),
        (vals["t_conv"] - 80, 0.22),
        arrowprops=arrowprops,
        fontsize="x-small",
        ha="right",
        color=inner_color,
    )
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title("Overshoot", fontsize="x-small", c="w", pad=0)
    ax.set_xlabel(r"$t$", fontsize="x-small", labelpad=1, color=inner_color)
    ax.set_ylabel(r"$\Delta$GMT", fontsize="x-small", labelpad=-0.1, color=inner_color)
    for spine in ax.spines.values():
        spine.set_color(inner_color)


def extract_influences(
    state_series: pd.Series,
    interventions: pd.Index,
    components: pd.Index,
    mode: str = "ATE",
    max_panels: int = 5,
) -> InfluenceResult:
    mode = mode.upper()
    if mode not in {"ATE", "PF"}:
        raise ValueError(f"Unknown mode {mode}")

    x_plot = extract_overshoot_grid(state_series)
    influence_depth = x_plot.shape[0] if x_plot.shape[0] < max_panels else 1
    if influence_depth == 1 and x_plot.shape[0] >= max_panels:
        x_plot = x_plot[[0]]

    influence_matrix = np.full((len(interventions), len(components), influence_depth), np.nan)
    influences: dict[str, dict[str, pd.DataFrame]] = {}

    for intervention in interventions:
        influences[intervention] = {}
        for component in components:
            if component == intervention:
                continue

            if component == "total":
                manual_total = (
                    state_series.xs(intervention, level="intervention")
                    .drop("total", level="component", errors="ignore")
                    .drop(intervention, level="component", errors="ignore")
                    > 0
                )
                no_tip = manual_total.xs(-1, level="state").groupby(level=["lhc", *OVERSHOOT_PROPERTIES]).sum()
                tip = manual_total.xs(1, level="state").groupby(level=["lhc", *OVERSHOOT_PROPERTIES]).sum()
            else:
                no_tip = (
                    state_series.xs((intervention, -1, component), level=["intervention", "state", "component"])
                    > 0
                ).astype(int)
                tip = (
                    state_series.xs((intervention, 1, component), level=["intervention", "state", "component"])
                    > 0
                ).astype(int)

            tip_mean = tip.groupby(level=OVERSHOOT_PROPERTIES).mean()
            no_tip_mean = no_tip.groupby(level=OVERSHOOT_PROPERTIES).mean()

            if influence_depth == 1:
                index = pd.MultiIndex.from_arrays(x_plot.T, names=OVERSHOOT_PROPERTIES)
                tip_mean = pd.Series([tip_mean.mean()], index=index)
                no_tip_mean = pd.Series([no_tip_mean.mean()], index=index)

            if mode == "PF":
                effect = pd.Series(
                    np.divide(
                        tip_mean.to_numpy(),
                        no_tip_mean.to_numpy(),
                        out=np.full(tip_mean.shape, np.nan, dtype=float),
                        where=no_tip_mean.to_numpy() != 0,
                    ),
                    index=tip_mean.index,
                )
                effect[(tip_mean == 0) & (no_tip_mean == 0)] = 1
            elif mode == "ATE" :
                effect = tip_mean - no_tip_mean


            print(f"{mode} of {intervention} on {component}: {effect.mean():.2f}+-{effect.std():.2f}")
            impact_df = pd.DataFrame({"value": effect}, index=effect.index)
            influences[intervention][component] = impact_df
            influence_matrix[interventions.get_loc(intervention), components.get_loc(component), :] = (
                impact_df.to_numpy().flatten()
            )

    return InfluenceResult(influences, influence_matrix, x_plot)


class AnalysisPlotter:
    def imshow_grid(self, grid: MatrixGrid, config: GridPlotConfig) -> tuple[Figure, list[Axes]]:
        fig, axes = plt.subplots(
            nrows=config.nrows,
            ncols=config.ncols,
            figsize=config.size.inches(),
            sharex=True,
            sharey=True,
        )
        axes_list = [axes] if isinstance(axes, Axes) else list(axes.flat)
        matrices = grid.matrices[: config.nrows * config.ncols]
        finite_values = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices])
        vmin = float(np.min(finite_values))
        vmax = float(np.max(finite_values))
        limit = max(abs(vmin), abs(vmax), 0.05)
        norm = colors.TwoSlopeNorm(vcenter=0, vmin=-limit-0.03, vmax=limit+0.03)

        image = None
        for ax, matrix, title in zip(axes_list, matrices, grid.titles):
            image = ax.imshow(matrix, origin="lower", aspect="auto", cmap=config.cmap, norm=norm)
            ax.set_title(title, loc="left", fontsize="medium")

        if config.xlabel:
            fig.supxlabel(config.xlabel)
        if config.ylabel:
            fig.supylabel(config.ylabel)

        if grid.x_ticks is not None:
            for ax in axes_list:
                ax.set_xticks(grid.x_ticks)
                ax.set_xticklabels(grid.x_ticklabels)

        if grid.y_ticks is not None:
            axes_list[0].set_yticks(grid.y_ticks)
            axes_list[0].set_yticklabels(grid.y_ticklabels)

        if image is not None:
            if config.cbar_axis:
                cbar_axes = axes_list[:config.cbar_axis]
            elif len(axes_list) > 1:
                cbar_axes = axes_list[:len(axes_list) // 2]
            else:
                cbar_axes = axes_list
            cbar = fig.colorbar(image, ax=cbar_axes)
            ticks = calculate_clean_ticks(vmin, vmax, 3)
            cbar.ax.set_ylim(vmin, vmax)
            cbar.ax.set_yticks(ticks)
            # cbar.ax.set_yticklabels([f"{tick:.2g}" for tick in ticks])
            if config.cbar_label:
                cbar.set_label(config.cbar_label, fontsize="small")

        return fig, axes_list

    def plot_overshoot_inset(self, ax: Axes) -> None:
        overshoot_ax = ax.inset_axes((0.49, 0.15, 0.5, 0.5))
        overshoot_ax.patch.set_alpha(0.0)
        inset_indicator = ax.indicate_inset(
            (1.5, 1.5, 1, 1),
            inset_ax=overshoot_ax,
            edgecolor="k",
            alpha=1,
            lw=0.5,
            transform=ax.transData,
        )
        for connector in inset_indicator.connectors:
            connector.set(color="w")
        inset_indicator.connectors[0].set(visible=True)
        inset_indicator.connectors[1].set(visible=True)
        inset_indicator.connectors[3].set(visible=False)
        inset_indicator.rectangle.set(edgecolor="w")
#        overshoot_plot(overshoot_ax)

    def state_plot(
        self,
        state_df: pd.DataFrame | pd.Series,
        run: RunSettings,
        cfg: StatePlotConfig | None = None,
    ) -> tuple[Figure, list[Axes]]:
        cfg = cfg or StatePlotConfig()
        time = run.time
        bandwidth = None
        if cfg.exclude_components:
            state_df = state_df.drop(labels=list(cfg.exclude_components), level="component", errors="ignore")
        if cfg.resample is not None:
            axes = {name: np.asarray(grid) for name, grid in cfg.resample.axes.items()}
            kernel = cfg.resample.kernel
            bandwidth = cfg.resample.bandwidth
        else:
            axes = {"T_lim": state_df.index.get_level_values("T_lim").unique(),
                    "T_peak": state_df.index.get_level_values("T_peak").unique(),
                    "t_conv": state_df.index.get_level_values("t_conv").unique()}
            kernel = "exact"
        state_df = with_total_count(state_df)
        state_df = smooth_to_grid(state_df, axes, threshold=None, kernel=kernel, bandwidth=bandwidth)
        cfgs: dict[str, MatrixGrid] = {}

        for component in state_df.index.get_level_values("component").unique():
            comp = state_df.xs(component, level="component")
            a, b = comp.xs(run.treated_strength, level="strength"), comp.xs(run.baseline_strength, level="strength")
            impact = a.iloc[:, 0] - b.iloc[:, 0]
            impact_se = np.sqrt(a[f"{time}_se"] ** 2 + b[f"{time}_se"] ** 2)  # replace "value" with your column name

            impact_df = impact.to_frame()  # index = (T_lim, T_peak, t_conv)
            impact_se_df = impact_se.to_frame()
            cfgs[component] = MatrixGrid.from_impact_frame(impact/impact_se)  # z-score

        total_titles = [f"{chr(97 + i)}) {title}" for i, title in enumerate(cfgs["total"].titles)]
        total_grid = cfgs["total"].with_titles(total_titles)
        fig, axes = self.imshow_grid(
            total_grid,
            GridPlotConfig(
                nrows=2,
                ncols=3,
                size=FigureSize("article"),
                xlabel="Convergence time / a",
                ylabel=r"Peak temperature / $^\circ C$",
                cbar_label=r"Impact on total",
                cmap="seismic"
            ),
        )

        elements = list(cfg.detail_components)
        tlim_index = cfg.tlim_index
        state_plots = np.array([cfgs[element].matrices for element in elements])
        finite = state_plots[np.isfinite(state_plots)]
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        limit = max(float(np.nanmax(np.abs(finite))), 0.05)
        norm = colors.TwoSlopeNorm(vcenter=0, vmin=-limit-0.03, vmax=limit+0.03)

        image = None
        for i, (ax, component) in enumerate(zip(axes[3:], elements)):
            image = ax.imshow(
                cfgs[component].matrices[tlim_index],
                origin="lower",
                aspect="auto",
                cmap="seismic",
                norm=norm,
            )
            ax.set_title(f"{chr(100 + i)}) {component}", loc="left", fontsize="medium")
        if image is not None:
            colorbar = fig.colorbar(image, ax=axes[3:])
            colorbar.set_label("Impact on element", fontsize="small")
            colorbar.ax.set_ylim(vmin, vmax)
            ticks = calculate_clean_ticks(vmin, vmax, 3)
            colorbar.ax.set_yticks(ticks[np.isfinite(ticks)])

        #self.plot_overshoot_inset(axes[-1])
        if run.show:
            plt.show()
        return fig, axes

    def plot_influence_matrix(
        self,
        influence_matrix: np.ndarray,
        components: pd.Index,
        interventions: pd.Index,
        config: InfluenceMatrixPlotConfig,
    ) -> list[Figure]:
        figures = []
        plot_matrix = np.array(influence_matrix, dtype=float, copy=True)
        if config.mode.upper() == "PF":
            plot_matrix = np.log2(plot_matrix)

        for i in range(plot_matrix.shape[-1]):
            fig, (comp_ax, comp_cmap_ax, total_ax, total_cmap_ax) = plt.subplots(
                1,
                4,
                width_ratios=(plot_matrix.shape[-2] - 1, 0.7, 1, 0.7),
                figsize=FigureSize("article").inches(),
                layout="constrained",
            )
            figures.append(fig)

            component_values = plot_matrix[:, :-1, i]
            component_heatmap = self._heatmap_with_hatching(comp_ax, component_values, components[:-1], interventions)

            total_values = plot_matrix[:, [-1], i]
            total_heatmap = self._heatmap_with_hatching(total_ax, total_values, ["total"], interventions, cmap="bwr")
            plt.setp(total_ax.get_yticklabels(), visible=False)

            self._configure_influence_colorbar(fig, component_heatmap, comp_cmap_ax, component_values, config.mode, 4)
            self._configure_influence_colorbar(fig, total_heatmap, total_cmap_ax, total_values, config.mode, 4)

            if config.plotname:
                # fig.suptitle(f"Causal effect on {config.plotname} trajectory, ", fontsize="medium")
                if config.output_dir:
                    config.output_dir.mkdir(parents=True, exist_ok=True)
                    fig.savefig(config.output_dir / f"{config.mode},{config.plotname}.png")

        return figures

    def network_effects(
        self,
        state_df: pd.DataFrame,
        run: RunSettings,
        config: NetworkEffectsConfig | None = None,
    ) -> tuple[Figure, go.Figure]:
        config = config or NetworkEffectsConfig()
        state_series = state_df[run.time].drop(labels=list(config.exclude_components), level="component",
                                               errors="ignore")
        tip_series = state_series > 0
        n_rows = len(config.combinations)

        # PRB single column: 3 3/8 in wide, text-sized (8 pt) labels, vector output.

        fig_width, _ = FigureSize("prb").inches()
        fig_height = 1.15 * n_rows + 0.45  # per-row height plus room for the shared legend

        fig, axes = plt.subplots(
            nrows=n_rows,
            ncols=2,
            sharey=True,
            figsize=(fig_width, fig_height),
            layout="constrained",
        )
        axes = np.atleast_2d(axes)
        y_top = 0.0

        for row_index, transition in enumerate(config.combinations):
            for col_index, strength in enumerate((run.baseline_strength, run.treated_strength)):
                ax = axes[row_index, col_index]
                M = transition_matrix(tip_series, transition, strength)
                p_dest, p_prot, p_always = M[0, 1], M[1, 0], M[1, 1]
                y_top = max(y_top, p_always + max(p_dest, p_prot))

                ax.bar([0, 1], [p_always] * 2, color="0.6", width=0.7, label="Independent")
                ax.bar(0, p_prot, bottom=p_always, color="tab:blue", width=0.7, label="Protective")
                ax.bar(1, p_dest, bottom=p_always, color="tab:red", width=0.7, label="Destabilizing")

                # Horizontal axis: the cause (intervened component).
                ax.set_xlim(-0.6, 1.6)
                ax.set_xticks([0, 1], labels=["stable", "tipped"])
                ax.set_xlabel(transition.intervention, labelpad=1)
                # Vertical axis: the component acted on (left column only, y is shared).
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                if col_index == 0:
                    ax.set_ylabel(rf"$P(\mathrm{{{transition.component}}}\ \mathrm{{tips}})$")

        axes[0, 0].set_ylim(0, 1.05 * y_top)  # y is shared
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, handlelength=1.2,
                   columnspacing=1.2, handletextpad=0.5)
        self._label_network_axes(axes)
        fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.06)

        sankey_strength = run.treated_strength if config.sankey_strength is None else config.sankey_strength
        sankey_fig = self.sankey(tip_series, config.sankey_transition, sankey_strength)
        if run.output_dir:
            run.output_dir.mkdir(parents=True, exist_ok=True)
            for ext in ("pdf", "png"):
                fig.savefig(run.output_dir / f"transfer_matrix,{run.plotname}.{ext}")
        if run.show:
            plt.show()
            sankey_fig.show()
        return fig, sankey_fig

    def sankey(self, tip_series: pd.Series, transition: NetworkTransition, strength: float) -> go.Figure:
        matrix = transition_matrix(tip_series, transition, strength)
        fig = go.Figure(
            go.Sankey(
                node=dict(
                    pad=30,
                    thickness=20,
                    label=[
                        f"{transition.component} stable when {transition.intervention} stable (Y_0=0)",
                        f"{transition.component} tips when {transition.intervention} stable (Y_0=1)",
                        f"{transition.component} stable when {transition.intervention} tips (Y_1=0)",
                        f"{transition.component} tips when {transition.intervention} tips (Y_1=1)",
                    ],
                ),
                link=dict(
                    source=[0, 0, 1, 1],
                    target=[2, 3, 2, 3],
                    value=[matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1]],
                ),
            )
        )
        fig.update_layout(title="Intervention transition structure", font_size=14)
        return fig

    def _heatmap_with_hatching(
        self,
        ax: Axes,
        values: np.ndarray,
        x_labels: Iterable[str],
        y_labels: Iterable[str],
        cmap: str = "seismic",
    ):
        x_labels = list(x_labels)
        y_labels = list(y_labels)
        finite = values[np.isfinite(values)]
        limit = np.nanmax(np.abs(finite)) + 0.05 if finite.size else 0.05
        colormap = matplotlib.colormaps.get_cmap(cmap).copy()
        colormap.set_bad(color="k")
        heatmap = ax.imshow(
            values,
            origin="upper",
            aspect="equal",
            cmap=colormap,
            interpolation="none",
            norm=colors.TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit),
        )
        hatch_nan_cells(ax, values)
        ax.set_xticks(range(len(x_labels)), labels=x_labels, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(y_labels)), labels=y_labels)
        return heatmap

    def _configure_influence_colorbar(
        self,
        fig: Figure,
        heatmap,
        cax: Axes,
        values: np.ndarray,
        mode: str,
        target_ticks: int,
    ) -> None:
        finite = values[np.isfinite(values)]
        if not finite.size:
            return

        value_min = float(np.nanmin(finite))
        value_max = float(np.nanmax(finite))
        cbar = fig.colorbar(heatmap, cax=cax)
        cbar.ax.set_ylim(value_min - 0.01, value_max + 0.01)
        ticks = calculate_clean_ticks(value_min, value_max, target_ticks)
        if mode.upper() == "PF":
            cbar.ax.set_yticks(ticks, labels=np.round(2 ** ticks, 2))
        else:
            cbar.ax.set_yticks(ticks, labels=np.round(ticks, 2))

    def _label_network_axes(self, axes: np.ndarray) -> None:
        cols = ["Pairwise effect", "Network effect"]
        for ax, col in zip(axes[0], cols):
            ax.annotate(
                col,
                xy=(0.5, 1),
                xytext=(0, 3),
                xycoords="axes fraction",
                textcoords="offset points",
                ha="center",
                va="baseline",
            )


def transition_matrix(tip_series: pd.Series, transition: NetworkTransition, strength: float) -> np.ndarray:
    component_series = tip_series.xs(
        (transition.intervention, transition.component, strength),
        level=["intervention", "component", "strength"],
    )
    no_treatment = component_series.xs(-1, level="state")
    treatment = component_series.xs(1, level="state")
    return np.array([
        [np.mean(~no_treatment & ~treatment), np.mean(~no_treatment & treatment)],
        [np.mean(no_treatment & ~treatment), np.mean(no_treatment & treatment)],
    ])


def plot_overshoot_inset(ax: Axes) -> None:
    AnalysisPlotter().plot_overshoot_inset(ax)


def state_plot(
    state_df: pd.DataFrame | pd.Series,
    run: RunSettings,
    cfg: StatePlotConfig | None = None,
) -> tuple[Figure, list[Axes]]:
    return AnalysisPlotter().state_plot(state_df, run, cfg)


def intervention_matrix(
    state_df: pd.DataFrame,
    run: RunSettings,
    cfg: InfluenceMatrixConfig | None = None,
) -> list[Figure]:
    """Plot the intervention matrix (see InfluenceMatrixConfig and AmocTiming for the options)."""
    cfg = cfg or InfluenceMatrixConfig()
    strength = run.baseline_strength
    excluded = list(cfg.exclude_components)
    state_df = (
        state_df
        .drop(labels=excluded, level="component", errors="ignore")
        .drop(labels=excluded, level="intervention", errors="ignore")
    )
    state_series = state_df[run.time].xs(strength, level="strength")
    if cfg.amoc_timing is not None:
        state_series = _with_amoc_timing_signal(state_series, cfg.amoc_timing, strength)
    components = state_series.index.get_level_values("component").unique()
    if "total" in components:
        components = components.drop("total").append(pd.Index(["total"]))
    interventions = state_series.index.get_level_values("intervention").unique()
    order = {component: i for i, component in enumerate(components)}
    interventions = pd.Index(sorted(interventions, key=lambda intervention: order.get(intervention, len(order))))

    result = extract_influences(state_series, interventions, components, mode=cfg.mode, max_panels=cfg.max_panels)

    figures = AnalysisPlotter().plot_influence_matrix(
        result.matrix,
        components,
        interventions,
        InfluenceMatrixPlotConfig(mode=cfg.mode, output_dir=run.output_dir, plotname=run.plotname),
    )
    if run.show:
        plt.show()
    return figures


def network_effects(
    state_df: pd.DataFrame,
    run: RunSettings,
    cfg: NetworkEffectsConfig | None = None,
) -> tuple[Figure, go.Figure]:
    return AnalysisPlotter().network_effects(state_df, run, cfg)


def sankey(
    tip_series: pd.Series,
    transition: NetworkTransition = NetworkTransition("WAIS", "AMOC"),
    strength: float = 1.0,
    show: bool = True,
) -> go.Figure:
    fig = AnalysisPlotter().sankey(tip_series, transition, strength)
    if show:
        fig.show()
    return fig


ANALYSES = ("state_plot", "intervention_matrix", "network_effects")


def run_analyses(
    state_df: pd.DataFrame,
    run: RunSettings,
    analyses: Iterable[str],
    state_plot_cfg: StatePlotConfig | None = None,
    influence_cfg: InfluenceMatrixConfig | None = None,
    network_cfg: NetworkEffectsConfig | None = None,
) -> dict[str, object]:
    """Run the selected analyses in the order given; returns {name: result}."""
    analyses = tuple(analyses)
    unknown = [name for name in analyses if name not in ANALYSES]
    if unknown:
        raise ValueError(f"Unknown analyses {unknown}; choose from {list(ANALYSES)}.")
    results: dict[str, object] = {}
    for name in analyses:
        if name == "state_plot":
            results[name] = state_plot(state_df, run, state_plot_cfg)
        elif name == "intervention_matrix":
            results[name] = intervention_matrix(state_df, run, influence_cfg)
        else:
            results[name] = network_effects(state_df, run, network_cfg)
    return results


def main() -> None:
    apply_paper_style()

    # ------------------------------------------------------------------ settings
    # Everything you may want to change for a run lives in this block.
    run = RunSettings(
        folder=Path(r"C:\Users\lukas\Documents\PhD\Paper 1\numerical_data\results\strengths\2026-11-26_1"),
        output_dir=Path(r"C:\Users\lukas\Documents\PhD\Paper 1\Paper\figures"),
        plotname="HL",
        time=50_000,
        show=True,
    )
    analyses = ("state_plot",)          # any of: "state_plot", "intervention_matrix", "network_effects"

    state_plot_cfg = StatePlotConfig(resample=ResampleConfig())     # resample=None: data is on a grid
    influence_cfg = InfluenceMatrixConfig(mode="ATE")
    network_cfg = NetworkEffectsConfig()

    amoc_timing_mode = None             # None, "fixed_cutoff" or "causal_completion" (intervention_matrix)
    amoc_timing_cutoff = 100_000        # only used by "fixed_cutoff"
    # --------------------------------------------------------------------------

    state_df = load_longform_df(run.folder / "dataframe.csv")
    # Using external forcings, t_conv means something different and gets used up here
    # state_df = state_df.xs("HL", level="t_conv")
    # OVERSHOOT_PROPERTIES.remove("t_conv")
    if amoc_timing_mode is not None:
        timing_df = load_longform_df(run.folder / "timing_dataframe.csv")
        # timing_df = timing_df.xs("HL", level="t_conv")
        influence_cfg = replace(influence_cfg, amoc_timing=AmocTiming(timing_df, amoc_timing_mode, amoc_timing_cutoff))

    run_analyses(state_df, run, analyses, state_plot_cfg, influence_cfg, network_cfg)


if __name__ == "__main__":
    main()
    # additional AMOC tipping by GIS occurs in 0.33 cases after 500a but in 0.57 at simulation end
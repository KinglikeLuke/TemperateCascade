# Add modules directory to path
import functools
import os
import sys
import re
import json
import glob
from pathlib import Path
from dataclasses import dataclass
sys.path.append('')
import multiprocessing as mp
# global imports
import numpy as np
import itertools
import datetime
from scipy.integrate import solve_ivp
from tqdm import tqdm
import pandas as pd
from pydoe import lhs

# private imports for earth system
from earth_sys.timing import individual_timescales
from earth_sys.build_earth import earth_network, intervene_in_network

from temp_input.overshoot_trajectory import (
    overshoot_trajectory,
    fit_parameters,
    load_projection_forcings,
)

COMPONENTS = ("GIS", "AMOC", "WAIS", "Amazonas", "REEF", "AWSI", "PERM", "WAM", "NINO")


#############################CONFIGURATION#######################################
@dataclass(frozen=True)
class RunSettings:
    """Everything chosen once per run and shared by all experiments.

    Fields:
        temperature_trajectory_kind: "forcing" (external projections) or "overshoot"
            (generated overshoot curves); selects which temperature-input pipeline runs.
        duration: simulation length in real years (the ODE is integrated over [0, duration]).
        n_steps: number of output steps; the time grid is linspace(0, duration, n_steps + 1).
        time_scale: if True, tipping time scales are calibrated per sample
            (individual_timescales); if False all tipping times are set to 1 year.
        long_save_name: base directory under which per-experiment result folders are created.
        limit_filename: JSON with the parameter ranges (limits_*, pf_*, *_time) used by the
            isolated-intervention logic and the ensemble sampler.
        input_file: CSV with the sampled ensemble, one row per LHC sample (all earth-system
            parameter columns).
        components: all tipping elements the model simulates (the network nodes); the
            do-intervened subset must come from here.
        n_workers: number of worker processes; None -> default_n_workers() (env vars / cores).
        chunksize: chunk size handed to pool.imap for the parallel task stream.
        startdate: date used in the result-folder name; None -> today's date.
        debugging_mode: if True, results are not saved and only one worker is used
            (worker processes cannot be stepped through in a debugger).
        profiler: if True, only the first line of the input file is run and no
            results are saved (for cProfile / line_profiler runs).
    """
    temperature_trajectory_kind: str = "forcing"      # "forcing" | "overshoot"
    duration: int = 50_000                            # simulation length in real years
    n_steps: int = 1_000                              # number of output steps
    time_scale: bool = True                           # incorporate tipping time scales
    long_save_name: Path = Path("../numerical_data/results")
    limit_filename: Path = Path("start_ensemble/limits.json")
    input_file: Path = Path("start_ensemble/sobol_prob.txt")
    components: tuple[str, ...] = COMPONENTS          # all tipping elements the model simulates
    n_workers: int | None = None                      # None -> default_n_workers()
    chunksize: int = 4
    startdate: str | None = None                      # None -> today's date
    debugging_mode: bool = False
    profiler: bool = False

    def __post_init__(self):
        if self.temperature_trajectory_kind not in {"forcing", "overshoot"}:
            raise ValueError(
                "temperature_trajectory_kind must be 'forcing' or 'overshoot', "
                f"not '{self.temperature_trajectory_kind}'."
            )


@dataclass(frozen=True)
class OvershootConfig:
    """Sampling of overshoot temperature trajectories.

    T_lim / T_peak / t_conv are *ranges*; each mode uses them differently:
      - grid:   arange(lo, hi + step/2, step) per axis
      - random: lo + x*(hi - lo), rounded to `*_decimals`
      - flat:   T_0 = T_lim = T_peak over the T_lim range (step T_lim_step), t_conv = 0

    Fields:
        overshoot_mode: "flat", "random" or "grid" (which sampling strategy to use).
        T_0: initial temperature; the constant offset of every trajectory (and the value
            used for non-flat scenarios).
        T_lim: range of long-term warming limits (degrees C).
        T_peak: range of peak warming (degrees C).
        t_conv: range of convergence times (years).
        n_overshoots: number of trajectories sampled in "random" mode.
        T_lim_step / T_peak_step / t_conv_step: grid spacing per axis in "grid" mode.
        T_lim_decimals / T_peak_decimals / t_conv_decimals: rounding of the sampled values
            in "random" mode (T_lim is rounded to integers for plotting in the T_lim plane).
        seed: RNG seed for the Latin-hypercube sampler; None -> unseeded (as before).
    """
    overshoot_mode: str = "random"                    # "flat" | "random" | "grid"
    T_0: float = 1.0                                  # initial temperature
    T_lim: tuple[float, float] = (0.0, 2.0)
    T_peak: tuple[float, float] = (2.0, 6.0)
    t_conv: tuple[float, float] = (100.0, 1000.0)
    n_overshoots: int = 450
    T_lim_step: float = 0.5
    T_peak_step: float = 0.5
    t_conv_step: float = 100.0
    T_lim_decimals: int = 0
    T_peak_decimals: int = 2
    t_conv_decimals: int = 0
    seed: int | None = None

    def __post_init__(self):
        if self.overshoot_mode not in {"flat", "random", "grid"}:
            raise ValueError(
                f"overshoot_mode must be 'flat', 'random' or 'grid', not '{self.overshoot_mode}'."
            )


@dataclass(frozen=True)
class ForcingConfig:
    """Loading of external temperature projections (forcing mode).

    Fields:
        projection_path: a projection table file or a directory of tables (csv/txt/tsv/dat).
        time_column: name of the time column; None -> inferred from the header.
        temperature_column: temperature column(s); "*" -> every non-time column.
        time_zero: reference year subtracted from the time axis; None -> the first time value.
        extrapolation: how the forcing behaves beyond the table: "edge" holds the last value,
            "linear" continues with the boundary slope.
    """
    projection_path: Path = Path("temp_input/trajectories")
    time_column: str | None = "timebounds"
    temperature_column: str | None = "*"
    time_zero: float | None = 2020.0
    extrapolation: str = "edge"

    def __post_init__(self):
        if self.extrapolation not in {"edge", "linear"}:
            raise ValueError(f"extrapolation must be 'edge' or 'linear', not '{self.extrapolation}'.")


@dataclass(frozen=True)
class SimulationConfig:
    """Numerical settings + experiment definitions (what model_strengths / model_interventions vary).

    Fields:
        solver_method: scipy solve_ivp method used for the network integration.
        initial_state: starting state of every element (-1 = stable, +1 = tipped).
        saved_times: time columns kept in dataframe.csv; None -> (1000, run.duration), as before.
        kk0 / kk1 / kk2: optional coupling switches passed through to earth_network.
        strengths: coupling strengths; model_strengths sweeps over them, model_interventions
            uses them as the connection strength of each intervention.
        interventions: elements that are do-intervened (must be a subset of run.components).
        intervention_states: states to clamp the intervened element to (-1 stable, +1 tipped).
        isolated_interventions: if True, each intervention is run in isolation, i.e. only its
            outgoing links keep their sampled strength and every other link is neutralised.
    """
    solver_method: str = "LSODA"
    initial_state: float = -1.0
    saved_times: tuple[int, ...] | None = None        # None -> (1000, run.duration), as before
    kk0: int = 1
    kk1: int = 1
    kk2: int = 1
    strengths: tuple[float, ...] = (1.0,)              # coupling strengths
    interventions: tuple[str, ...] = COMPONENTS   # do-intervened subset of run.components
    intervention_states: tuple[int, ...] = (-1, 1)
    isolated_interventions: bool = False


#############################TEMPERATURE INPUT#######################################
@dataclass(frozen=True)
class OvershootForcing:
    """Picklable overshoot trajectory (a lambda can't be sent to worker processes)."""
    T_0: float
    mu_0: float
    mu_1: float
    T_lim: float
    R: float

    def __call__(self, t):
        return overshoot_trajectory(t, self.T_0, self.T_lim, self.R, self.mu_0, self.mu_1)


def forcing_function(T_0, mu_0, mu_1, T_lim, R):
    """Returns the overshoot trajectory for given parameters as a function of t"""
    return OvershootForcing(T_0, mu_0, mu_1, T_lim, R)


def _axis(range_: tuple[float, float], step: float) -> np.ndarray:
    """Grid axis: arange(lo, hi + step/2, step) reproduces the original hardcoded grids."""
    lo, hi = range_
    return np.arange(lo, hi + step / 2, step)


def _sample(range_: tuple[float, float], x: np.ndarray) -> np.ndarray:
    """Map a unit-cube sample onto the range: lo + x*(hi - lo)."""
    lo, hi = range_
    return lo + x * (hi - lo)


def prepare_overshoots(cfg: OvershootConfig):
    """
    Prepares parameters for the overshoots.
    Args:
        cfg: OvershootConfig; overshoot_mode is "flat", "random" or "grid"

    Returns:
        T_0s, T_lims, T_peaks, t_convs
    """
    if cfg.overshoot_mode == "flat":
        # Constant-temperature scenarios: T_0 = T_lim = T_peak over the T_lim range, t_conv = 0.
        T_lims = _axis(cfg.T_lim, cfg.T_lim_step)
        T_peaks = T_lims.copy()
        T_0s = T_lims.copy()
        t_convs = np.zeros_like(T_lims)
    elif cfg.overshoot_mode == "random":
        n_overshoots = cfg.n_overshoots
        lhc_distr = np.array(lhs(3, samples=n_overshoots, seed=cfg.seed))
        T_peaks = np.round(_sample(cfg.T_peak, lhc_distr[:, 0]), cfg.T_peak_decimals)
        # decimals=0 for plotting in the T_lim plane
        T_lims = np.round(_sample(cfg.T_lim, lhc_distr[:, 1]), cfg.T_lim_decimals)
        t_convs = np.round(_sample(cfg.t_conv, lhc_distr[:, 2]), cfg.t_conv_decimals)
        T_0s = np.full_like(T_peaks, cfg.T_0)  # Use T_0 for non-flat scenarios
    elif cfg.overshoot_mode == "grid":
        T_peaks_grid = _axis(cfg.T_peak, cfg.T_peak_step)
        T_lims_grid = _axis(cfg.T_lim, cfg.T_lim_step)
        t_convs_grid = _axis(cfg.t_conv, cfg.t_conv_step)
        T_peaks_mesh, T_lims_mesh, t_convs_mesh = np.meshgrid(T_peaks_grid, T_lims_grid, t_convs_grid, indexing='ij')
        T_peaks = T_peaks_mesh.flatten()
        T_lims = T_lims_mesh.flatten()
        t_convs = t_convs_mesh.flatten()
        T_0s = np.full_like(T_peaks, cfg.T_0)  # Use T_0 for non-flat scenarios
    else:
        raise ValueError(f"Invalid mode '{cfg.overshoot_mode}'. Must be 'flat', 'random' or 'grid'.")
    return T_0s, T_lims, T_peaks, t_convs


def prepare_overshoot_inputs(cfg: OvershootConfig):
    T_0s, T_lims, T_peaks, t_convs = prepare_overshoots(cfg)
    temperature_inputs = []
    for T_0_iter, T_peak, T_lim, t_conv in zip(T_0s, T_peaks, T_lims, t_convs):
        try:
            R, mu_0, mu_1 = fit_parameters(T_0_iter, T_peak, T_lim, t_conv)
        except RuntimeError as error:
            print(f"{error}: Parameters T_0:{T_0_iter}, T_peak:{T_peak}, T_lim:{T_lim}, t_conv:{t_conv}")
            continue
        temperature_inputs.append({
            "T_peak": T_peak,
            "T_lim": T_lim,
            "t_conv": t_conv,
            "forcing": forcing_function(T_0_iter, mu_0, mu_1, T_lim, R),
        })
    return temperature_inputs


def prepare_projection_inputs(cfg: ForcingConfig):
    paths = projection_paths(cfg)
    temperature_inputs = []
    for path in paths:
        projections = load_projection_forcings(
            path,
            time_column=cfg.time_column,
            temperature_columns=cfg.temperature_column,
            time_zero=cfg.time_zero,
            extrapolation=cfg.extrapolation,
        )
        for projection in projections:
            temperature_inputs.append({
                "T_peak": projection["T_peak"],
                "T_lim": projection["T_lim"],
                "t_conv": os.path.splitext(os.path.basename(path))[0][-2:], # t_conv is always 2500, so we put the new info here
                "forcing": projection["forcing"],
            })
    return temperature_inputs


def projection_paths(cfg: ForcingConfig):
    path = cfg.projection_path
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        paths = []
        for pattern in ("*.csv", "*.txt", "*.tsv", "*.dat"):
            paths.extend(glob.glob(os.path.join(path, pattern)))
        if paths:
            return sorted(paths)
    raise FileNotFoundError(
        f"No forcing projection files found at '{path}'. Set ForcingConfig.projection_path "
        "to a file or a directory containing csv/txt/tsv/dat projections."
    )


def prepare_temperature_inputs(run: RunSettings, overshoot_cfg: OvershootConfig | None = None,
                               forcing_cfg: ForcingConfig | None = None):
    if run.temperature_trajectory_kind == "overshoot":
        return prepare_overshoot_inputs(overshoot_cfg or OvershootConfig())
    if run.temperature_trajectory_kind == "forcing":
        return prepare_projection_inputs(forcing_cfg or ForcingConfig())
    raise ValueError(
        "temperature_trajectory_kind must be 'overshoot' or 'forcing', "
        f"not '{run.temperature_trajectory_kind}'."
    )


#############################EXPERIMENT DEFINITIONS#######################################
@dataclass(frozen=True)
class SimulationCase:
    index_values: tuple
    strength: float = 1.0
    intervention: str | None = None
    intervention_state: float | None = None
    isolated_intervention: bool = False


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    case_index_names: tuple[str, ...]
    cases: tuple[SimulationCase, ...]

    @property
    def index_names(self):
        return ["lhc", "T_peak", "T_lim", "t_conv", *self.case_index_names, "component"]


def model_strengths(run, overshoot_cfg=None, forcing_cfg=None, simulation_cfg=None):
    """Sweep the coupling strength (default 0 and 1, as before)."""
    overshoot_cfg = overshoot_cfg or OvershootConfig(overshoot_mode="grid")
    simulation_cfg = simulation_cfg or SimulationConfig(strengths=(0.0, 1.0))
    strength_cases = tuple(
        SimulationCase(index_values=(strength,), strength=strength)
        for strength in simulation_cfg.strengths
    )
    run_model_experiment(
        ExperimentSpec(
            name="strengths",
            case_index_names=("strength",),
            cases=strength_cases,
        ),
        run, overshoot_cfg, forcing_cfg, simulation_cfg,
    )


def model_interventions(run, overshoot_cfg=None, forcing_cfg=None, simulation_cfg=None, experiment_name="interventions"):
    """
    Performs do-interventions on the network with every tipping element,
    once tipped, once untipped, and once at the threshold.
    """
    overshoot_cfg = overshoot_cfg or OvershootConfig(overshoot_mode="random")
    simulation_cfg = simulation_cfg or SimulationConfig()
    unknown = [c for c in simulation_cfg.interventions if c not in run.components]
    if unknown:
        raise ValueError(f"interventions {unknown} are not among the simulated components {run.components}.")
    intervention_cases = tuple(
        SimulationCase(
            index_values=(element, state, strength),
            strength=strength,
            intervention=element,
            intervention_state=state,
            isolated_intervention=simulation_cfg.isolated_interventions,
        )
        for element, state, strength in itertools.product(
            simulation_cfg.interventions, simulation_cfg.intervention_states, simulation_cfg.strengths
        )
    )
    run_model_experiment(
        ExperimentSpec(
            name=experiment_name,
            case_index_names=("intervention", "state", "strength"),
            cases=intervention_cases,
        ),
        run, overshoot_cfg, forcing_cfg, simulation_cfg,
    )


#############################MAIN LOOP#######################################
def default_n_workers():
    """N_WORKERS env var > SLURM allocation > local cores minus one."""
    return (
        int(os.environ.get("N_WORKERS", 0))
        or int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
        or max(1, (os.cpu_count() or 2) - 1)
    )


def load_input_file(run: RunSettings) -> pd.DataFrame:
    return pd.read_csv(run.input_file, delimiter=",")


def load_limits(run: RunSettings) -> dict:
    with open(run.limit_filename, "r") as file:
        return json.load(file)


def _iter_tasks(spec: ExperimentSpec, run: RunSettings, overshoot_cfg: OvershootConfig,
                forcing_cfg: ForcingConfig, simulation_cfg: SimulationConfig,
                temperature_inputs, input_file, limits):
    """Yields one task per (LHC sample, trajectory, case), in the original order."""
    for lhc_index, sys_var in enumerate(input_file.iterrows()):
        base_earth_params = prepare_earth_params(sys_var, run)
        if overshoot_cfg.overshoot_mode == "random":
            temperature_inputs = prepare_temperature_inputs(run, overshoot_cfg, forcing_cfg)
        for temperature_input, case in itertools.product(temperature_inputs, spec.cases):
            yield lhc_index, base_earth_params, temperature_input, case, limits, run, simulation_cfg


def _run_case_task(task):
    """Runs in a worker process: one simulation, returns its result dicts."""
    lhc_index, base_earth_params, temperature_input, case, limits, run, simulation_cfg = task
    state_output, timing_output = {}, {}
    run_single_case(lhc_index, temperature_input, case, base_earth_params, state_output, timing_output,
                    limits, run, simulation_cfg)
    return lhc_index, state_output, timing_output


def run_model_experiment(spec: ExperimentSpec, run: RunSettings, overshoot_cfg: OvershootConfig | None = None,
                         forcing_cfg: ForcingConfig | None = None, simulation_cfg: SimulationConfig | None = None,
                         n_workers: int | None = None, chunksize: int | None = None):
    overshoot_cfg = overshoot_cfg or OvershootConfig()
    forcing_cfg = forcing_cfg or ForcingConfig()
    simulation_cfg = simulation_cfg or SimulationConfig()
    n_workers = n_workers or run.n_workers or default_n_workers()
    chunksize = chunksize or run.chunksize
    if run.debugging_mode or run.profiler:
        n_workers = 1  # worker processes can't be stepped through or profiled

    input_file = load_input_file(run)
    if run.profiler:
        input_file = input_file.head(1)  # profile a single input line only
    limits = load_limits(run)
    folder = prepare_folder(spec.name, run, forcing_cfg)
    tipping_df, timing_df = empty_result_frames(spec.index_names)
    temperature_inputs = prepare_temperature_inputs(run, overshoot_cfg, forcing_cfg)
    tasks = _iter_tasks(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg, temperature_inputs, input_file, limits)

    state_output, timing_output = {}, {}
    current_lhc = None
    progress = tqdm(total=input_file.shape[0])

    def flush():
        """Fold the finished LHC sample into the dataframes (same as the old per-sample step)."""
        nonlocal tipping_df, timing_df, state_output, timing_output
        tipping_df = state_results_to_df(state_output, tipping_df, run, simulation_cfg)
        timing_df = timing_results_to_df(timing_output, timing_df)
        state_output, timing_output = {}, {}
        if current_lhc % 1000 == 0:
            save_progress(folder, tipping_df, timing_df, run)
        progress.update(1)

    def consume(results):
        nonlocal current_lhc
        for lhc_index, state_part, timing_part in results:
            if current_lhc is not None and lhc_index != current_lhc:
                flush()
            current_lhc = lhc_index
            state_output.update(state_part)
            timing_output.update(timing_part)

    if n_workers > 1:
        with mp.Pool(n_workers) as pool:
            # imap is ordered, so rows come back exactly as in the serial version
            consume(pool.imap(_run_case_task, tasks, chunksize=chunksize))
    else:
        consume(map(_run_case_task, tasks))

    if current_lhc is not None:
        flush()
    progress.close()
    save_progress(folder, tipping_df, timing_df, run)
    if not (run.debugging_mode or run.profiler):
        input_file.to_csv(f"{folder}/tipping_properties.csv")
    print("Finish")


def empty_result_frames(index_names):
    index = pd.MultiIndex.from_arrays([[] for _ in index_names], names=index_names)
    return pd.DataFrame({}, index=index), pd.DataFrame({}, index=index)


def run_single_case(
    lhc_index,
    temperature_input,
    case: SimulationCase,
    base_earth_params,
    state_output,
    timing_output,
    limits,
    run: RunSettings,
    simulation_cfg: SimulationConfig,
):
    forcing = temperature_input["forcing"]
    earth_params = earth_params_for_case(base_earth_params, case, limits)
    net, node_dict = earth_network(earth_params, forcing, case.strength,
                                   simulation_cfg.kk0, simulation_cfg.kk1, simulation_cfg.kk2)
    initial_state = simulation_cfg.initial_state * np.ones(len(net.nodes))

    if case.intervention is not None:
        net, initial_state = intervene_in_network(net, case.intervention, case.intervention_state, node_dict)

    state_results, tip_times = simulate_network(net, initial_state, run, simulation_cfg)
    if np.any(np.isnan(state_results)):
        raise RuntimeError("NaN in solution")

    base_index = temperature_case_index(lhc_index, temperature_input, case)
    record_case_results(base_index, node_dict, state_results, tip_times, state_output, timing_output)


def earth_params_for_case(base_earth_params, case: SimulationCase, limits: dict):
    earth_params = base_earth_params.copy()
    if case.isolated_intervention:
        # Isolated interaction: probability factors are neutral except outgoing links from the intervention.
        for key in limits.keys():
            if key.startswith("pf_") and not key.startswith(f"pf_{case.intervention}_"):
                earth_params[key] = 1
    return earth_params


def temperature_case_index(lhc_index, temperature_input, case: SimulationCase):
    return (
        lhc_index,
        *[t_p[1] for t_p in temperature_input.items() if t_p[0] != "forcing"],
        *case.index_values,
    )


def record_case_results(base_index, node_dict, state_results, tip_times, state_output, timing_output):
    for component_index, component in enumerate(node_dict.keys()):
        result_index = (*base_index, component)
        state_output[result_index] = state_results[component_index]
        timing_output[result_index] = tip_times[component_index]
    state_output[(*base_index, "total")] = state_results[-1]


def save_progress(folder, tipping_df, timing_df, run: RunSettings):
    if run.debugging_mode or run.profiler:
        return
    if not os.path.isdir(folder):
        os.makedirs(folder)
    tipping_df.to_csv(f"{folder}/dataframe.csv")
    timing_df.to_csv(f"{folder}/timing_dataframe.csv")


def simulate_network(net, initial_state, run: RunSettings, simulation_cfg: SimulationConfig):
    # t_end given in years; also possible to use equilibrate method
    t_end = run.duration  # simulation length in "real" years
    t_span = (0, t_end)
    t_eval = np.linspace(*t_span, run.n_steps + 1)
    # global TODO: arguments of f and jac have been swapped
    solution = solve_ivp(net.f, t_span, initial_state, t_eval=t_eval, jac=net.jac, method=simulation_cfg.solver_method,
                         events=[lambda t, x, i=i: x[i] for i in range(len(net.nodes))])
    sol = solution.y.T  # solve_ivp transposes everything
    # Big Savefile - around 100 MB. Too large for a csv, a pkl will make much less hassle
    tip_times = [t_event[0] if len(t_event) > 0 else np.nan for t_event in solution.t_events]
    # tip_nino = [y_event[-1][0] if len(y_event)>0 else np.nan for y_event in solution.y_events]
    # dont use the total tipped anyway
    total_tipped = np.zeros(sol.shape[0])#np.array([net.get_number_tipped(timeseries) for timeseries in sol])
    state_results = np.concatenate((sol, total_tipped[:, np.newaxis]), axis=1).T
    return state_results, tip_times


def prepare_earth_params(sys_var, run: RunSettings):
    earth_params_raw = sys_var[1].to_dict()

    # Time scale
    if run.time_scale:
        # function call for absolute timing and time conversion
        earth_params = individual_timescales(earth_params_raw)
    else:
        # no time scales included
        earth_params = earth_params_raw
        earth_params["GIS_time"], earth_params["Amazonas_time"], earth_params["NINO_time"], earth_params["AMOC_time"], \
            earth_params["WAIS_time"] = 1.0, 1.0, 1.0, 1.0, 1.0
    return earth_params


def prepare_folder(experiment_name, run: RunSettings, forcing_cfg: ForcingConfig | None = None):
    """
    Create the name of a new folder listing the date and the progressive index of the experiment
    Args:
        experiment_name:
        run:
        forcing_cfg:

    Returns:

    """
    startdate = run.startdate or str(datetime.datetime.now().date())
    folder = f"{run.long_save_name}/{experiment_name}/{startdate}_1"
    if run.temperature_trajectory_kind == "forcing":
        forcing_cfg = forcing_cfg or ForcingConfig()
        folder = f"{run.long_save_name}/{experiment_name}/{startdate}_{Path(forcing_cfg.projection_path).stem}_1"
    while os.path.isdir(f"{folder}"):
        match = re.search(r"_(\d+)$", folder)
        pos = match.span()
        new_suffix = int(match.group(1)) + 1
        folder = folder[:pos[0]] + "_" + str(new_suffix)
    return folder


def timing_results_to_df(timing_output, timing_df):
    new_timing_df = pd.DataFrame.from_dict(
        timing_output,
        orient="index",
        columns=["values"]
    ).dropna()
    new_timing_df.index = pd.MultiIndex.from_tuples(
        new_timing_df.index,
        names=timing_df.index.names
    )
    timing_df = pd.concat([timing_df, new_timing_df])
    return timing_df


def state_results_to_df(state_output, tipping_df, run: RunSettings, simulation_cfg: SimulationConfig):
    saved_times = simulation_cfg.saved_times or (1000, run.duration)
    new_tipping_df = pd.DataFrame.from_dict(
        state_output,
        orient="index",
        columns=np.linspace(0, run.duration, run.n_steps + 1)
    )
    new_tipping_df = new_tipping_df[list(saved_times)]
    new_tipping_df.index = pd.MultiIndex.from_tuples(
        new_tipping_df.index,
        names=tipping_df.index.names
    )
    tipping_df = pd.concat([tipping_df, new_tipping_df])
    return tipping_df


def main():
    run = RunSettings(
        temperature_trajectory_kind="forcing",
        duration=50_000,
        n_steps=1_000,
        time_scale=True,
        long_save_name=Path("../numerical_data/results"),
        limit_filename=Path("start_ensemble/limits.json"),
        input_file=Path("start_ensemble/sobol_prob.txt"),
        n_workers=None,
        chunksize=4,
        startdate=None,
        debugging_mode=sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None,
        profiler=True#"--profiler" in sys.argv,
    )
    overshoot_cfg = OvershootConfig(overshoot_mode="random")
    forcing_cfg = ForcingConfig()
    simulation_cfg = SimulationConfig()
    model_interventions(run, overshoot_cfg, forcing_cfg, simulation_cfg,experiment_name="sobol")



if __name__ == "__main__":
    main()

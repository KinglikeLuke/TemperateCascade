import copy
import argparse
import json
import sys
from pathlib import Path
from typing import Any

# global imports
import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd
from sympy import false

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = SCRIPT_DIR / "interaction_calibration.csv"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from temp_input.overshoot_trajectory import fit_parameters, overshoot_trajectory
from pydoe import lhs
import tqdm

# PyCascades imports
from core.coupling import linear_coupling, cusp_derivative_coupling
from core.tipping_element import t_cusp, state_intervention, derivative_intervention, tipping_element
from core.tipping_network import tipping_network
from earth_sys.functions_earth_system_no_enso import global_functions
from earth_sys.timing import individual_timescales
from earth_sys.build_earth import earth_elements
# TODO ask llm to makes this less ass
from start_ensemble.latin_probability_distribution import update_limits
update_limits()

input_file = pd.read_csv(ROOT_DIR / "start_ensemble" / "latin_prob_calibration.txt", delimiter=",")
limit_filename = ROOT_DIR / "start_ensemble" / "limits.json"
with open(limit_filename, "r") as file:
    LIMITS = json.load(file)

def hyperbolic_fct(x, a, b, c):
    return a/(x+b) + c

def linear_fct(x, a):
    return a*x + 1

def sa(f):
    """
    Switch arguments to account for solve_ivp vs odeint sensibilities
    
    :param f: Description
    """
    return lambda t, y : f(y, t)

def intervention_effect(cause:t_cusp, effect:tipping_element, coupling_strength, derivative):
    intervention_net = tipping_network()
    intervention_net.add_element(effect)
    if derivative:
        intervention_cause = copy.deepcopy(cause)
        intervention_cause.c.set_x(intervention_cause.c.get_x1()*2 if intervention_cause.c.get_x1()
                                   else intervention_cause.c.get_x2()*1.5)
        # intervention_cause = derivative_intervention(**cause.get_par())
    else:
        intervention_cause = state_intervention()
    intervention_net.add_element(intervention_cause)
    # implementation
    if derivative:
        intervention_net.add_coupling(1, 0, cusp_derivative_coupling(strength=coupling_strength))
    else:
        intervention_net.add_coupling(1, 0, linear_coupling(strength=coupling_strength))

    intervention_state = [-1, -1] if derivative else [-1, 1]
    t = (0, 10000)

    def threshold_event(t, y):
        return y[0]
    threshold_event.terminal = True
    threshold_event.direction = 1

    # idk if the equation is actually stiff, but lsoda with jac is an order of magnitude faster than solve_ivp
    intervention_sol = solve_ivp(intervention_net.f, t, intervention_state, jac=intervention_net.jac, method='LSODA', events=threshold_event)
    tip_intervention = len(intervention_sol.t_events[0]) > 0 # if the effect ever tipped, it gets registered
    # P(A') = P(B|A') + P(A and not B) 
    # This produces a fun correlation: because B tips faster than A, there is the correlation A tipped first -> B probably won't tip
    # at all (because we rolled a high/low threshold for B/A). Sort of an inverse inference about GMT (A tips first -> GMT lower than B threshold)
    return tip_intervention

def average_treatment_effect(effect:tipping_element, coupling_strength):
    """
    Increasingly dubious interpretation of PF: PF=(1+ATE)/P(B)
    
    :param effect: Description
    :type effect: tipping_element
    :param copuling_strength: Description
    """
    intervention_net = tipping_network()
    intervention_net.add_element(effect)
    intervention_net.add_element(state_intervention())
    intervention_net.add_coupling(1, 0, linear_coupling(strength=coupling_strength, x_0=-1))
    t = np.linspace(0, 1e5, 2)
    treatment_sol = solve_ivp(sa(intervention_net.f), t, [-1, 1], jac=sa(intervention_net.jac), method='LSODA')
    control_sol = solve_ivp(sa(intervention_net.f), t, [-1, -1], jac=sa(intervention_net.jac), method='LSODA')
    ate = np.int16(intervention_net.get_tip_states(treatment_sol.y[:,-1])[0]) - np.int16(intervention_net.get_tip_states(control_sol.y[:,-1])[0])
    return ate

def free_run(cause, effect, coupling_strength):
    """
    Does the effect tip in a free run at this temperature? This is supposed to be P(B), but dubious, notably because P(B) depends on P(B|A'), so it cannot be a
    real norm.
    Consider a tipping element connected to another that tip at a comparable temperature. Then the pf decreases for stronger coupling at temperatures that sometimes allow 
    tipping of both elements, because the marginal probability increases, while the treatment probability is capped by one before it is guaranteed that B tips in a free
    simulation. This is a fundamental incompatibility between linear couplings and PF and also an enormous weakness of PF in themselves because of their very counter-
    intuitive behavior

    
    :param cause: Description
    :param effect: Description
    :param coupling_strength: Description
    """
    base_net = tipping_network()
    base_net.add_element(effect)
    if coupling_strength:
        base_net.add_element(cause)
        base_net.add_coupling(1, 0, linear_coupling(strength=coupling_strength, x_0=-1))

    t = (0, 50000) # maybe because this was 500k instead of 50k, this produced different results? Would be bad

    base_state = [-1, -1] if coupling_strength else [-1]
    base_sol = solve_ivp(base_net.f, t, base_state, jac = base_net.jac, method='LSODA', events=lambda t, x: x[0]) # idk if the equation is actually stiff
    tip_effect = len(base_sol.t_events[0]) > 0 # solve_ivp returns variable x time, unlike odeint which returns time x variable
    return tip_effect

def force_strict_mono(array):
    """Marks all not strictly monotonically increasing elements in an array. Always keeps the first one. Does therefore tend to a long left tail 

    Args:
        array (_type_): _description_

    Returns:
        _type_: _description_
    """
    monotonic = np.ones(array.shape, dtype = bool)
    prev = -np.inf
    for i in range(len(array)):
        if array[i] <= prev:
            monotonic[i] = False
        else:
            prev = array[i]
    return monotonic

def calibrate_interaction(cause:str, effect:str, derivative:bool, n_interaction_strengths:int=101):
    limit = LIMITS[f"pf_{cause}_to_{effect}"]
    interaction_limit = [0, 1]
    pf = []
    total_isolated_tips = 0
    if limit[0] < 1:
        interaction_limit = [0, -1]
    interaction_facs: list = [np.linspace(*interaction_limit, n_interaction_strengths)]
    if limit[0] < 1 < limit[1]:
        # if I have to scan both directions I go first toward -1, then toward 1. To break in both directions I need list
        interaction_facs.append(-interaction_facs[0][1:])

    temperatures = []
    T_0 = 1
    lhc_distr = np.array(lhs(3, samples=50))
    T_peaks = np.round(4 * lhc_distr[:, 0] + 2, 2)
    T_lims = np.round(2 * lhc_distr[:, 1], 2)
    t_convs = np.round(900 * lhc_distr[:, 2] + 100, 0)
    for T_peak, T_lim, t_conv in zip(T_peaks, T_lims, t_convs):
        R, mu_0, mu_1 = fit_parameters(T_0, T_peak, T_lim, t_conv)
        # fun little lambda behavior again
        temperatures.append(lambda t, tlim = T_lim, r=R, mu0=mu_0, mu1=mu_1: overshoot_trajectory(t, T_0, tlim, r, mu0, mu1))

    for params in new_params.iterrows():
        earth_params = params[1].to_dict()
        for temperature in temperatures:
            cause_element, effect_element = initialize_elements(cause, effect, temperature, earth_params)
            tip_isolated = intervention_effect(cause_element, effect_element, 0, derivative)
            total_isolated_tips += tip_isolated

    for n_run in range(len(interaction_facs)): # towards 0 and towards +inf runs
        for j, interaction_fac in enumerate(tqdm.tqdm(interaction_facs[n_run])):
            n_intervention = 0
            for params in new_params.iterrows():
                earth_params = params[1].to_dict()
                for temperature in temperatures:
                    cause_element, effect_element = initialize_elements(cause, effect, temperature, earth_params)
                    interaction_strength = interaction_fac / earth_params[f"{effect}_time"]
                    if derivative:
                        interaction_strength *= earth_params[f"{cause}_time"]
                    tip_intervention = intervention_effect(cause_element, effect_element, interaction_strength, derivative)
                    n_intervention += tip_intervention
            new_pf = n_intervention/total_isolated_tips
            pf.append(new_pf)
            if new_pf > limit[1] or new_pf < limit[0] or np.isclose(n_intervention/(len(temperatures)*new_params.shape[0]), 1, 0.05):
                interaction_facs[n_run] = interaction_facs[n_run][:j+1]
                break
    # put results back in the right order
    interaction_facs = np.concatenate(interaction_facs)
    pf = np.array(pf)[np.argsort(interaction_facs)]
    interaction_facs = np.sort(interaction_facs)
    strictly_monotonic = force_strict_mono(pf)
    df = pd.DataFrame({"pf": pf[strictly_monotonic], "interaction_fac": interaction_facs[strictly_monotonic]})
    return df, f"{cause}_to_{effect}"


def initialize_elements(cause: str, effect: str, temperature, earth_params) -> tuple[t_cusp, t_cusp]:
    net, node_dict, nodes = earth_elements(earth_params, temperature)
    cause_element = nodes[cause]
    effect_element = nodes[effect]
    return cause_element, effect_element


def interaction_pairs_from_limits():
    pairs = []
    for key in LIMITS.keys():
        if key.startswith("pf_"):
            # Extract cause and effect from "pf_cause_to_effect"
            parts = key[3:].split("_to_")
            if len(parts) == 2:
                cause, effect = parts
                derivative = (cause in ["WAIS", "GIS"] and effect == "AMOC")
                pairs.append([cause, effect, derivative])
    return pairs


def pair_name(pair):
    return f"{pair[0]}_to_{pair[1]}"


def parse_args(available_pairs):
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate interaction strengths. By default all interactions are "
            "recalibrated. When selectors are provided, only matching "
            "interactions are recalibrated and merged into interaction_calibration.csv."
        )
    )
    parser.add_argument(
        "selectors",
        nargs="*",
        help=(
            "Interaction names such as WAIS_to_GIS, or element names such as GIS "
            "to recalibrate every interaction involving that element."
        ),
    )
    parser.add_argument(
        "--interaction",
        "--component",
        "--element",
        dest="interactions",
        action="append",
        default=[],
        help=(
            "Interaction/component to recalibrate, for example WAIS_to_GIS. "
            "Element names are also accepted and select every touching interaction."
        ),
    )
    parser.add_argument(
        "--cause",
        action="append",
        default=[],
        help="Recalibrate interactions with this cause element.",
    )
    parser.add_argument(
        "--effect",
        action="append",
        default=[],
        help="Recalibrate interactions with this effect element.",
    )
    parser.add_argument(
        "--list-interactions",
        action="store_true",
        help="Print selectable interactions and exit.",
    )
    parser.add_argument(
        "--n-interaction-strengths",
        type=int,
        default=101,
        help="Number of interaction strengths to scan for each calibration.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CALIBRATION_FILE,
        help="Calibration CSV to update.",
    )
    args = parser.parse_args()

    if args.list_interactions:
        for pair in available_pairs:
            print(pair_name(pair))
        raise SystemExit(0)

    return args


def select_pairs(available_pairs, args):
    if not (args.selectors or args.interactions or args.cause or args.effect):
        return available_pairs, False

    selected_names = set()
    names = {pair_name(pair): pair for pair in available_pairs}
    elements = {element for pair in available_pairs for element in pair[:2]}

    for selector in args.selectors + args.interactions:
        if selector in names:
            selected_names.add(selector)
        elif selector in elements:
            selected_names.update(
                pair_name(pair)
                for pair in available_pairs
                if selector in pair[:2]
            )
        else:
            raise ValueError(
                f"Unknown interaction or element '{selector}'. "
                "Use --list-interactions to see valid interaction names."
            )

    if args.cause:
        causes = set(args.cause)
        unknown = causes - elements
        if unknown:
            raise ValueError(f"Unknown cause element(s): {', '.join(sorted(unknown))}")
        selected_names.update(
            pair_name(pair)
            for pair in available_pairs
            if pair[0] in causes
        )

    if args.effect:
        effects = set(args.effect)
        unknown = effects - elements
        if unknown:
            raise ValueError(f"Unknown effect element(s): {', '.join(sorted(unknown))}")
        selected_names.update(
            pair_name(pair)
            for pair in available_pairs
            if pair[1] in effects
        )

    return [pair for pair in available_pairs if pair_name(pair) in selected_names], True


def build_calibration_frame(results):
    full_df = pd.concat(results, axis=1)
    full_df.columns.names = ["component", "axis"]
    return full_df


def merge_with_existing(existing_file, new_df, all_pairs):
    if not existing_file.exists():
        print(f"No existing calibration file found at {existing_file}; writing selected results only.")
        return new_df

    existing_df = pd.read_csv(existing_file, header=[0, 1], index_col=0)
    merged_df = existing_df.reindex(existing_df.index.union(new_df.index))

    for component in new_df.columns.get_level_values("component").unique():
        for axis in ["pf", "interaction_fac"]:
            merged_df[(component, axis)] = new_df[(component, axis)]

    ordered_columns = []
    for pair in all_pairs:
        component = pair_name(pair)
        for axis in ["pf", "interaction_fac"]:
            column = (component, axis)
            if column in merged_df.columns:
                ordered_columns.append(column)
    ordered_columns.extend(column for column in merged_df.columns if column not in ordered_columns)
    merged_df = merged_df.loc[:, ordered_columns]
    merged_df.columns.names = ["component", "axis"]
    return merged_df


def build_timing_parameters():
    timed_params = input_file.copy()
    for i, params in enumerate(input_file.iterrows()):
        earth_params = params[1].to_dict().copy()
        timed_params.loc[i] = individual_timescales(earth_params)
    return timed_params


def main():
    pairs = interaction_pairs_from_limits()
    args = parse_args(pairs)
    selected_pairs, merge_existing = select_pairs(pairs, args)
    if not selected_pairs:
        raise ValueError("No interactions selected for calibration.")

    global new_params
    new_params = build_timing_parameters()

    results = {}
    for pair in selected_pairs:
        print(f"Currently calibrating: {pair[0]} to {pair[1]}")
        df, name = calibrate_interaction(*pair, n_interaction_strengths=args.n_interaction_strengths)
        results[name] = df

    full_df = build_calibration_frame(results)
    if merge_existing:
        full_df = merge_with_existing(args.output, full_df, pairs)

    full_df.to_csv(args.output)
    print(f"Saved calibration to {args.output}")


if __name__ == "__main__":
    main()
# TODO If only a single value gets accepted the calibration completely blows up
# TODO stabilizing effects on bistable elements are far too extreme


"""
    TemperateCascade

Julia port of the PyCascades-style earth-system tipping network model
(see `MAIN_cluster_earth_system_complete_no_enso.py` in the parent directory).

The pipeline is: sample an ensemble of earth-system parameters, build the 9-node
tipping network, integrate the stiff ODE, record tipping times and states at
saved times, and write `dataframe.csv` + `timing_dataframe.csv`.

This port focuses on the simulation pipeline (not the Python `data_analysis`
post-processing). Accuracy target: reproduce the Python golden files within the
accuracy of the LSODA solver used by the Python implementation.
"""
module TemperateCascade

using DifferentialEquations
using LinearAlgebra
using JSON
using Printf
using Random
using Dates
using Sobol

export COMPONENTS, NODE_ORDER
export Cusp, TCusp, StateIntervention, GenericElement
export LinearCoupling, CuspDerivativeCoupling, GenericCoupling
export Network, NetworkBuilder, add_element!, add_coupling!, compile, f!, jac!
export SimParams
export earth_elements, earth_network, intervene_in_network, pf_to_interaction
export individual_timescales
export overshoot_trajectory, fit_parameters, OvershootForcing, ConstantForcing, ProjectionForcing
export prepare_overshoots, prepare_overshoot_inputs, prepare_projection_inputs, prepare_temperature_inputs
export simulate_network
export lhs, sobol, sample_parameters, write_samples, default_groups
export RunSettings, OvershootConfig, ForcingConfig, SimulationConfig, SimulationCase, ExperimentSpec
export run_model_experiment, run_single_case, prepare_earth_params, earth_params_for_case
export load_limits, load_input_file, prepare_folder

include("elements.jl")
include("couplings.jl")
include("network.jl")
include("calibration.jl")
include("earth.jl")
include("temperature.jl")
include("timing.jl")
include("simulate.jl")
include("sampling.jl")
include("run.jl")

end # module

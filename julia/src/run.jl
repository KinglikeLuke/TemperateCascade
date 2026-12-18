# Configuration structs, the ensemble runner and CSV output.
#
# Mirrors `MAIN_cluster_earth_system_complete_no_enso.py`.

# --------------------------------------------------------------------------- #
# Configuration structs
# --------------------------------------------------------------------------- #

"""Everything chosen once per run and shared by all experiments."""
Base.@kwdef struct RunSettings
    temperature_trajectory_kind::String = "forcing"   # "forcing" | "overshoot"
    duration::Float64 = 50000.0                       # simulation length in real years
    n_steps::Int = 1000                               # number of output steps
    time_scale::Bool = true                           # incorporate tipping time scales
    long_save_name::String = "../numerical_data/results"
    limit_filename::String = "start_ensemble/limits.json"
    input_file::String = "start_ensemble/sobol_prob.txt"
    components::Vector{String} = COMPONENTS
    n_workers::Int = 0                                # 0 -> serial (use threads via JULIA_NUM_THREADS)
    chunksize::Int = 4
    startdate::Union{String,Nothing} = nothing
    debugging_mode::Bool = false
    profiler::Bool = false
end

"""Sampling of overshoot temperature trajectories."""
Base.@kwdef struct OvershootConfig
    overshoot_mode::String = "random"                 # "flat" | "random" | "grid"
    T_0::Float64 = 1.0
    T_lim::Tuple{Float64,Float64} = (0.0, 2.0)
    T_peak::Tuple{Float64,Float64} = (2.0, 6.0)
    t_conv::Tuple{Float64,Float64} = (100.0, 1000.0)
    n_overshoots::Int = 450
    T_lim_step::Float64 = 0.5
    T_peak_step::Float64 = 0.5
    t_conv_step::Float64 = 100.0
    T_lim_decimals::Int = 0
    T_peak_decimals::Int = 2
    t_conv_decimals::Int = 0
    seed::Union{Int,Nothing} = nothing
end

"""Loading of external temperature projections (forcing mode)."""
Base.@kwdef struct ForcingConfig
    projection_path::String = "temp_input/trajectories"
    time_column::Union{String,Nothing} = "timebounds"
    temperature_column::Union{String,Nothing} = "*"
    time_zero::Union{Float64,Nothing} = 2020.0
    extrapolation::String = "edge"                    # "edge" | "linear"
end

"""Numerical settings + experiment definitions."""
Base.@kwdef struct SimulationConfig
    solver_method::String = "LSODA"
    initial_state::Float64 = -1.0
    saved_times::Union{Vector{Float64},Nothing} = nothing   # nothing -> [1000.0, duration]
    kk0::Int = 1
    kk1::Int = 1
    kk2::Int = 1
    strengths::Vector{Float64} = [1.0]
    interventions::Vector{String} = ["GIS", "WAIS", "AMOC"]
    intervention_states::Vector{Float64} = [-1.0, 1.0]
    isolated_interventions::Bool = false
    abstol::Float64 = 1e-6
    reltol::Float64 = 1e-6
end

"""One do-intervention / strength case."""
Base.@kwdef struct SimulationCase
    index_values::Tuple = ()
    strength::Float64 = 1.0
    intervention::Union{String,Nothing} = nothing
    intervention_state::Union{Float64,Nothing} = nothing
    isolated_intervention::Bool = false
end

"""An experiment: a name, index-column names and a list of cases."""
struct ExperimentSpec
    name::String
    case_index_names::Tuple
    cases::Vector{SimulationCase}
end

"""One temperature input: peak/limit/convergence metadata plus the forcing callable."""
struct TemperatureInput
    T_peak::Float64
    T_lim::Float64
    t_conv::Any
    forcing::Any
end

# --------------------------------------------------------------------------- #
# Input loading
# --------------------------------------------------------------------------- #

"""Load the limits JSON as `Dict{String,Vector{Float64}}`."""
function load_limits(path::String)
    d = JSON.parsefile(path)
    return Dict{String,Vector{Float64}}(k => Float64.(v) for (k, v) in d)
end

"""Load the ensemble input CSV as a vector of parameter dicts (one per row)."""
function load_input_file(path::String)
    lines = readlines(path)
    isempty(lines) && return Vector{Dict{String,Float64}}()
    header = [strip(c) for c in split(strip(lines[1]), ',')]
    rows = Vector{Dict{String,Float64}}()
    for line in lines[2:end]
        isempty(strip(line)) && continue
        vals = split(strip(line), ',')
        row = Dict{String,Float64}()
        for (j, name) in enumerate(header)
            row[name] = parse(Float64, strip(vals[j]))
        end
        push!(rows, row)
    end
    return rows
end

"""Create the result folder name (date + progressive index)."""
function prepare_folder(experiment_name::String, run::RunSettings, forcing_cfg::ForcingConfig)
    startdate = run.startdate === nothing ? string(Dates.today()) : run.startdate
    base = if run.temperature_trajectory_kind == "forcing"
        stem = splitext(basename(forcing_cfg.projection_path))[1]
        joinpath(run.long_save_name, experiment_name, "$(startdate)_$(stem)")
    else
        joinpath(run.long_save_name, experiment_name, startdate)
    end
    folder = base * "_1"
    i = 1
    while isdir(folder)
        i += 1
        folder = base * "_" * string(i)
    end
    return folder
end

# --------------------------------------------------------------------------- #
# Per-case helpers
# --------------------------------------------------------------------------- #

"""Prepare earth parameters for one input row (time-scale calibration or flat 1-year times)."""
function prepare_earth_params(row::Dict{String,Float64}, run::RunSettings)
    if run.time_scale
        return individual_timescales(row)
    else
        params = copy(row)
        for e in ("GIS", "Amazonas", "NINO", "AMOC", "WAIS")
            params["$(e)_time"] = 1.0
        end
        return params
    end
end

"""Copy base params, neutralising non-intervention links for isolated interventions."""
function earth_params_for_case(base::Dict{String,Float64}, case::SimulationCase, limits::Dict{String,Vector{Float64}})
    params = copy(base)
    if case.isolated_intervention
        for key in keys(limits)
            if startswith(key, "pf_") && !startswith(key, "pf_$(case.intervention)_")
                params[key] = 1.0
            end
        end
    end
    return params
end

"""Index tuple for one (lhc, temperature input, case): (lhc, T_peak, T_lim, t_conv, case_idx...)."""
function temperature_case_index(lhc_index::Int, temperature_input::TemperatureInput, case::SimulationCase)
    return (lhc_index, temperature_input.T_peak, temperature_input.T_lim, temperature_input.t_conv, case.index_values...)
end

"""Record per-component state series and tip times for one case."""
function record_case_results(base_index, nodes::Dict{String,Int}, state_results, tip_times)
    state_out = Tuple{Tuple,Vector{Float64}}[]
    timing_out = Tuple{Tuple,Float64}[]
    for component in NODE_ORDER
        idx = nodes[component]
        push!(state_out, ((base_index..., component), state_results[idx + 1, :]))
        push!(timing_out, ((base_index..., component), tip_times[idx + 1]))
    end
    push!(state_out, ((base_index..., "total"), state_results[end, :]))
    return state_out, timing_out
end

"""Run one simulation case; returns (state_out, timing_out) row lists."""
function run_single_case(lhc_index::Int, temperature_input::TemperatureInput, case::SimulationCase,
                         base_earth_params::Dict{String,Float64}, limits::Dict{String,Vector{Float64}},
                         run::RunSettings, simulation_cfg::SimulationConfig)
    forcing = temperature_input.forcing
    earth_params = earth_params_for_case(base_earth_params, case, limits)
    b, nodes = earth_network(earth_params, forcing, case.strength, simulation_cfg.kk0, simulation_cfg.kk1, simulation_cfg.kk2)
    initial_state = fill(simulation_cfg.initial_state, length(b.elements))
    if case.intervention !== nothing
        state = case.intervention_state
        state === nothing && error("intervention_state must be set when intervention is set")
        b, initial_state = intervene_in_network(b, nodes, case.intervention, state)
    end
    net = compile(b)
    saved_times = simulation_cfg.saved_times === nothing ? [1000.0, run.duration] : simulation_cfg.saved_times
    state_results, tip_times = simulate_network(net, initial_state, run.duration, saved_times;
                                                abstol = simulation_cfg.abstol, reltol = simulation_cfg.reltol)
    any(isnan, state_results) && error("NaN in solution")
    base_index = temperature_case_index(lhc_index, temperature_input, case)
    return record_case_results(base_index, nodes, state_results, tip_times)
end

"""Task wrapper for the parallel loop."""
function run_case_task(task, limits, run, simulation_cfg)
    lhc_index, base, temp_in, case = task
    return run_single_case(lhc_index, temp_in, case, base, limits, run, simulation_cfg)
end


# --------------------------------------------------------------------------- #
# CSV output
# --------------------------------------------------------------------------- #

"""Format one index value for CSV (ints/floats/strings as pandas would)."""
csv_value(x) = string(x)
csv_value(x::AbstractString) = x

"""Write `dataframe.csv` (state values at saved times)."""
function write_dataframe_csv(path::String, index_names, saved_times, state_rows)
    open(path, "w") do io
        println(io, join(index_names, ","), ",", join(string.(saved_times), ","))
        for (idx, states) in state_rows
            println(io, join(csv_value.(idx), ","), ",", join(string.(states), ","))
        end
    end
    return nothing
end

"""Write `timing_dataframe.csv` (tip times; NaN rows already dropped)."""
function write_timing_csv(path::String, index_names, timing_rows)
    open(path, "w") do io
        println(io, join(index_names, ","), ",values")
        for (idx, t) in timing_rows
            println(io, join(csv_value.(idx), ","), ",", string(t))
        end
    end
    return nothing
end

# --------------------------------------------------------------------------- #
# Ensemble runner
# --------------------------------------------------------------------------- #

"""
    run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg;
                         n_workers=0, input_rows=nothing) -> folder

Run all (LHC row x temperature input x case) simulations and write
`dataframe.csv` + `timing_dataframe.csv` into the result folder.
`input_rows` overrides the input file (used by tests).
"""
function run_model_experiment(spec::ExperimentSpec, run::RunSettings, overshoot_cfg::OvershootConfig,
                              forcing_cfg::ForcingConfig, simulation_cfg::SimulationConfig;
                              n_workers::Int = 0, input_rows = nothing)
    rows = input_rows === nothing ? load_input_file(run.input_file) : input_rows
    limits = load_limits(run.limit_filename)
    folder = prepare_folder(spec.name, run, forcing_cfg)
    temperature_inputs = prepare_temperature_inputs(run, overshoot_cfg, forcing_cfg)

    # build tasks in LHC-major order (random overshoot mode re-samples per row)
    tasks = Tuple{Int,Dict{String,Float64},TemperatureInput,SimulationCase}[]
    for (i, row) in enumerate(rows)
        lhc_index = i - 1  # 0-based, matching the Python enumerate
        base = prepare_earth_params(row, run)
        temps = overshoot_cfg.overshoot_mode == "random" ? prepare_temperature_inputs(run, overshoot_cfg, forcing_cfg) : temperature_inputs
        for temp_in in temps
            for case in spec.cases
                push!(tasks, (lhc_index, base, temp_in, case))
            end
        end
    end

    # run tasks (serial or threaded)
    results = Vector{Any}(undef, length(tasks))
    if n_workers > 1 && Threads.nthreads() > 1
        Threads.@threads for i in eachindex(tasks)
            results[i] = run_case_task(tasks[i], limits, run, simulation_cfg)
        end
    else
        for i in eachindex(tasks)
            results[i] = run_case_task(tasks[i], limits, run, simulation_cfg)
        end
    end

    # assemble output rows in task order
    state_rows = Tuple{Tuple,Vector{Float64}}[]
    timing_rows = Tuple{Tuple,Float64}[]
    for (so, to) in results
        append!(state_rows, so)
        for (idx, t) in to
            isnan(t) || push!(timing_rows, (idx, t))
        end
    end

    # write output
    mkpath(folder)
    index_names = ["lhc", "T_peak", "T_lim", "t_conv", spec.case_index_names..., "component"]
    saved_times = simulation_cfg.saved_times === nothing ? [1000.0, run.duration] : simulation_cfg.saved_times
    write_dataframe_csv(joinpath(folder, "dataframe.csv"), index_names, saved_times, state_rows)
    write_timing_csv(joinpath(folder, "timing_dataframe.csv"), index_names, timing_rows)
    return folder
end

"""Run the do-intervention experiment over all (element, state, strength) combinations."""
function model_interventions(run::RunSettings, overshoot_cfg::OvershootConfig, forcing_cfg::ForcingConfig,
                             simulation_cfg::SimulationConfig; experiment_name::String = "interventions")
    unknown = [c for c in simulation_cfg.interventions if !(c in run.components)]
    isempty(unknown) || error("interventions $unknown are not among the simulated components $(run.components).")
    cases = SimulationCase[]
    for element in simulation_cfg.interventions, state in simulation_cfg.intervention_states, strength in simulation_cfg.strengths
        push!(cases, SimulationCase(index_values = (element, state, strength), strength = strength,
                                    intervention = element, intervention_state = state,
                                    isolated_intervention = simulation_cfg.isolated_interventions))
    end
    spec = ExperimentSpec(experiment_name, ("intervention", "state", "strength"), cases)
    return run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg)
end


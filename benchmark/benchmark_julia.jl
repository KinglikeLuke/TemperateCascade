# End-to-end performance benchmark for the Julia implementation.
#
# Runs the full pipeline (input loading -> temperature prep -> network build ->
# simulation -> CSV output) for the overshoot and forcing modes, serial, and
# prints wall times. Uses the shared benchmark/benchmark_input.csv.
#
# Run:  julia --project=../julia benchmark/benchmark_julia.jl [n_rows] [rtol]

using TemperateCascade

const ROOT = dirname(@__DIR__)
const INPUT_FILE = joinpath(ROOT, "benchmark", "benchmark_input.csv")
const LIMITS_FILE = joinpath(ROOT, "start_ensemble", "limits.json")
const FORCING_PATH = joinpath(ROOT, "temp_input", "trajectories")

N_ROWS = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 100
RTOL = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 1e-6

function run_benchmark(mode::String; rtol::Float64 = RTOL)
    run = TemperateCascade.RunSettings(
        temperature_trajectory_kind = mode,
        duration = 2000.0,
        n_steps = 20,
        time_scale = false,
        long_save_name = mktempdir(),
        limit_filename = LIMITS_FILE,
        input_file = INPUT_FILE,
        n_workers = 0,
        startdate = "2026-01-01",
    )
    overshoot_cfg = TemperateCascade.OvershootConfig(
        overshoot_mode = "grid",
        T_0 = 1.0,
        T_peak = (2.0, 3.0),
        T_lim = (1.5, 2.0),
        t_conv = (100.0, 500.0),
        T_peak_step = 1.0,
        T_lim_step = 0.5,
        t_conv_step = 400.0,
    )
    forcing_cfg = TemperateCascade.ForcingConfig(projection_path = FORCING_PATH)
    simulation_cfg = TemperateCascade.SimulationConfig(abstol = rtol, reltol = rtol)
    cases = [
        TemperateCascade.SimulationCase(index_values = ("GIS", 1, 1.0), intervention = "GIS", intervention_state = 1.0),
        TemperateCascade.SimulationCase(index_values = ("none", 0, 1.0)),
    ]
    spec = TemperateCascade.ExperimentSpec("bench", ("intervention", "state", "strength"), cases)

    rows = TemperateCascade.load_input_file(INPUT_FILE)[1:N_ROWS]
    t0 = time_ns()
    TemperateCascade.run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg;
                                          input_rows = rows)
    return (time_ns() - t0) / 1e9
end

println("Julia benchmark: $N_ROWS LHC rows, serial, duration=2000, n_steps=20, rtol=$RTOL")
# warmup: compile the full pipeline on a tiny run
run_benchmark("overshoot")
for mode in ("overshoot", "forcing")
    dt = run_benchmark(mode)
    println("  ", rpad(mode, 10), ": ", lpad(round(dt, digits = 3), 8), " s")
end


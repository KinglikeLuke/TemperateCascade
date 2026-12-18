# Check golden accuracy at looser solver tolerances.
using TemperateCascade

const ROOT = dirname(@__DIR__)
const GOLDEN_DIR = joinpath(ROOT, "golden")
const LIMITS_PATH = joinpath(ROOT, "start_ensemble", "limits.json")

function golden_input_row()
    limits = TemperateCascade.load_limits(LIMITS_PATH)
    row = Dict{String,Float64}()
    for (name, (lo, hi)) in limits
        if startswith(name, "pf")
            row[name] = 10.0^((log10(lo) + log10(hi)) / 2)
        else
            row[name] = (lo + hi) / 2
        end
    end
    return row
end

function read_csv(path)
    lines = readlines(path)
    header = split(strip(lines[1]), ',')
    rows = [split(strip(l), ',') for l in lines[2:end] if !isempty(strip(l))]
    return header, rows
end

for rtol in (1e-6, 1e-4, 1e-3)
    run = TemperateCascade.RunSettings(
        temperature_trajectory_kind = "overshoot",
        duration = 2000.0,
        n_steps = 20,
        time_scale = false,
        long_save_name = mktempdir(),
        limit_filename = LIMITS_PATH,
        startdate = "2026-01-01",
    )
    overshoot_cfg = TemperateCascade.OvershootConfig(overshoot_mode = "flat", T_lim = (1.5, 2.5), T_lim_step = 0.5)
    forcing_cfg = TemperateCascade.ForcingConfig()
    simulation_cfg = TemperateCascade.SimulationConfig(abstol = rtol, reltol = rtol)
    cases = [TemperateCascade.SimulationCase(index_values = ("GIS", 1, 1.0), intervention = "GIS", intervention_state = 1.0)]
    spec = TemperateCascade.ExperimentSpec("eq", ("intervention", "state", "strength"), cases)
    folder = TemperateCascade.run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg;
                                                   input_rows = [golden_input_row()])

    gh, gr = read_csv(joinpath(GOLDEN_DIR, "dataframe.csv"))
    jh, jr = read_csv(joinpath(folder, "dataframe.csv"))
    max_state = maximum(abs(parse(Float64, g[c]) - parse(Float64, j[c])) for (g, j) in zip(gr, jr) for c in 9:length(g))

    gh, gr = read_csv(joinpath(GOLDEN_DIR, "timing_dataframe.csv"))
    jh, jr = read_csv(joinpath(folder, "timing_dataframe.csv"))
    max_tip = maximum(abs(parse(Float64, g[end]) - parse(Float64, j[end])) for (g, j) in zip(gr, jr))

    println("rtol=", rtol, "  max_state_err=", max_state, "  max_tip_err=", max_tip)
end

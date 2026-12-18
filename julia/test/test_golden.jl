# Golden-file equivalence test.
#
# Runs the full pipeline for the tiny golden configuration (1 LHC row, flat
# overshoot temperatures 1.5/2.0/2.5, GIS intervened to state 1) and compares
# against `golden/dataframe.csv` + `golden/timing_dataframe.csv`.
#
# Acceptance criteria (per the port plan): the golden files only reflect LSODA
# default-tolerance accuracy, so a tight-tolerance Julia solver converging to the
# true solution passes if states match to ~1e-3 and tip times to ~1e-1 (the
# golden's own LSODA error is up to 7.6e-4 for states and 8.8e-2 for REEF tip
# times).

const GOLDEN_DIR = joinpath(@__DIR__, "..", "..", "golden")
const LIMITS_PATH = joinpath(@__DIR__, "..", "..", "start_ensemble", "limits.json")

const STATE_ATOL = 1e-3
const TIP_ATOL = 0.1
# Overshoot trajectories are time-varying, so the golden's LSODA error is larger
# (REEF tip times differ by up to ~0.4 between LSODA default and tight tolerance).
const OVERSHOOT_TIP_ATOL = 0.5

"""Build the 1-row input used to generate the golden files (ELEMENTS midpoints)."""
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

"""Read a CSV into (header, rows-of-strings)."""
function read_csv(path)
    lines = readlines(path)
    header = split(strip(lines[1]), ',')
    rows = [split(strip(l), ',') for l in lines[2:end] if !isempty(strip(l))]
    return header, rows
end

@testset "golden dataframe.csv" begin
    run = TemperateCascade.RunSettings(
        temperature_trajectory_kind = "overshoot",
        duration = 2000.0,
        n_steps = 20,
        time_scale = false,
        long_save_name = mktempdir(),
        limit_filename = LIMITS_PATH,
        startdate = "2026-01-01",
        n_workers = 1,
    )
    overshoot_cfg = TemperateCascade.OvershootConfig(overshoot_mode = "flat", T_lim = (1.5, 2.5), T_lim_step = 0.5)
    forcing_cfg = TemperateCascade.ForcingConfig()
    simulation_cfg = TemperateCascade.SimulationConfig()
    case = TemperateCascade.SimulationCase(index_values = ("GIS", 1, 1.0), intervention = "GIS", intervention_state = 1.0)
    spec = TemperateCascade.ExperimentSpec("eq", ("intervention", "state", "strength"), [case])

    folder = TemperateCascade.run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg;
                                                   input_rows = [golden_input_row()])

    gh, gr = read_csv(joinpath(GOLDEN_DIR, "dataframe.csv"))
    jh, jr = read_csv(joinpath(folder, "dataframe.csv"))

    @test jh == gh
    @test length(jr) == length(gr)

    max_state_err = 0.0
    for (g, j) in zip(gr, jr)
        @test g[1:8] == j[1:8]  # index columns identical
        for c in 9:length(g)
            gv = parse(Float64, g[c])
            jv = parse(Float64, j[c])
            max_state_err = max(max_state_err, abs(gv - jv))
        end
    end
    @test max_state_err < STATE_ATOL
    @info "golden state max abs diff" max_state_err
end

@testset "golden timing_dataframe.csv" begin
    run = TemperateCascade.RunSettings(
        temperature_trajectory_kind = "overshoot",
        duration = 2000.0,
        n_steps = 20,
        time_scale = false,
        long_save_name = mktempdir(),
        limit_filename = LIMITS_PATH,
        startdate = "2026-01-01",
        n_workers = 1,
    )
    overshoot_cfg = TemperateCascade.OvershootConfig(overshoot_mode = "flat", T_lim = (1.5, 2.5), T_lim_step = 0.5)
    forcing_cfg = TemperateCascade.ForcingConfig()
    simulation_cfg = TemperateCascade.SimulationConfig()
    case = TemperateCascade.SimulationCase(index_values = ("GIS", 1, 1.0), intervention = "GIS", intervention_state = 1.0)
    spec = TemperateCascade.ExperimentSpec("eq", ("intervention", "state", "strength"), [case])

    folder = TemperateCascade.run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg;
                                                   input_rows = [golden_input_row()])

    gh, gr = read_csv(joinpath(GOLDEN_DIR, "timing_dataframe.csv"))
    jh, jr = read_csv(joinpath(folder, "timing_dataframe.csv"))

    @test jh == gh
    @test length(jr) == length(gr)

    max_tip_err = 0.0
    for (g, j) in zip(gr, jr)
        @test g[1:8] == j[1:8]
        gv = parse(Float64, g[end])
        jv = parse(Float64, j[end])
        max_tip_err = max(max_tip_err, abs(gv - jv))
    end
    @test max_tip_err < TIP_ATOL
    @info "golden timing max abs diff" max_tip_err
end

# --------------------------------------------------------------------------- #
# Overshoot-scenario golden test
# --------------------------------------------------------------------------- #

"""Run the overshoot grid experiment and compare against the golden reference."""
function run_overshoot_golden()
    run = TemperateCascade.RunSettings(
        temperature_trajectory_kind = "overshoot",
        duration = 2000.0,
        n_steps = 20,
        time_scale = false,
        long_save_name = mktempdir(),
        limit_filename = LIMITS_PATH,
        startdate = "2026-01-01",
        n_workers = 1,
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
    forcing_cfg = TemperateCascade.ForcingConfig()
    simulation_cfg = TemperateCascade.SimulationConfig()
    cases = [
        TemperateCascade.SimulationCase(index_values = ("GIS", 1, 1.0), intervention = "GIS", intervention_state = 1.0),
        TemperateCascade.SimulationCase(index_values = ("none", 0, 1.0)),
    ]
    spec = TemperateCascade.ExperimentSpec("eq_overshoot", ("intervention", "state", "strength"), cases)
    return TemperateCascade.run_model_experiment(spec, run, overshoot_cfg, forcing_cfg, simulation_cfg;
                                                 input_rows = [golden_input_row()])
end

@testset "golden overshoot dataframe.csv" begin
    folder = run_overshoot_golden()
    gh, gr = read_csv(joinpath(GOLDEN_DIR, "overshoot_dataframe.csv"))
    jh, jr = read_csv(joinpath(folder, "dataframe.csv"))

    @test jh == gh
    @test length(jr) == length(gr)

    max_state_err = 0.0
    for (g, j) in zip(gr, jr)
        @test g[1:8] == j[1:8]  # index columns identical
        for c in 9:length(g)
            gv = parse(Float64, g[c])
            jv = parse(Float64, j[c])
            max_state_err = max(max_state_err, abs(gv - jv))
        end
    end
    @test max_state_err < STATE_ATOL
    @info "golden overshoot state max abs diff" max_state_err
end

@testset "golden overshoot timing_dataframe.csv" begin
    folder = run_overshoot_golden()
    gh, gr = read_csv(joinpath(GOLDEN_DIR, "overshoot_timing_dataframe.csv"))
    jh, jr = read_csv(joinpath(folder, "timing_dataframe.csv"))

    @test jh == gh
    @test length(jr) == length(gr)

    max_tip_err = 0.0
    for (g, j) in zip(gr, jr)
        @test g[1:8] == j[1:8]
        gv = parse(Float64, g[end])
        jv = parse(Float64, j[end])
        max_tip_err = max(max_tip_err, abs(gv - jv))
    end
    @test max_tip_err < OVERSHOOT_TIP_ATOL
    @info "golden overshoot timing max abs diff" max_tip_err
end


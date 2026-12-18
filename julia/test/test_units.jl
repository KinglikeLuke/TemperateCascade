# Outside-in unit tests for the ported components.

using LinearAlgebra

const LIMITS_PATH = joinpath(@__DIR__, "..", "..", "start_ensemble", "limits.json")
const FORCING_PATH = joinpath(@__DIR__, "..", "..", "temp_input", "trajectories")

"""Build the 1-row input (ELEMENTS midpoints) used by the golden test."""
function unit_input_row()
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

@testset "overshoot_trajectory" begin
    # flat trajectory: T0 = Tlim = Tmax -> R = mu0 = mu1 = 0 -> T(t) = T0
    @test TemperateCascade.overshoot_trajectory(0.0, 1.5, 1.5, 0.0, 0.0, 0.0) == 1.5
    @test TemperateCascade.overshoot_trajectory(100.0, 1.5, 1.5, 0.0, 0.0, 0.0) == 1.5
    # at t=0 the trajectory always starts at T0
    @test TemperateCascade.overshoot_trajectory(0.0, 1.0, 2.0, 0.5, 0.001, 0.0001) ≈ 1.0
    # monotone ramp without overshoot: mu0 = mu1 = 0, R > 0 -> T(t) = T0 + R*t
    @test TemperateCascade.overshoot_trajectory(10.0, 1.0, 2.0, 0.1, 0.0, 0.0) ≈ 2.0
end

@testset "fit_parameters" begin
    # flat case returns zeros
    R, mu0, mu1 = TemperateCascade.fit_parameters(1.5, 1.5, 1.5, 100.0)
    @test R == 0.0 && mu0 == 0.0 && mu1 == 0.0
    # non-flat case: trajectory peaks at Tmax and converges to Tlim at tconv
    T0, Tmax, Tlim, tconv = 1.0, 4.0, 2.0, 500.0
    R, mu0, mu1 = TemperateCascade.fit_parameters(T0, Tmax, Tlim, tconv)
    @test R != 0.0
    @test mu0 == 0.0015
    @test mu1 > 0
    # peak value
    t_peak = TemperateCascade._find_peak_time(T0, Tlim, R, mu0, mu1, tconv)
    @test TemperateCascade.overshoot_trajectory(t_peak, T0, Tlim, R, mu0, mu1) ≈ Tmax atol = 1e-6
    # convergence value at tconv
    @test TemperateCascade.overshoot_trajectory(tconv, T0, Tlim, R, mu0, mu1) ≈ Tlim + 1e-3 atol = 1e-6
end

@testset "interp_linear" begin
    xp = [0.0, 1.0, 2.0]
    fp = [0.0, 10.0, 20.0]
    @test TemperateCascade.interp_linear(0.5, xp, fp) == 5.0
    @test TemperateCascade.interp_linear(-1.0, xp, fp) == 0.0   # clamp left
    @test TemperateCascade.interp_linear(3.0, xp, fp) == 20.0   # clamp right
    @test TemperateCascade.interp_linear(1.0, xp, fp) == 10.0   # exact node
end

@testset "calibration table" begin
    table = TemperateCascade.calibration_table()
    # all 18 earth interactions present
    for key in ("WAIS_to_GIS", "AMOC_to_GIS", "AWSI_to_GIS", "GIS_to_AMOC", "NINO_to_AMOC",
                "WAIS_to_AMOC", "PERM_to_AMOC", "AWSI_to_AMOC", "NINO_to_WAIS", "AMOC_to_WAIS",
                "GIS_to_WAIS", "NINO_to_Amazonas", "AMOC_to_Amazonas", "AMOC_to_NINO",
                "AWSI_to_PERM", "AMOC_to_AWSI", "AMOC_to_WAM", "NINO_to_REEF")
        @test haskey(table, key)
    end
    # pf sorted ascending, fac same length
    for (pf, fac) in values(table)
        @test issorted(pf)
        @test length(pf) == length(fac)
    end
end

@testset "pf_to_interaction" begin
    row = unit_input_row()
    # interpolation is clamped at the ends
    fac_lo = TemperateCascade.pf_to_interaction(Dict("pf_WAIS_to_GIS" => 1e-6), "pf_WAIS_to_GIS")
    fac_hi = TemperateCascade.pf_to_interaction(Dict("pf_WAIS_to_GIS" => 1e6), "pf_WAIS_to_GIS")
    @test fac_lo == TemperateCascade.pf_to_interaction(Dict("pf_WAIS_to_GIS" => 1e-3), "pf_WAIS_to_GIS")
    @test fac_hi == TemperateCascade.pf_to_interaction(Dict("pf_WAIS_to_GIS" => 1e3), "pf_WAIS_to_GIS")
    # midpoint value is finite
    @test isfinite(TemperateCascade.pf_to_interaction(row, "pf_WAIS_to_GIS"))
end

@testset "earth_elements" begin
    row = unit_input_row()
    b, nodes = TemperateCascade.earth_elements(row, TemperateCascade.ConstantForcing(1.5))
    @test length(b.elements) == 9
    @test length(nodes) == 9
    for c in TemperateCascade.COMPONENTS
        @test haskey(nodes, c)
    end
    # all elements are TCusp
    @test all(el -> el isa TemperateCascade.TCusp, b.elements)
    # node indices are 0-based and unique
    @test sort(collect(values(nodes))) == collect(0:8)
end

@testset "earth_network couplings" begin
    row = unit_input_row()
    b, nodes = TemperateCascade.earth_network(row, TemperateCascade.ConstantForcing(1.5), 1.0, 1, 1, 1)
    net = TemperateCascade.compile(b)
    # 18 pf pairs: 2 derivative (GIS/WAIS -> AMOC) + 14 linear (some pf pairs
    # interpolate to fac = 0 and produce zero-strength couplings)
    @test count(!iszero, net.D) == 2
    @test net.D[2, 1] != 0.0   # GIS -> AMOC
    @test net.D[2, 3] != 0.0   # WAIS -> AMOC
    @test count(!iszero, net.L) == 14
    # zero-strength couplings (fac = 0 at the midpoint pf)
    @test net.L[2, 9] == 0.0   # NINO -> AMOC
    @test net.L[5, 9] == 0.0   # NINO -> REEF
    # no self-couplings
    @test all(iszero, diag(net.L))
    @test all(iszero, diag(net.D))
end

@testset "intervene_in_network" begin
    row = unit_input_row()
    # GIS state 1 -> constant-c cusp, incoming edges removed
    b, nodes = TemperateCascade.earth_network(row, TemperateCascade.ConstantForcing(1.5), 1.0, 1, 1, 1)
    b2, init = TemperateCascade.intervene_in_network(b, nodes, "GIS", 1.0)
    @test b2.elements[nodes["GIS"] + 1] isa TemperateCascade.Cusp
    @test init == fill(-1.0, 9)
    net = TemperateCascade.compile(b2)
    @test count(!iszero, net.L) == 11   # 3 incoming edges to GIS removed
    @test count(!iszero, net.D) == 2    # outgoing derivative couplings stay
    @test net.D[2, 1] != 0.0            # GIS -> AMOC derivative is outgoing, stays
    # AMOC state 1 -> state intervention, initial state set
    b, nodes = TemperateCascade.earth_network(row, TemperateCascade.ConstantForcing(1.5), 1.0, 1, 1, 1)
    b3, init3 = TemperateCascade.intervene_in_network(b, nodes, "AMOC", 1.0)
    @test b3.elements[nodes["AMOC"] + 1] isa TemperateCascade.StateIntervention
    @test init3[nodes["AMOC"] + 1] == 1.0
    # state 0 -> no intervention
    b, nodes = TemperateCascade.earth_network(row, TemperateCascade.ConstantForcing(1.5), 1.0, 1, 1, 1)
    b4, init4 = TemperateCascade.intervene_in_network(b, nodes, "GIS", 0.0)
    @test b4.elements[nodes["GIS"] + 1] isa TemperateCascade.TCusp
    @test init4 == fill(-1.0, 9)
end

@testset "individual_timescales" begin
    row = unit_input_row()
    new_params = TemperateCascade.individual_timescales(row)
    @test length(new_params) == length(row)
    for c in TemperateCascade.COMPONENTS
        @test haskey(new_params, "$(c)_time")
        @test new_params["$(c)_time"] > 0
    end
    # timescales are modified (not equal to the raw sampled values in general)
    @test new_params["GIS_time"] != row["GIS_time"]
end

@testset "prepare_overshoots flat" begin
    cfg = TemperateCascade.OvershootConfig(overshoot_mode = "flat", T_lim = (1.5, 2.5), T_lim_step = 0.5)
    T0s, Tlims, Tpeaks, tconvs = TemperateCascade.prepare_overshoots(cfg)
    @test Tlims == [1.5, 2.0, 2.5]
    @test Tpeaks == Tlims
    @test T0s == Tlims
    @test tconvs == [0.0, 0.0, 0.0]
end

@testset "simulate_network single element" begin
    # isolated cusp with constant c: dx/dt = -x^3 + x + 0.57735, from x=-1
    # crosses 0 at t ~ 3.449 (matches the golden GIS tip time)
    b = TemperateCascade.NetworkBuilder(TemperateCascade.ConstantForcing(1.5))
    TemperateCascade.add_element!(b, TemperateCascade.Cusp(-1.0, 1.0, 0.5773502691896257))
    net = TemperateCascade.compile(b)
    states, tip_times = TemperateCascade.simulate_network(net, [-1.0], 2000.0, [1000.0, 2000.0])
    @test tip_times[1] ≈ 3.449 atol = 1e-2
    @test states[1, 1] ≈ 1.214631 atol = 1e-3
    @test states[2, :] == [0.0, 0.0]  # total row
end

@testset "run_single_case output structure" begin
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
    limits = TemperateCascade.load_limits(LIMITS_PATH)
    base = TemperateCascade.prepare_earth_params(unit_input_row(), run)
    temp_in = TemperateCascade.TemperatureInput(1.5, 1.5, 0.0, TemperateCascade.OvershootForcing(1.5, 1.5, 0.0, 0.0, 0.0))
    case = TemperateCascade.SimulationCase(index_values = ("GIS", 1, 1.0), intervention = "GIS", intervention_state = 1.0)
    state_out, timing_out = TemperateCascade.run_single_case(0, temp_in, case, base, limits, run,
                                                             TemperateCascade.SimulationConfig())
    # 9 components + total
    @test length(state_out) == 10
    @test length(timing_out) == 9
    # each state row has 2 saved times
    @test all(length(s) == 2 for (_, s) in state_out)
    # component order matches NODE_ORDER
    @test [idx[end] for (idx, _) in state_out[1:9]] == TemperateCascade.NODE_ORDER
    @test state_out[end][1][end] == "total"
end


@testset "sampling lhs" begin
    limits = TemperateCascade.load_limits(LIMITS_PATH)
    mat, info = TemperateCascade.sample_parameters(20, limits; mode = "lhs", seed = 42)
    @test size(mat) == (20, length(limits))
    @test info === nothing
    names = sort(collect(keys(limits)))
    # all values within limits
    for (j, name) in enumerate(names)
        lo, hi = limits[name]
        @test all(lo - 1e-9 .<= mat[:, j] .<= hi + 1e-9)
    end
    # pf values are log-distributed (geometric mean within range)
    j = findfirst(==("pf_GIS_to_AMOC"), names)
    @test all(mat[:, j] .> 1.0)
end

@testset "sampling sobol" begin
    limits = TemperateCascade.load_limits(LIMITS_PATH)
    mat, info = TemperateCascade.sample_parameters(0, limits; mode = "sobol", n_base = 8, seed = 42)
    k = length(limits)
    k_tot = k + 1  # dummy
    n_groups = length(info["group_names"])
    @test info["mode"] == "sobol"
    @test info["k"] == k_tot
    @test info["k_model"] == k
    @test info["n_rows"] == 8 * (k_tot + 2 + n_groups)
    @test size(mat) == (info["n_rows"], k)
    @test info["block_order"][1] == "A"
    @test info["block_order"][2] == "B"
    @test "AB_dummy" in info["block_order"]
    # all values within limits
    names = sort(collect(keys(limits)))
    for (j, name) in enumerate(names)
        lo, hi = limits[name]
        @test all(lo - 1e-9 .<= mat[:, j] .<= hi + 1e-9)
    end
    # default groups present
    @test "all_pf" in info["group_names"]
    @test "all_limits" in info["group_names"]
    @test "all_time" in info["group_names"]
    @test "element_GIS" in info["group_names"]
end

@testset "sampling groups" begin
    names = ["limits_GIS", "GIS_time", "pf_GIS_to_AMOC", "pf_WAIS_to_GIS", "limits_AMOC"]
    g = TemperateCascade.default_groups(names)
    @test g["element_GIS"] == ["limits_GIS", "GIS_time", "pf_GIS_to_AMOC"]
    @test g["all_pf"] == ["pf_GIS_to_AMOC", "pf_WAIS_to_GIS"]
    @test g["all_limits"] == ["limits_GIS", "limits_AMOC"]
    @test g["all_time"] == ["GIS_time"]
    # validation
    @test TemperateCascade._validated_groups(nothing, names) == Dict{String,Vector{String}}()
    @test haskey(TemperateCascade._validated_groups("default", names), "element_GIS")
    @test_throws ErrorException TemperateCascade._validated_groups(Dict("bad" => ["nope"]), names)
end



@testset "forcing projection loading" begin
    forcing_cfg = TemperateCascade.ForcingConfig(projection_path = FORCING_PATH)
    # each projection file must be listed exactly once (regression: the old loop
    # over extension patterns appended every file once per pattern)
    paths = TemperateCascade.projection_paths(forcing_cfg)
    @test length(paths) == 2
    @test length(unique(paths)) == length(paths)
    @test all(p -> endswith(lowercase(p), ".csv"), paths)

    # 2 files x 10 temperature columns = 20 forcing inputs
    inputs = TemperateCascade.prepare_projection_inputs(forcing_cfg)
    @test length(inputs) == 20
    for inp in inputs
        @test inp.forcing isa TemperateCascade.ProjectionForcing
        @test isfinite(inp.forcing(0.0))
        @test isfinite(inp.forcing(5000.0))  # beyond the table -> edge extrapolation
        @test isfinite(inp.forcing(-5000.0)) # before the table -> edge extrapolation
    end
end

@testset "forcing simulation natural" begin
    # Run one forcing-mode simulation through the full pipeline (regression for the
    # SubString type bug in _read_projection_table and the projection_paths bug).
    run = TemperateCascade.RunSettings(
        temperature_trajectory_kind = "forcing",
        duration = 2000.0,
        n_steps = 20,
        time_scale = false,
        long_save_name = mktempdir(),
        limit_filename = LIMITS_PATH,
        startdate = "2026-01-01",
    )
    forcing_cfg = TemperateCascade.ForcingConfig(projection_path = FORCING_PATH)
    inputs = TemperateCascade.prepare_projection_inputs(forcing_cfg)
    limits = TemperateCascade.load_limits(LIMITS_PATH)
    row = unit_input_row()
    base = TemperateCascade.prepare_earth_params(row, run)
    case = TemperateCascade.SimulationCase(index_values = ("GIS", 1, 1.0), intervention = "GIS", intervention_state = 1.0)
    state_out, timing_out = TemperateCascade.run_single_case(0, inputs[1], case, base, limits, run,
                                                             TemperateCascade.SimulationConfig())
    # 9 components + "total" state rows; 9 timing rows
    @test length(state_out) == 10
    @test length(timing_out) == 9
    for (idx, states) in state_out
        @test all(isfinite, states)
    end
    # the first forcing trajectory peaks near 3.4 C, so GIS must tip
    gis_tip = nothing
    for (idx, t) in timing_out
        if idx[end] == "GIS"
            gis_tip = t
        end
    end
    @test gis_tip !== nothing
    @test isfinite(gis_tip)
    @test gis_tip > 0.0
end

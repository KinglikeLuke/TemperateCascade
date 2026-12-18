# Temperature input: overshoot trajectories, projection forcings and the
# `prepare_overshoots` / `prepare_projection_inputs` pipelines.

# --------------------------------------------------------------------------- #
# Forcing types (callable structs, type-stable)
# --------------------------------------------------------------------------- #

"""Overshoot trajectory forcing (mirrors `OvershootForcing` in the Python main)."""
struct OvershootForcing
    T0::Float64
    Tlim::Float64
    R::Float64
    mu0::Float64
    mu1::Float64
end

function (f::OvershootForcing)(t::Real)
    y = f.R + f.mu0 * (f.T0 - f.Tlim)
    return f.T0 + y * t - (1 - exp(-(f.mu0 + f.mu1 * t) * t)) * (y * t - (f.Tlim - f.T0))
end

"""Constant temperature forcing."""
struct ConstantForcing
    T::Float64
end
(f::ConstantForcing)(t::Real) = f.T

"""Interpolated projection forcing with edge/linear extrapolation."""
struct ProjectionForcing
    times::Vector{Float64}
    temps::Vector{Float64}
    extrapolation::Symbol
    slope_left::Float64
    slope_right::Float64
end

function (f::ProjectionForcing)(t::Real)
    tt = Float64(t)
    if tt < f.times[1]
        return f.extrapolation == :linear ? f.temps[1] + f.slope_left * (tt - f.times[1]) : f.temps[1]
    elseif tt > f.times[end]
        return f.extrapolation == :linear ? f.temps[end] + f.slope_right * (tt - f.times[end]) : f.temps[end]
    end
    return interp_linear(tt, f.times, f.temps)
end

# --------------------------------------------------------------------------- #
# Overshoot trajectory
# --------------------------------------------------------------------------- #

"""Overshoot temperature trajectory (mirrors `overshoot_trajectory`)."""
function overshoot_trajectory(t, T0, Tlim, R, mu0, mu1)
    y = R + mu0 * (T0 - Tlim)
    return T0 + y * t - (1 - exp(-(mu0 + mu1 * t) * t)) * (y * t - (Tlim - T0))
end

"""Golden-section minimisation of `f` over `[a, b]`."""
function golden_section(f, a::Float64, b::Float64; tol::Float64 = 1e-10, maxiter::Int = 200)
    gr = (sqrt(5) - 1) / 2
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = f(c)
    fd = f(d)
    for _ in 1:maxiter
        if b - a < tol
            break
        end
        if fc < fd
            b = d
            d = c
            fd = fc
            c = b - gr * (b - a)
            fc = f(c)
        else
            a = c
            c = d
            fc = fd
            d = a + gr * (b - a)
            fd = f(d)
        end
    end
    return (a + b) / 2
end

"""Peak time of the overshoot trajectory over `[0, t_upper]`."""
function _find_peak_time(T0, Tlim, R, mu0, mu1, t_upper)
    f(t) = -overshoot_trajectory(t, T0, Tlim, R, mu0, mu1)
    return golden_section(f, 0.0, Float64(t_upper))
end

"""Initial guess for the (R, mu1) fit (mirrors `_initial_guess`)."""
function _initial_guess(T0, Tmax, Tlim, tconv, mu0)
    dT = Tlim - T0
    t_peak = 0.5 * tconv
    R = 2 * (Tmax - T0) / tconv + mu0 * dT
    mu1 = (1 - mu0 * t_peak) / (t_peak^2)
    mu1 = max(mu1, 1e-6)
    return R, mu1
end

"""Residuals of the (R, mu1) fit."""
function _residuals(R, mu1, T0, Tlim, mu0, Tmax, tconv, eps)
    T_thresh = Tlim + eps
    r1 = overshoot_trajectory(tconv, T0, Tlim, R, mu0, mu1) - T_thresh
    t_peak = _find_peak_time(T0, Tlim, R, mu0, mu1, tconv)
    r2 = overshoot_trajectory(t_peak, T0, Tlim, R, mu0, mu1) - Tmax
    return [r1, r2]
end

"""Damped Newton solver for the 2-D root of `_residuals`."""
function _newton2(x0::Vector{Float64}, args...; tol::Float64 = 1e-10, maxiter::Int = 100)
    x = copy(x0)
    h = 1e-7
    for _ in 1:maxiter
        fx = _residuals(x[1], x[2], args...)
        if norm(fx) < tol
            return x
        end
        J = zeros(2, 2)
        for j in 1:2
            xp = copy(x); xp[j] += h
            xm = copy(x); xm[j] -= h
            fp = _residuals(xp[1], xp[2], args...)
            fm = _residuals(xm[1], xm[2], args...)
            J[:, j] = (fp .- fm) ./ (2h)
        end
        dx = J \ (-fx)
        alpha = 1.0
        accepted = false
        for _ in 1:30
            xn = x + alpha * dx
            if norm(_residuals(xn[1], xn[2], args...)) < norm(fx)
                x = xn
                accepted = true
                break
            end
            alpha /= 2
        end
        if !accepted
            x = x + dx  # accept the full step; the next iteration re-checks
        end
    end
    return x
end

"""
    fit_parameters(T0, Tmax, T_lim, tconv; mu0=0.0015) -> (R, mu0, mu1)

Find `(R, mu1)` so the overshoot trajectory peaks at `Tmax` and converges to
`T_lim` at `tconv` (mirrors `fit_parameters`). Flat trajectories return `(0,0,0)`.
"""
function fit_parameters(T0, Tmax, Tlim, tconv; mu0::Float64 = 0.0015)
    eps = 1e-3
    if Tmax == Tlim && T0 == Tmax
        return 0.0, 0.0, 0.0
    end
    if isapprox(Tmax, Tlim; atol = eps)
        Tmax += 10 * eps
    end
    R0, mu1_0 = _initial_guess(T0, Tmax, Tlim, tconv, mu0)
    R, mu1 = _newton2([R0, mu1_0], T0, Tlim, mu0, Tmax, tconv, eps)
    return R, mu0, mu1
end

# --------------------------------------------------------------------------- #
# Projection forcing loading (mirrors temp_input/overshoot_trajectory.py)
# --------------------------------------------------------------------------- #

"""Read a projection table: skip comments, infer delimiter, detect header."""
function _read_projection_table(path::String)
    lines = readlines(path)
    delimiter = nothing
    columns = nothing
    rows = Vector{Vector{Float64}}()
    for raw in lines
        line = strip(raw)
        isempty(line) && continue
        startswith(line, "#") && continue
        if delimiter === nothing
            delimiter = _infer_delimiter(line)
        end
        values = _split_projection_line(line, delimiter)
        if columns === nothing && !_all_float(values)
            columns = values
            continue
        end
        push!(rows, [parse(Float64, v) for v in values])
    end
    if isempty(rows)
        return columns, zeros(0, 0)
    end
    data = permutedims(hcat(rows...))
    return columns, data
end

function _infer_delimiter(line::AbstractString)
    occursin(",", line) && return ","
    occursin("\t", line) && return "\t"
    return nothing
end

function _split_projection_line(line::AbstractString, delimiter)
    if delimiter === nothing
        return split(line)
    end
    return [strip(v) for v in split(line, delimiter)]
end

function _all_float(values)
    for v in values
        tryparse(Float64, v) === nothing && return false
    end
    return true
end

function _first_matching_column(columns, exact, contains)
    for c in columns
        if lowercase(c) in exact
            return c
        end
    end
    for c in columns
        if any(p -> occursin(p, lowercase(c)), contains)
            return c
        end
    end
    return nothing
end


function _projection_time_column_index(columns, time_column, n_columns)
    if columns === nothing
        time_column === nothing || error("Named projection columns require a header row.")
        n_columns == 2 || error("Headerless projection files must have exactly two columns.")
        return 1
    end
    if time_column === nothing
        time_column = _first_matching_column(columns, ["time", "t", "year", "years"], ["time", "year"])
    end
    time_column === nothing && error("Could not infer projection time column.")
    return findfirst(==(time_column), columns)
end

function _projection_temperature_column_indices(columns, temperature_columns, n_columns, time_index)
    if columns === nothing
        temperature_columns === nothing || error("Named projection columns require a header row.")
        return [2]
    end
    if temperature_columns isa String
        if strip(temperature_columns) == "*"
            temperature_columns = nothing
        else
            temperature_columns = [strip(c) for c in split(temperature_columns, ",") if !isempty(strip(c))]
        end
    end
    if temperature_columns === nothing
        temperature_columns = [columns[i] for i in eachindex(columns) if i != time_index]
    end
    if isempty(temperature_columns) && n_columns == 2
        temperature_columns = [columns[3 - time_index]]
    end
    isempty(temperature_columns) && error("Could not infer projection temperature column.")
    missing_cols = [c for c in temperature_columns if !(c in columns)]
    isempty(missing_cols) || error("Projection temperature columns not found: $missing_cols")
    columns[time_index] in temperature_columns && error("Temperature columns must not include the time column.")
    return [findfirst(==(c), columns) for c in temperature_columns]
end

"""Build a `ProjectionForcing` from sorted time/temperature vectors."""
function projection_forcing(times::Vector{Float64}, temps::Vector{Float64}, extrapolation::String = "edge")
    order = sortperm(times)
    times = times[order]
    temps = temps[order]
    length(times) == length(temps) || error("Projection times and temperatures must have the same length.")
    length(times) >= 2 || error("Projection forcing needs at least two time points.")
    all(isfinite, times) || error("Projection forcing contains non-finite values.")
    all(isfinite, temps) || error("Projection forcing contains non-finite values.")
    all(diff(times) .> 0) || error("Projection forcing times must be unique and strictly increasing.")
    extrapolation in ("edge", "linear") || error("extrapolation must be 'edge' or 'linear'.")
    slope_left = (temps[2] - temps[1]) / (times[2] - times[1])
    slope_right = (temps[end] - temps[end - 1]) / (times[end] - times[end - 1])
    return ProjectionForcing(times, temps, Symbol(extrapolation), slope_left, slope_right)
end

"""Build a projection forcing dict from table columns."""
function _projection_from_columns(data, time_index, temperature_index, time_zero, extrapolation, name)
    times = data[:, time_index]
    temps = data[:, temperature_index]
    if time_zero === nothing
        time_zero = minimum(times)
    end
    times = times .- Float64(time_zero)
    forcing = projection_forcing(times, temps, extrapolation)
    return (forcing = forcing, times = times, temperatures = temps,
            T_peak = maximum(temps), T_lim = temps[argmax(times)],
            t_conv = maximum(times), name = name)
end

"""Load one or more temperature projections from a table file."""
function load_projection_forcings(path::String; time_column = nothing, temperature_columns = nothing,
                                  time_zero = nothing, extrapolation::String = "edge")
    columns, data = _read_projection_table(path)
    size(data, 1) == 0 && error("No projection data found in $path.")
    time_index = _projection_time_column_index(columns, time_column, size(data, 2))
    temperature_indices = _projection_temperature_column_indices(columns, temperature_columns, size(data, 2), time_index)
    forcings = []
    for temperature_index in temperature_indices
        name = columns === nothing ? "temperature_$(temperature_index)" : columns[temperature_index]
        push!(forcings, _projection_from_columns(data, time_index, temperature_index, time_zero, extrapolation, name))
    end
    return forcings
end


# --------------------------------------------------------------------------- #
# prepare_overshoots / prepare_temperature_inputs
# --------------------------------------------------------------------------- #

"""Grid axis: `arange(lo, hi + step/2, step)` (matches the Python `_axis`)."""
function _axis(lo::Float64, hi::Float64, step::Float64)
    stop = hi + step / 2
    vals = Float64[]
    x = lo
    while x < stop
        push!(vals, x)
        x += step
    end
    return vals
end

"""Map a unit-cube sample onto a range: `lo + x*(hi - lo)`."""
_sample(lo::Float64, hi::Float64, x::Float64) = lo + x * (hi - lo)

"""
    prepare_overshoots(cfg) -> (T_0s, T_lims, T_peaks, t_convs)

Sample overshoot parameters for the given `OvershootConfig` (flat / random / grid).
"""
function prepare_overshoots(cfg)
    if cfg.overshoot_mode == "flat"
        T_lims = _axis(cfg.T_lim[1], cfg.T_lim[2], cfg.T_lim_step)
        T_peaks = copy(T_lims)
        T_0s = copy(T_lims)
        t_convs = zeros(length(T_lims))
    elseif cfg.overshoot_mode == "random"
        n = cfg.n_overshoots
        lhc_distr = lhs(3, n; seed = cfg.seed)
        T_peaks = [round(_sample(cfg.T_peak[1], cfg.T_peak[2], lhc_distr[i, 1]); digits = cfg.T_peak_decimals) for i in 1:n]
        T_lims = [round(_sample(cfg.T_lim[1], cfg.T_lim[2], lhc_distr[i, 2]); digits = cfg.T_lim_decimals) for i in 1:n]
        t_convs = [round(_sample(cfg.t_conv[1], cfg.t_conv[2], lhc_distr[i, 3]); digits = cfg.t_conv_decimals) for i in 1:n]
        T_0s = fill(cfg.T_0, n)
    elseif cfg.overshoot_mode == "grid"
        T_peaks_grid = _axis(cfg.T_peak[1], cfg.T_peak[2], cfg.T_peak_step)
        T_lims_grid = _axis(cfg.T_lim[1], cfg.T_lim[2], cfg.T_lim_step)
        t_convs_grid = _axis(cfg.t_conv[1], cfg.t_conv[2], cfg.t_conv_step)
        T_peaks = Float64[]
        T_lims = Float64[]
        t_convs = Float64[]
        for tp in T_peaks_grid, tl in T_lims_grid, tc in t_convs_grid
            push!(T_peaks, tp)
            push!(T_lims, tl)
            push!(t_convs, tc)
        end
        T_0s = fill(cfg.T_0, length(T_peaks))
    else
        error("Invalid mode '$(cfg.overshoot_mode)'. Must be 'flat', 'random' or 'grid'.")
    end
    return T_0s, T_lims, T_peaks, t_convs
end

"""Build temperature inputs (dicts with T_peak/T_lim/t_conv/forcing) from overshoot samples."""
function prepare_overshoot_inputs(cfg)
    T_0s, T_lims, T_peaks, t_convs = prepare_overshoots(cfg)
    inputs = []
    for (T0, Tpeak, Tlim, tconv) in zip(T_0s, T_peaks, T_lims, t_convs)
        R, mu0, mu1 = fit_parameters(T0, Tpeak, Tlim, tconv)
        push!(inputs, TemperatureInput(Tpeak, Tlim, tconv, OvershootForcing(T0, Tlim, R, mu0, mu1)))
    end
    return inputs
end


"""Build temperature inputs from projection files (forcing mode)."""
function prepare_projection_inputs(cfg)
    paths = projection_paths(cfg)
    inputs = []
    for path in paths
        projections = load_projection_forcings(path;
                                               time_column = cfg.time_column,
                                               temperature_columns = cfg.temperature_column,
                                               time_zero = cfg.time_zero,
                                               extrapolation = cfg.extrapolation)
        for projection in projections
            # quirk: t_conv carries the file-stem suffix (e.g. "HL")
            stem = splitext(basename(path))[1]
            t_conv = stem[max(1, end - 1):end]
            push!(inputs, TemperatureInput(projection.T_peak, projection.T_lim, t_conv, projection.forcing))
        end
    end
    return inputs
end

"""List projection files for a `ForcingConfig` (file or directory)."""
function projection_paths(cfg)
    path = cfg.projection_path
    if isfile(path)
        return [path]
    end
    if isdir(path)
        paths = readdir(path; join = true)
        paths = filter(p -> occursin(r"\.(csv|txt|tsv|dat)$", lowercase(p)), paths)
        if !isempty(paths)
            return sort(paths)
        end
    end
    error("No forcing projection files found at '$path'. Set ForcingConfig.projection_path to a file or a directory containing csv/txt/tsv/dat projections.")
end

"""Dispatch to overshoot or projection temperature inputs."""
function prepare_temperature_inputs(run, overshoot_cfg, forcing_cfg)
    if run.temperature_trajectory_kind == "overshoot"
        return prepare_overshoot_inputs(overshoot_cfg)
    elseif run.temperature_trajectory_kind == "forcing"
        return prepare_projection_inputs(forcing_cfg)
    else
        error("temperature_trajectory_kind must be 'overshoot' or 'forcing', not '$(run.temperature_trajectory_kind)'.")
    end
end


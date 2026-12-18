# Interaction calibration: maps probability factors (pf) to interaction factors
# via the calibration table `calibrations/interaction_calibration.csv`.
#
# The CSV has a two-level header: row 1 = interaction names, row 2 = axis
# (pf / interaction_fac). Missing cells are dropped, and each interaction's
# (pf, fac) pairs are sorted by pf for interpolation (matching the Python
# `_load_calibration`).

const DEFAULT_CALIBRATION_PATH = joinpath(@__DIR__, "..", "..", "calibrations", "interaction_calibration.csv")

const _CALIBRATION = Ref{Dict{String,Tuple{Vector{Float64},Vector{Float64}}}}()

"""Load the interaction calibration table from a CSV file."""
function load_calibration(path::String)
    lines = readlines(path)
    length(lines) >= 2 || error("calibration CSV too short: $path")
    header1 = split(strip(lines[1]), ',')
    header2 = split(strip(lines[2]), ',')
    names = String[]
    pf_cols = Int[]
    fac_cols = Int[]
    for j in 2:length(header1)
        h2 = strip(header2[j])
        if h2 == "pf"
            push!(names, strip(header1[j]))
            push!(pf_cols, j)
        elseif h2 == "interaction_fac"
            push!(fac_cols, j)
        end
    end
    table = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    for (k, name) in enumerate(names)
        pf = Float64[]
        fac = Float64[]
        for line in lines[3:end]
            vals = split(strip(line), ',')
            if length(vals) >= max(pf_cols[k], fac_cols[k])
                p = tryparse(Float64, strip(vals[pf_cols[k]]))
                f = tryparse(Float64, strip(vals[fac_cols[k]]))
                if p !== nothing && f !== nothing
                    push!(pf, p)
                    push!(fac, f)
                end
            end
        end
        order = sortperm(pf)
        table[name] = (pf[order], fac[order])
    end
    return table
end

"""Get the calibration table, loading it on first use."""
function calibration_table()
    if !isassigned(_CALIBRATION)
        _CALIBRATION[] = load_calibration(DEFAULT_CALIBRATION_PATH)
    end
    return _CALIBRATION[]
end

"""Set the calibration table explicitly (used by tests)."""
function init_calibration!(path::String)
    _CALIBRATION[] = load_calibration(path)
    return nothing
end

"""Linear interpolation with endpoint clamping (matches `np.interp`)."""
function interp_linear(x::Float64, xp::Vector{Float64}, fp::Vector{Float64})
    if x <= xp[1]
        return fp[1]
    end
    if x >= xp[end]
        return fp[end]
    end
    i = searchsortedlast(xp, x)
    t = (x - xp[i]) / (xp[i + 1] - xp[i])
    return fp[i] + t * (fp[i + 1] - fp[i])
end

"""Interpolate the interaction factor for parameter `name` (e.g. `pf_WAIS_to_AMOC`)."""
function pf_to_interaction(e_p::Dict{String,Float64}, name::String)
    key = name[4:end]  # strip "pf_"
    pf, fac = calibration_table()[key]
    return interp_linear(e_p[name], pf, fac)
end

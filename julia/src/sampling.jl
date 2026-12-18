# Ensemble sampling.
#
# Mirrors `start_ensemble/latin_probability_distribution.py`:
#   - `lhs`: Latin hypercube sample on the unit cube.
#   - `sobol`: (digit-shift scrambled) Sobol sequence on the unit cube.
#   - `sample_parameters`: scale unit-cube samples to the earth-system parameter
#     ranges. `mode="lhs"` returns `n_samples` rows; `mode="sobol"` returns the
#     Saltelli design `[A; B; AB_1; ...; AB_k; AB_G1; ...; AB_Gm]` for first- and
#     total-order Sobol indices, plus a design-info dict.
#
# The exact sample values do not match scipy's (different RNG/sequence), but the
# design structure and scaling are equivalent.

"""
    lhs(n_dims, n_samples; seed=nothing) -> (n_samples, n_dims) matrix

Latin hypercube sample on the unit cube. Each column is a random permutation of
stratified intervals.
"""
function lhs(n_dims::Int, n_samples::Int; seed = nothing)
    rng = seed === nothing ? Random.default_rng() : Random.MersenneTwister(seed)
    X = zeros(n_samples, n_dims)
    for d in 1:n_dims
        perm = randperm(rng, n_samples)
        for i in 1:n_samples
            X[i, d] = (perm[i] - 1 + rand(rng)) / n_samples
        end
    end
    return X
end

"""
    sobol(n_dims, n_samples; seed=nothing) -> (n_samples, n_dims) matrix

Sobol sequence on the unit cube with a random digital-shift scramble.
"""
function sobol(n_dims::Int, n_samples::Int; seed = nothing)
    rng = seed === nothing ? Random.default_rng() : Random.MersenneTwister(seed)
    s = Sobol.SobolSeq(n_dims)
    shift = [rand(rng, UInt32) for _ in 1:n_dims]
    X = zeros(n_samples, n_dims)
    for i in 1:n_samples
        x = Sobol.next!(s)
        for d in 1:n_dims
            bits = floor(UInt32, x[d] * 2.0^32)
            X[i, d] = Float64(bits ⊻ shift[d]) / 2.0^32
        end
    end
    return X
end

"""Scale unit-cube points to parameter ranges (`pf_*` log-scaled, others linear)."""
function _scale(points::Matrix{Float64}, names::Vector{String}, limits::Dict{String,Vector{Float64}})
    n, k = size(points)
    scaled = zeros(n, k)
    for (j, name) in enumerate(names)
        lo, hi = limits[name]
        if startswith(name, "pf")
            llo = log10(lo)
            hhi = log10(hi)
            for i in 1:n
                scaled[i, j] = 10.0^(llo + points[i, j] * (hhi - llo))
            end
        else
            for i in 1:n
                scaled[i, j] = lo + points[i, j] * (hi - lo)
            end
        end
    end
    return scaled
end

"""
    default_groups(names; elements=("GIS", "WAIS", "AMOC"), types=true)

Parameter groups for grouped Sobol indices: `element_<E>` (limits, time and
outgoing links of element E) plus `all_pf` / `all_limits` / `all_time`.
"""
function default_groups(names::Vector{String}; elements = ("GIS", "WAIS", "AMOC"), types::Bool = true)
    groups = Dict{String,Vector{String}}()
    for element in elements
        members = [n for n in names
                   if n == "limits_$(element)" || n == "$(element)_time" || startswith(n, "pf_$(element)_to_")]
        if !isempty(members)
            groups["element_$(element)"] = members
        end
    end
    if types
        groups["all_pf"] = [n for n in names if startswith(n, "pf_")]
        groups["all_limits"] = [n for n in names if startswith(n, "limits_")]
        groups["all_time"] = [n for n in names if endswith(n, "_time")]
    end
    return groups
end

"""Validate group definitions; returns a `Dict{String,Vector{String}}`."""
function _validated_groups(groups, names::Vector{String})
    if groups === nothing
        return Dict{String,Vector{String}}()
    end
    if groups isa String
        groups == "default" || error("groups must be 'default', nothing or a Dict{String,Vector{String}}.")
        return default_groups(names)
    end
    g = Dict{String,Vector{String}}()
    for (name, members) in groups
        name in names && error("Group name '$name' collides with a parameter name.")
        name == "dummy" && error("Group name 'dummy' collides with the dummy parameter.")
        isempty(members) && error("Group '$name' must have at least one member.")
        length(unique(members)) == length(members) || error("Group '$name' must list unique parameters.")
        unknown = [m for m in members if !(m in names)]
        isempty(unknown) || error("Group '$name' lists unknown parameters: $unknown")
        g[name] = collect(members)
    end
    return g
end


"""
    sample_parameters(n_samples, limits; mode="lhs", n_base=4096, dummy=true,
                      seed=nothing, groups="default") -> (matrix, info)

Sample the earth-system parameters. `limits` maps parameter names to `[lo, hi]`.

- `mode="lhs"`: Latin hypercube, `n_samples` rows; `info` is `nothing`.
- `mode="sobol"`: Saltelli design for first- and total-order indices, optionally
  with group blocks. Rows are ordered `[A; B; AB_1; ...; AB_k; AB_G1; ...; AB_Gm]`,
  each block `n_base` rows. `info` describes the design.
"""
function sample_parameters(n_samples::Int, limits::Dict{String,Vector{Float64}};
                           mode::String = "lhs", n_base::Int = 4096, dummy::Bool = true,
                           seed = nothing, groups = "default")
    names = sort(collect(keys(limits)))
    k = length(names)

    if mode == "lhs"
        points = lhs(k, n_samples; seed = seed)
        return _scale(points, names, limits), nothing
    end

    mode == "sobol" || error("mode must be 'lhs' or 'sobol', not '$mode'.")

    group_defs = _validated_groups(groups, names)
    k_tot = k + (dummy ? 1 : 0)
    all_names = dummy ? vcat(names, ["dummy"]) : names
    column = Dict(name => i for (i, name) in enumerate(all_names))
    m = Int(round(log2(n_base)))
    2^m == n_base || error("n_base must be a power of 2.")

    base = sobol(2 * k_tot, n_base; seed = seed)
    A = base[:, 1:k_tot]
    B = base[:, k_tot+1:2*k_tot]

    blocks = [A, B]
    for i in 1:k_tot
        ABi = copy(A)
        ABi[:, i] = B[:, i]
        push!(blocks, ABi)
    end
    for (gname, members) in group_defs
        idx = [column[m] for m in members]
        ABg = copy(A)
        ABg[:, idx] = B[:, idx]
        push!(blocks, ABg)
    end
    unit = vcat(blocks...)

    scaled = _scale(unit[:, 1:k], names, limits)
    info = Dict{String,Any}(
        "mode" => "sobol",
        "n_base" => n_base,
        "k" => k_tot,
        "k_model" => k,
        "dummy" => dummy,
        "parameter_names" => names,
        "names" => all_names,
        "groups" => group_defs,
        "group_names" => collect(keys(group_defs)),
        "block_order" => vcat(["A", "B"], ["AB_$(n)" for n in all_names], ["AB_$(g)" for g in keys(group_defs)]),
        "n_rows" => n_base * (k_tot + 2 + length(group_defs)),
    )
    return scaled, info
end

"""Write a sample matrix to a CSV file with a parameter-name header."""
function write_samples(path::String, matrix::Matrix{Float64}, names::Vector{String})
    open(path, "w") do io
        println(io, join(names, ","))
        for i in 1:size(matrix, 1)
            println(io, join(string.(matrix[i, :]), ","))
        end
    end
    return nothing
end


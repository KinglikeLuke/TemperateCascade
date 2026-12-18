# Earth-system network (after Kriegler et al., 2009).
#
# Mirrors `earth_sys/build_earth.py`. The network has 9 cusp-like elements and
# 19 couplings (2 derivative couplings GIS/WAIS -> AMOC, 17 linear couplings).

"""All simulated components, in the order used by the Python `COMPONENTS`."""
const COMPONENTS = ["GIS", "AMOC", "WAIS", "Amazonas", "REEF", "AWSI", "PERM", "WAM", "NINO"]

"""Node insertion order in `earth_elements` (determines result row order)."""
const NODE_ORDER = ["GIS", "AMOC", "WAIS", "Amazonas", "REEF", "WAM", "AWSI", "PERM", "NINO"]

"""
    earth_elements(e_p, temp) -> (builder, nodes)

Create the 9 tipping elements. `e_p` is the earth-parameter dict, `temp` the
temperature function. Returns a `NetworkBuilder` and a `Dict` mapping component
names to node indices.
"""
function earth_elements(e_p::Dict{String,Float64}, temp)
    b = NetworkBuilder(temp)
    nodes = Dict{String,Int}()
    # bistable elements: dx/dt = (-x^3 + x)/tau + c(t), c(t) = slope*max(T(t), 0)
    for t_e in ("GIS", "AMOC", "WAIS", "Amazonas", "REEF", "WAM")
        tau = e_p["$(t_e)_time"]
        lim = e_p["limits_$(t_e)"]
        slope = sqrt(4 / 27) / lim / tau
        nodes[t_e] = add_element!(b, TCusp(-1.0 / tau, 1.0 / tau, slope, 0.0))
    end
    # monostable elements: dx/dt = (-x^3 - x)/tau + c(t), c(t) = slope*max(T(t) - lim, 0)
    for t_e in ("AWSI", "PERM", "NINO")
        tau = e_p["$(t_e)_time"]
        lim = e_p["limits_$(t_e)"]
        slope = 2.0 / lim / tau
        nodes[t_e] = add_element!(b, TCusp(-1.0 / tau, -1.0 / tau, slope, lim))
    end
    return b, nodes
end

"""
    earth_network(e_p, temp, strength, kk0, kk1, kk2) -> (builder, nodes)

Build the full earth network with all couplings. `kk0/kk1/kk2` are accepted for
API compatibility (the current Python code passes them through but they no longer
switch couplings).
"""
function earth_network(e_p::Dict{String,Float64}, temp, strength::Float64, kk0::Int, kk1::Int, kk2::Int)
    b, nodes = earth_elements(e_p, temp)
    for key in keys(e_p)
        if startswith(key, "pf")
            parts = split(key, "_")
            cause = parts[2]
            effect = parts[4]
            if !haskey(nodes, cause) || !haskey(nodes, effect)
                continue
            end
            fac = pf_to_interaction(e_p, key)
            if (cause == "WAIS" || cause == "GIS") && effect == "AMOC"
                s = (e_p["$(cause)_time"] / e_p["$(effect)_time"]) * strength * fac
                add_coupling!(b, nodes[cause], nodes[effect], CuspDerivativeCoupling(s))
            else
                s = (1.0 / e_p["$(effect)_time"]) * strength * fac
                add_coupling!(b, nodes[cause], nodes[effect], LinearCoupling(s, -1.0))
            end
        end
    end
    return b, nodes
end

"""
    intervene_in_network(b, nodes, intervention, state) -> (builder, initial_state)

Perform a do-intervention: replace the element and remove its incoming edges.
`state` is -1 (untipped), 0 (no intervention) or +1 (tipped). For GIS/WAIS tipped,
the element is replaced by a constant-c cusp (c = 1.5*sqrt(4/27)/tau).
"""
function intervene_in_network(b::NetworkBuilder, nodes::Dict{String,Int}, intervention::String, state::Float64)
    n = length(b.elements)
    initial_state = fill(-1.0, n)
    if state == 0
        return b, initial_state
    end
    idx = nodes[intervention]
    if (intervention == "WAIS" || intervention == "GIS") && state == 1
        el = b.elements[idx + 1]
        tau = -1.0 / el.a
        b.elements[idx + 1] = Cusp(-1.0 / tau, 1.0 / tau, 1.5 * sqrt(4 / 27) / tau)
    else
        b.elements[idx + 1] = StateIntervention()
        initial_state[idx + 1] = state
    end
    # remove incoming edges to the intervened element
    filter!(c -> c[2] != idx, b.couplings)
    return b, initial_state
end

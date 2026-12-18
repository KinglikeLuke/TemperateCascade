# Compiled tipping network.
#
# The Python implementation stores per-element/per-coupling closures and evaluates
# them through Python function calls on every RHS evaluation. Here the network is
# compiled once into flat arrays and matrices; the RHS is a tight, allocation-free
# loop. The temperature function is evaluated once per RHS call and shared by all
# dynamic elements (the Python code evaluates it ~9x per call through memoised
# closures).

"""
    Network{T}

Compiled tipping network. `T` is the temperature-function type.

Fields:
- `a`, `b`, `c_const`: cusp coefficients `dx/dt = a*x^3 + b*x + c`.
- `dyn`, `slope`, `x1`: for dynamic elements `c(t) = slope * max(T(t) - x1, 0)`.
- `generic_idx`, `generic_f`, `generic_jac`: non-cusp elements (function pointers).
- `L`, `L_off`: linear couplings `du[to] += L[to,from]*u[from] - L_off[to]`.
- `D`: derivative couplings `du += D*du`.
- `gc_*`: generic couplings (function pointers).
- `temp`: temperature function `t -> T`.
"""
struct Network{T}
    n::Int
    a::Vector{Float64}
    b::Vector{Float64}
    c_const::Vector{Float64}
    dyn::BitVector
    slope::Vector{Float64}
    x1::Vector{Float64}
    generic_idx::Vector{Int}
    generic_f::Vector{Function}
    generic_jac::Vector{Function}
    L::Matrix{Float64}
    L_off::Vector{Float64}
    has_L::Bool
    D::Matrix{Float64}
    has_D::Bool
    gc_from::Vector{Int}
    gc_to::Vector{Int}
    gc_dxdt::Vector{Function}
    gc_jac::Vector{Function}
    gc_jac_diag::Vector{Function}
    temp::T
end

"""
    NetworkBuilder(temp)

Mutable builder for a tipping network. Elements and couplings are added with
`add_element!` / `add_coupling!`; `compile` turns it into a `Network`.
"""
mutable struct NetworkBuilder{T}
    elements::Vector{TippingElement}
    couplings::Vector{Tuple{Int,Int,Coupling}}
    temp::T
end

NetworkBuilder(temp) = NetworkBuilder(TippingElement[], Tuple{Int,Int,Coupling}[], temp)

"""Add an element; returns its node index (0-based like the Python networkx graph)."""
function add_element!(b::NetworkBuilder, el::TippingElement)
    push!(b.elements, el)
    return length(b.elements) - 1
end

"""Add a directed coupling from `from` to `to`."""
function add_coupling!(b::NetworkBuilder, from::Int, to::Int, cpl::Coupling)
    push!(b.couplings, (from, to, cpl))
    return nothing
end

"""Compile the builder into a flat `Network`."""
function compile(b::NetworkBuilder)
    n = length(b.elements)
    a = zeros(n)
    bv = zeros(n)
    c_const = zeros(n)
    dyn = falses(n)
    slope = zeros(n)
    x1 = zeros(n)
    gidx = Int[]
    gf = Function[]
    gj = Function[]
    for (i, el) in enumerate(b.elements)
        if el isa Cusp
            a[i] = el.a
            bv[i] = el.b
            c_const[i] = el.c
        elseif el isa TCusp
            a[i] = el.a
            bv[i] = el.b
            dyn[i] = true
            slope[i] = el.slope
            x1[i] = el.x1
        elseif el isa StateIntervention
            # dx/dt = 0: a = b = c = 0
        elseif el isa GenericElement
            push!(gidx, i)
            push!(gf, el.f)
            push!(gj, el.jac)
        else
            error("Unknown element type $(typeof(el))")
        end
    end

    L = zeros(n, n)
    L_off = zeros(n)
    D = zeros(n, n)
    gc_from = Int[]
    gc_to = Int[]
    gc_dxdt = Function[]
    gc_jac = Function[]
    gc_jac_diag = Function[]
    for (from, to, cpl) in b.couplings
        if cpl isa LinearCoupling
            L[to + 1, from + 1] = cpl.strength
            L_off[to + 1] += cpl.strength * cpl.x0
        elseif cpl isa CuspDerivativeCoupling
            D[to + 1, from + 1] = cpl.strength
        elseif cpl isa GenericCoupling
            push!(gc_from, from)
            push!(gc_to, to)
            push!(gc_dxdt, cpl.dxdt)
            push!(gc_jac, cpl.jac)
            push!(gc_jac_diag, cpl.jac_diag)
        else
            error("Unknown coupling type $(typeof(cpl))")
        end
    end

    return Network(n, a, bv, c_const, dyn, slope, x1,
                   gidx, gf, gj,
                   L, L_off, any(!iszero, L), D, any(!iszero, D),
                   gc_from, gc_to, gc_dxdt, gc_jac, gc_jac_diag,
                   b.temp)
end
"""Solver parameters: the compiled network plus scratch buffers for the RHS/Jacobian."""
struct SimParams{T}
    net::Network{T}
    scratch::Vector{Float64}
    scratchJ::Matrix{Float64}
end

SimParams(net::Network) = SimParams(net, zeros(net.n), zeros(net.n, net.n))

"""In-place RHS `du/dt = f(u, p, t)` for the compiled network."""
function f!(du, u, p::SimParams, t)
    net = p.net
    T = net.temp(t)
    @inbounds for i in 1:net.n
        c = net.c_const[i]
        if net.dyn[i]
            # c(t) = slope*(T - x1) if T >= 0 else 0  (matches make_CUSPc)
            c = T >= 0.0 ? net.slope[i] * (T - net.x1[i]) : 0.0
        end
        du[i] = net.a[i] * u[i]^3 + net.b[i] * u[i] + c
    end
    for (k, i) in enumerate(net.generic_idx)
        du[i] = net.generic_f[k](t, u[i])
    end
    if net.has_L
        @inbounds for i in 1:net.n
            s = 0.0
            for j in 1:net.n
                s += net.L[i, j] * u[j]
            end
            du[i] += s - net.L_off[i]
        end
    end
    for (k, v) in enumerate(net.gc_to)
        uu = net.gc_from[k]
        du[v + 1] += net.gc_dxdt[k](t, u[uu + 1], u[v + 1])
    end
    if net.has_D
        @inbounds for i in 1:net.n
            s = 0.0
            for j in 1:net.n
                s += net.D[i, j] * du[j]
            end
            p.scratch[i] = s
        end
        @inbounds for i in 1:net.n
            du[i] += p.scratch[i]
        end
    end
    return nothing
end

"""In-place Jacobian `J = df/du` for the compiled network."""
function jac!(J, u, p::SimParams, t)
    net = p.net
    J .= net.L
    @inbounds for i in 1:net.n
        J[i, i] = 3 * net.a[i] * u[i]^2 + net.b[i]
    end
    for (k, i) in enumerate(net.generic_idx)
        J[i, i] = net.generic_jac[k](t, u[i])
    end
    for (k, v) in enumerate(net.gc_to)
        uu = net.gc_from[k]
        J[v + 1, uu + 1] = net.gc_jac[k](t, u[uu + 1], u[v + 1])
        J[v + 1, v + 1] += net.gc_jac_diag[k](t, u[uu + 1], u[v + 1])
    end
    if net.has_D
        @inbounds for i in 1:net.n
            for j in 1:net.n
                s = 0.0
                for k in 1:net.n
                    s += net.D[i, k] * J[k, j]
                end
                p.scratchJ[i, j] = s
            end
        end
        J .+= p.scratchJ
    end
    return nothing
end


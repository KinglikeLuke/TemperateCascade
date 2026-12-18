# Tipping element types.
#
# The earth-system network only uses cusp-like elements (constant or dynamic c).
# `GenericElement` covers any other dynamics through explicit function pointers.

abstract type TippingElement end

"""dx/dt = a*x^3 + b*x + c with constant c."""
struct Cusp <: TippingElement
    a::Float64
    b::Float64
    c::Float64
end

"""dx/dt = a*x^3 + b*x + c(t) with c(t) = slope * max(T(t) - x1, 0)."""
struct TCusp <: TippingElement
    a::Float64
    b::Float64
    slope::Float64
    x1::Float64
end

"""dx/dt = 0 (do-intervention pinning an element to a fixed state)."""
struct StateIntervention <: TippingElement end

"""Arbitrary element dynamics via function pointers: dx/dt = f(t, x)."""
struct GenericElement <: TippingElement
    f::Function
    jac::Function
end

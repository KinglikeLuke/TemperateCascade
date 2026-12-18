# Coupling types.
#
# The earth network only uses linear and derivative couplings. `GenericCoupling`
# covers any other coupling through explicit function pointers.

abstract type Coupling end

"""dxdt_cpl = strength * (x_from - x0); jac_cpl = strength."""
struct LinearCoupling <: Coupling
    strength::Float64
    x0::Float64
end
LinearCoupling(strength::Real) = LinearCoupling(strength, -1.0)

"""Derivative coupling: adds strength * f[from] to f[to] (and J[from, :] to J[to, :])."""
struct CuspDerivativeCoupling <: Coupling
    strength::Float64
end

"""Arbitrary coupling via function pointers."""
struct GenericCoupling <: Coupling
    dxdt::Function     # (t, x_from, x_to) -> coupling term
    jac::Function      # (t, x_from, x_to) -> d/dx_from
    jac_diag::Function # (t, x_from, x_to) -> d/dx_to
end

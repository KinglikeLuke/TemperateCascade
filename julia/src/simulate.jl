# Network simulation: ODE integration with tipping-time event detection.
#
# Mirrors `simulate_network` in the Python main. The events are non-terminal:
# each element's first crossing of 0 is recorded, and integration continues to
# `duration`. The `total` row is always 0 (matching the current Python code).

"""
    simulate_network(net, initial_state, duration, saved_times; solver, abstol, reltol)
        -> (state_results, tip_times)

Integrate the network over `[0, duration]`, saving states at `saved_times`.
`state_results` is `(n+1, length(saved_times))` (last row = `total`, all zeros).
`tip_times` is a length-`n` vector of first-crossing times (NaN if never crossed).
"""
function simulate_network(net::Network, initial_state::Vector{Float64}, duration::Float64,
                          saved_times::Vector{Float64};
                          solver = Rodas5P(autodiff = AutoFiniteDiff()), abstol::Float64 = 1e-6, reltol::Float64 = 1e-6)
    n = net.n
    params = SimParams(net)
    f_ode = ODEFunction(f!, jac = jac!)
    prob = ODEProblem(f_ode, initial_state, (0.0, duration), params)
    cb, tip_times = make_tip_callback(n)
    sol = solve(prob, solver; abstol = abstol, reltol = reltol, saveat = saved_times, callback = cb)
    # The callback appends its event times to sol.t, so extract the states at the
    # requested saved_times explicitly (they are exact step points thanks to saveat).
    states = hcat([sol(tt) for tt in saved_times]...)
    state_results = vcat(states, zeros(1, length(saved_times)))
    return state_results, tip_times
end

"""Build a non-terminal `VectorContinuousCallback` recording first crossings of 0."""
function make_tip_callback(n::Int)
    tip_times = fill(NaN, n)
    recorded = falses(n)
    function condition(out, u, p, t)
        @inbounds for i in 1:n
            out[i] = u[i]
        end
        return nothing
    end
    function affect!(integrator, idx)
        # idx is a length-n mask: idx[i] == 1 means condition i fired
        for i in eachindex(idx)
            if idx[i] == 1 && !recorded[i]
                recorded[i] = true
                tip_times[i] = integrator.t
            end
        end
        return nothing
    end
    cb = VectorContinuousCallback(condition, affect!, n)
    return cb, tip_times
end

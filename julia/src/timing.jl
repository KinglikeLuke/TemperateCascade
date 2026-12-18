# Timing calibration: converts sampled tipping times into absolute timescales.
#
# Mirrors `earth_sys/timing.py::individual_timescales`. For a fixed calibration
# temperature, the isolated cusp element has dx/dt = F(x, T)/tau, so its
# threshold-crossing time is linear in tau. One simulation per element with
# tau = 1 gives the base crossing time; then tau = sampled_time^2 / base_time.

"""Time for a single-element network to cross `threshold` from x = -1."""
function single_element_tip_time(net::Network, threshold::Float64; t_end::Float64 = 1e6)
    n = net.n
    params = SimParams(net)
    f_ode = ODEFunction(f!, jac = jac!)
    prob = ODEProblem(f_ode, [-1.0], (0.0, t_end), params)
    ttip = Ref(NaN)
    condition(u, t, integrator) = u[1] - threshold
    affect!(integrator) = (ttip[] = integrator.t; terminate!(integrator))
    cb = ContinuousCallback(condition, affect!)
    solve(prob, Rodas5P(); abstol = 1e-8, reltol = 1e-8, callback = cb)
    isnan(ttip[]) && error("Element did not cross threshold within the calibration window.")
    return ttip[]
end

"""
    individual_timescales(e_p; temp_offset=2.0) -> new_params

Calibrate absolute internal timescales for the sampled tipping times.
"""
function individual_timescales(e_p::Dict{String,Float64}; temp_offset::Float64 = 2.0)
    new_params = copy(e_p)
    for name in NODE_ORDER
        time_key = "$(name)_time"
        limit_key = "limits_$(name)"
        haskey(e_p, limit_key) || error("Missing required earth parameter: $limit_key")
        haskey(e_p, time_key) || error("Missing required earth parameter: $time_key")
        limit_temp = e_p[limit_key]
        calibration_temp = limit_temp + temp_offset
        # rebuild the element from e_p exactly as earth_elements does
        if name in ("GIS", "AMOC", "WAIS", "Amazonas", "REEF", "WAM")
            tau = e_p[time_key]
            lim = e_p[limit_key]
            slope = sqrt(4 / 27) / lim / tau
            el = TCusp(-1.0 / tau, 1.0 / tau, slope, 0.0)
        else
            tau = e_p[time_key]
            lim = e_p[limit_key]
            slope = 2.0 / lim / tau
            el = TCusp(-1.0 / tau, -1.0 / tau, slope, lim)
        end
        # set c to a constant: c = slope * (calibration_temp - x1)
        c_const = el.slope * (calibration_temp - el.x1)
        threshold = el.x1 == 0 ? 1.0 : 0.0
        b = NetworkBuilder(ConstantForcing(temp_offset))
        add_element!(b, Cusp(el.a, el.b, c_const))
        net = compile(b)
        base_time = single_element_tip_time(net, threshold)
        new_params[time_key] = e_p[time_key]^2 / base_time
    end
    return new_params
end

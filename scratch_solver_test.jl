using DifferentialEquations

# Single-element cusp ODE: dx/dt = -x^3 + x + c, c = 1.5*sqrt(4/27)
# Python reference (tight LSODA): state at t=2000 = 1.2146314609, tip time = 3.4490561698
c = 1.5 * sqrt(4 / 27)
f(u, p, t) = [-u[1]^3 + u[1] + c]
prob = ODEProblem(f, [-1.0], (0.0, 2000.0))

println("=== State at t=2000 (Python tight LSODA: 1.2146314609) ===")
for alg in (Rodas5P(), Rosenbrock23(), FBDF(), RadauIIA5(), KenCarp4(), ImplicitEuler())
    sol = solve(prob, alg, abstol=1e-10, reltol=1e-10)
    println(rpad(string(typeof(alg)), 20), " val=", sol.u[end][1], " tend=", sol.t[end], " nsteps=", length(sol.t))
end

println("=== Tip time via ContinuousCallback (Python tight LSODA: 3.4490561698) ===")
for alg in (Rodas5P(), Rosenbrock23(), FBDF(), RadauIIA5(), KenCarp4(), ImplicitEuler())
    ttip = Ref(NaN)
    condition(u, t, integrator) = u[1]
    affect!(integrator) = (ttip[] = integrator.t; terminate!(integrator))
    cb = ContinuousCallback(condition, affect!)
    sol = solve(prob, alg, abstol=1e-10, reltol=1e-10, callback=cb)
    println(rpad(string(typeof(alg)), 20), " ttip=", ttip[])
end

# Generate the shared benchmark input file (100 LHC rows, deterministic seed).
# Both the Python and Julia benchmarks read this exact file.
using TemperateCascade

const ROOT = dirname(@__DIR__)
const LIMITS_PATH = joinpath(ROOT, "start_ensemble", "limits.json")
const OUT_PATH = joinpath(ROOT, "benchmark", "benchmark_input.csv")

limits = TemperateCascade.load_limits(LIMITS_PATH)
mat, _ = TemperateCascade.sample_parameters(100, limits; mode = "lhs", seed = 42)
names = sort(collect(keys(limits)))
mkpath(dirname(OUT_PATH))
TemperateCascade.write_samples(OUT_PATH, mat, names)
println("wrote ", OUT_PATH, " (", size(mat, 1), " rows x ", size(mat, 2), " cols)")

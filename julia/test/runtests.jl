using Test
using TemperateCascade

@testset "TemperateCascade" begin
    include("test_units.jl")
    include("test_golden.jl")
end

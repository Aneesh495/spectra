using Test
using LinearAlgebra

# Exercise the actual standalone numerical utility source without loading any
# model, physical simulation, bridge, external package or dataset.
include(joinpath(@__DIR__, "..", "src", "core", "utils.jl"))

@testset "native log-sum-exp extended real controls" begin
    @test log_sum_exp(Float64[]) == -Inf
    @test log_sum_exp([-Inf, -Inf]) == -Inf
    @test log_sum_exp([Inf, 0.0]) == Inf
    @test log_sum_exp([Inf, Inf]) == Inf
    @test isnan(log_sum_exp([NaN, 0.0]))
    @test log_sum_exp([0.0, 0.0]) ≈ log(2.0)
    @test log_sum_exp([1000.0, 1000.0]) ≈ 1000.0 + log(2.0)
    @test log_sum_exp([-1000.0, -1000.0]) ≈ -1000.0 + log(2.0)
end

@testset "native polynomial arithmetic control" begin
    @test horner([1, 2, 3], 4) == 57
    @test horner(Int[], 4) == 0
end

include("test_persistence_topology.jl")
include("test_persistence_curve_cli.jl")

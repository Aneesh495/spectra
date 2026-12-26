using Test
using LinearAlgebra
include(joinpath(@__DIR__,"..","src","math","exact_projection_study.jl"))
include(joinpath(@__DIR__,"..","src","math","exact_projection_diagnostics.jl"))
using .ExactProjectionStudy
using .ExactProjectionDiagnostics

@testset "shared exact basis fits all synthetic outputs without repeated construction" begin
    A=[1 1 0;1 1 1;1 1 2]
    Y=[1 8 -1;2 5 1;4 2 -1]
    r=exact_multi_projection(A,Y)
    @test A*r.coefficients==r.fitted
    @test transpose(A)*r.residual==zeros(Int,3,3)
    independently=[exact_projection(A,Y[:,j]) for j in 1:3]
    @test r.fitted==hcat([x.fitted for x in independently]...)
    @test r.squared_errors==[x.squared_error for x in independently]
    @test r.work==r.basis.work+length(r.basis.pivots)*3
    @test r.work<sum(x.work for x in independently)
    @test exact_multi_projection(A,Y;max_work=r.work-1)===nothing
    @test exact_multi_projection(A,zeros(Int,3,0)).squared_errors==[]
end

@testset "exact feature ablation separates duplicate span from nonredundant direction" begin
    A=[1 1 0;1 1 1;1 1 2]
    y=[1,2,4]
    ab=exact_feature_ablation(A,y)
    @test ab.rank==2
    @test ab.baseline_error==1//6
    @test [e.increase for e in ab.effects]==[0,0,9//2]
    @test [e.rank for e in ab.effects]==[2,2,1]
    @test exact_feature_ablation(A,y;max_work=ab.work-1)===nothing
    @test exact_feature_ablation(A,y;max_work=ab.work).effects==ab.effects
end

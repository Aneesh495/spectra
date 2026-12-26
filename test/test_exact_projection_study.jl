using Test
using LinearAlgebra
include(joinpath(@__DIR__,"..","src","math","exact_projection_study.jl"))
using .ExactProjectionStudy

@testset "exact finite feature projection: 729 independent two-by-two controls" begin
    for a in Iterators.product(fill(-1:1,4)...), target in Iterators.product(-1:1,-1:1)
        A=reshape(collect(a),2,2)
        y=collect(target)
        r=exact_projection(A,y)
        determinant=A[1,1]*A[2,2]-A[2,1]*A[1,2]
        if determinant!=0
            expected=y
            rank=2
        elseif any(x->!iszero(x),A)
            u=A[:,findfirst(j->any(x->!iszero(x),A[:,j]),1:2)]
            expected=(sum(u.*y)//sum(u.*u))*u
            rank=1
        else
            expected=[0,0]
            rank=0
        end
        @test length(r.basis.pivots)==rank
        @test r.fitted==expected
        @test A*r.coefficients==r.fitted
        @test transpose(A)*r.residual==[0,0]
    end
end

@testset "exact finite feature regression and explicit work bounds" begin
    A=[1 0;1 1;1 2]; y=[1,2,4]
    r=exact_projection(A,y)
    @test r.coefficients==[5//6,3//2]
    @test r.residual==[1//6,-1//3,1//6]
    @test r.squared_error==1//6
    @test r.basis.vectors==A*r.basis.combinations
    @test exact_projection(A,y;max_work=r.work-1)===nothing
    @test exact_projection(A,y;max_work=r.work).fitted==r.fitted
    @test exact_projection(zeros(Int,3,0),y).squared_error==21
    @test_throws ArgumentError exact_projection([1.0;;],[2])
    @test_throws DimensionMismatch exact_projection(A,[1])
end

using Test
using LinearAlgebra
include(joinpath(@__DIR__,"..","src","math","exact_projection_study.jl"))
include(joinpath(@__DIR__,"..","src","math","exact_projection_verify.jl"))
using .ExactProjectionStudy
using .ExactProjectionVerification
const EPS=ExactProjectionStudy

@testset "independent exact projection verifier replays finite rank-deficient designs" begin
    for a in Iterators.product(fill(-1:1,4)...), y in Iterators.product(-1:1,-1:1)
        A=reshape(collect(a),2,2);target=collect(y)
        r=exact_projection(A,target)
        @test verify_exact_projection(A,target,r)
    end
end

@testset "projection certificate rejects omitted span, tampered coefficient and residual" begin
    A=[1 0;1 1;1 2]; y=[1,2,4]
    r=exact_projection(A,y)
    @test verify_exact_projection(A,y,r)
    b=r.basis
    short=EPS.OrthogonalStudyBasis(b.vectors[:,1:1],b.combinations[:,1:1],b.pivots[1:1],b.work)
    @test !verify_exact_projection(A,y,ExactProjection(short,r.coefficients,r.fitted,r.residual,r.squared_error,r.work))
    invalid=copy(r.coefficients); invalid[1]+=1
    @test !verify_exact_projection(A,y,ExactProjection(b,invalid,r.fitted,r.residual,r.squared_error,r.work))
    @test !verify_exact_projection(A,y,ExactProjection(b,r.coefficients,r.fitted,-r.residual,r.squared_error,r.work))
    @test !verify_exact_projection(A,y,ExactProjection(b,r.coefficients,r.fitted,r.residual,r.squared_error+1,r.work))
    for i in -4:4,j in -4:4
        w=projection_gap(A,y,r,[i,j])
        @test w.alternative==w.optimum+w.gap && w.gap>=0
        @test w.alternative==sum((A*[i,j]-y).^2)
    end
    @test projection_gap(A,y,r,r.coefficients).gap==0
end

@testset "detached projection work counters match independent pivot accounting" begin
    for A in ([1 0 1;0 0 1], [0 1 1;0 2 2], zeros(Int,2,3), zeros(Int,2,0))
        y=[1,2]
        p=exact_projection(A,y)
        b=p.basis
        expected=sum([1+count(i->i<j,b.pivots) for j in 1:size(A,2)])
        @test b.work==expected && p.work==expected+length(b.pivots)
        @test verify_exact_projection(A,y,p)
        modified=EPS.OrthogonalStudyBasis(b.vectors,b.combinations,b.pivots,b.work+1)
        @test !verify_exact_projection(A,y,ExactProjection(modified,p.coefficients,p.fitted,p.residual,p.squared_error,p.work+1))
        @test !verify_exact_projection(A,y,ExactProjection(b,p.coefficients,p.fitted,p.residual,p.squared_error,p.work+1))
    end
end

using Test
using LinearAlgebra
include(joinpath(@__DIR__,"..","src","math","exact_projection_study.jl"))
include(joinpath(@__DIR__,"..","src","math","exact_projection_verify.jl"))
include(joinpath(@__DIR__,"..","src","math","exact_projection_codec.jl"))
include(joinpath(@__DIR__,"..","src","math","exact_projection_diagnostics.jl"))
using .ExactProjectionStudy
using .ExactProjectionVerification
using .ExactProjectionCodec
using .ExactProjectionDiagnostics

@testset "canonical detached projection codec and independent verification" begin
    A=[1 0;1 1;1 2];y=[1,2,4]
    input=encode_projection_input(A,y)
    a,b=decode_projection_input(input)
    @test a==A && b==y
    status,certificate=projection_command("certify",input)
    @test status==0
    C,v,p=decode_projection_proof(certificate)
    @test certificate==encode_projection_proof(C,v,p)
    @test projection_command("verify",certificate)==(0,"verified rank=2 sse=1/6\n")
    forged=ExactProjection(p.basis,p.coefficients,p.fitted,-p.residual,p.squared_error,p.work)
    @test projection_command("verify",encode_projection_proof(C,v,forged))==(1,"rejected\n")
    @test projection_command("certify","PROJECTION1 1 1 2/2 1 1")== (1,"invalid\n")
    @test projection_command("certify","PROJECTION1 65 1")== (1,"invalid\n")
    @test projection_command("verify","PROJECTION-PROOF1 0 0")== (1,"invalid\n")
end

@testset "hard exact basis: 32 observations 16 features rank 8 and independent residual energy" begin
    H=[isodd(count_ones((i-1)&(j-1))) ? -1 : 1 for i in 1:32,j in 1:32]
    @test transpose(H)*H==32*Matrix{Int}(I,32,32)
    U=H[:,1:8]
    A=hcat(U,U[:,1:4]+2U[:,5:8],U[:,1:4]-U[:,5:8])
    known=U*collect(1:8)
    residual=3H[:,9]+2H[:,10]
    y=known+residual
    p=exact_projection(A,y)
    @test length(p.basis.pivots)==8
    @test p.fitted==known && p.residual==residual
    @test p.squared_error==416
    @test verify_exact_projection(A,y,p)
    multi=exact_multi_projection(A,hcat(y,-y,known))
    @test multi.squared_errors==[416,416,0]
    proof=encode_projection_proof(A,y,p)
    @test projection_command("verify",proof)==(0,"verified rank=8 sse=416\n")
    @test encode_projection_proof(decode_projection_proof(proof)...)==proof
    println("EXACT-PROJECTION-HARD rows=32 columns=16 rank=8 sse=416 proof_bytes=$(ncodeunits(proof))")
end

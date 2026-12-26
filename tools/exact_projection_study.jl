#!/usr/bin/env julia
include(joinpath(@__DIR__,"..","src","math","exact_projection_study.jl"))
include(joinpath(@__DIR__,"..","src","math","exact_projection_verify.jl"))
include(joinpath(@__DIR__,"..","src","math","exact_projection_codec.jl"))
using .ExactProjectionCodec
if length(ARGS)!=1
    println("usage: exact_projection_study.jl certify|verify")
    exit(1)
end
bytes=read(stdin,2_000_001)
if length(bytes)>2_000_000
    println("bounded")
    exit(2)
end
text=String(bytes)
if !isvalid(text)
    println("invalid")
    exit(1)
end
status,result=projection_command(ARGS[1],text)
print(result)
exit(status)

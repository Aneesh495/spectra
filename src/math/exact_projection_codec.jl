module ExactProjectionCodec
using ..ExactProjectionStudy
using ..ExactProjectionVerification
export encode_projection_input,decode_projection_input,encode_projection_proof,decode_projection_proof,projection_command

const EPS=ExactProjectionStudy
const Q=EPS.Q
const TEXT_LIMIT=2_000_000
mutable struct StudyReader
    tokens::Vector{SubString{String}}
    index::Int
end
function reader(text::AbstractString)
    0<ncodeunits(text)<=TEXT_LIMIT || throw(ArgumentError("bounded nonempty input required"))
    tokens=split(strip(String(text)))
    length(tokens)<=200_000 || throw(ArgumentError("token bound"))
    StudyReader(tokens,1)
end
function token(r::StudyReader)
    r.index<=length(r.tokens) || throw(ArgumentError("truncated study text"))
    value=r.tokens[r.index];r.index+=1;value
end
function natural(r::StudyReader,max)
    t=token(r);v=tryparse(Int,t)
    v!==nothing && 0<=v<=max && string(v)==t || throw(ArgumentError("invalid canonical natural"))
    v
end
qstring(x::Q) = denominator(x)==1 ? string(numerator(x)) : string(numerator(x),"/",denominator(x))
function rational(r::StudyReader)
    s=token(r)
    ncodeunits(s)<=2500 && occursin(r"^-?[0-9]+(/[0-9]+)?$",s) ||
        throw(ArgumentError("invalid rational token"))
    parts=split(s,'/')
    denominator_value=length(parts)==1 ? big(1) : parse(BigInt,parts[2])
    denominator_value>0 || throw(ArgumentError("invalid rational denominator"))
    v=parse(BigInt,parts[1])//denominator_value
    EPS.bounded(v) && qstring(v)==s || throw(ArgumentError("noncanonical or oversized rational"))
    v
end
function matrix(r::StudyReader,max_m=64,max_n=32)
    m=natural(r,max_m);n=natural(r,max_n)
    a=Matrix{Q}(undef,m,n)
    for i in 1:m,j in 1:n
        a[i,j]=rational(r)
    end
    a
end
vector(r::StudyReader,max=64) = Q[rational(r) for _ in 1:natural(r,max)]
finish(r::StudyReader) = r.index==length(r.tokens)+1 || throw(ArgumentError("trailing study text"))

function write_matrix(io,a)
    println(io,size(a,1)," ",size(a,2))
    for i in axes(a,1)
        println(io,join(qstring.(a[i,:])," "))
    end
end
function write_vector(io,v)
    println(io,length(v))
    println(io,join(qstring.(v)," "))
end

function encode_projection_input(a,y)
    design=EPS.validate_design(a);target=Vector{Q}(map(EPS.q,y))
    size(design,1)==length(target) && all(EPS.bounded,target) || throw(ArgumentError("invalid target"))
    io=IOBuffer();println(io,"PROJECTION1")
    write_matrix(io,design);write_vector(io,target)
    String(take!(io))
end
function decode_projection_input(text)
    r=reader(text);token(r)=="PROJECTION1" || throw(ArgumentError("invalid input version"))
    a=matrix(r);y=vector(r)
    size(a,1)==length(y) || throw(ArgumentError("target row mismatch"))
    finish(r);(a,y)
end
function encode_projection_proof(a,y,p::ExactProjection)
    io=IOBuffer();println(io,"PROJECTION-PROOF1")
    write_matrix(io,EPS.validate_design(a));write_vector(io,Vector{Q}(map(EPS.q,y)))
    b=p.basis
    write_matrix(io,b.vectors);write_matrix(io,b.combinations)
    println(io,length(b.pivots)," ",join(b.pivots," "))
    println(io,b.work)
    write_vector(io,p.coefficients);write_vector(io,p.fitted);write_vector(io,p.residual)
    println(io,qstring(p.squared_error)," ",p.work)
    String(take!(io))
end
function decode_projection_proof(text)
    r=reader(text);token(r)=="PROJECTION-PROOF1" || throw(ArgumentError("invalid proof version"))
    a=matrix(r);y=vector(r)
    size(a,1)==length(y) || throw(ArgumentError("target row mismatch"))
    v=matrix(r);c=matrix(r,32,32)
    pivots=Int[natural(r,32) for _ in 1:natural(r,32)]
    basis=EPS.OrthogonalStudyBasis(v,c,pivots,natural(r,4096))
    coeff=vector(r,32);fitted=vector(r);residual=vector(r)
    sse=rational(r);work=natural(r,4096)
    finish(r);(a,y,ExactProjection(basis,coeff,fitted,residual,sse,work))
end

"""Offline mathematical command. 0 certified/verified, 1 invalid/rejected,
2 bounded. No partial or approximate certificate is returned."""
function projection_command(command,text)
    try
        if command=="certify"
            a,y=decode_projection_input(text)
            p=exact_projection(a,y)
            p===nothing && return (2,"bounded\n")
            proof=encode_projection_proof(a,y,p)
            ncodeunits(proof)<=TEXT_LIMIT || return (2,"bounded\n")
            return (0,proof)
        elseif command=="verify"
            a,y,p=decode_projection_proof(text)
            verify_exact_projection(a,y,p) || return (1,"rejected\n")
            return (0,"verified rank=$(length(p.basis.pivots)) sse=$(qstring(p.squared_error))\n")
        else
            return (1,"usage: certify|verify\n")
        end
    catch err
        err isa ArgumentError || err isa DimensionMismatch || rethrow()
        return (1,"invalid\n")
    end
end
end

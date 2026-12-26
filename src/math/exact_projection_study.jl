module ExactProjectionStudy

export exact_projection, ExactProjection, exact_basis
const Q = Rational{BigInt}
const ZERO_Q = big(0)//big(1)
const ONE_Q = big(1)//big(1)

struct OrthogonalStudyBasis
    vectors::Matrix{Q}
    combinations::Matrix{Q}
    pivots::Vector{Int}
    work::Int
end
struct ExactProjection
    basis::OrthogonalStudyBasis
    coefficients::Vector{Q}
    fitted::Vector{Q}
    residual::Vector{Q}
    squared_error::Q
    work::Int
end

q(x::Integer) = big(x)//big(1)
q(x::Rational) = big(numerator(x))//big(denominator(x))
q(x) = throw(ArgumentError("exact integer or rational input required"))
bounded(x::Q) = ndigits(abs(numerator(x));base=2) <= 4096 &&
                ndigits(denominator(x);base=2) <= 4096
qdot(a,b) = sum((x*y for (x,y) in zip(a,b));init=ZERO_Q)

function validate_design(a)
    m,n=size(a)
    0 <= m <= 64 && 0 <= n <= 32 || throw(ArgumentError("design dimensions outside 64×32 bound"))
    result=Matrix{Q}(map(q,a))
    all(bounded,result) || throw(ArgumentError("coefficient outside 4096-bit bound"))
    return result
end

"""Exact Gram-Schmidt over Q, without normalization square roots.
Each nonzero orthogonal vector is an explicit combination of the original
columns. Return nothing when a finite work or coefficient bound is exhausted."""
function exact_basis(a::AbstractMatrix; max_work::Int=4096)
    0 <= max_work <= 4096 || throw(ArgumentError("invalid work bound"))
    design=validate_design(a)
    m,n=size(design)
    basis=Matrix{Q}(undef,m,0)
    combinations=Matrix{Q}(undef,n,0)
    pivots=Int[]
    work=0
    for j in 1:n
        work+=1
        work <= max_work || return nothing
        v=copy(design[:,j])
        c=fill(ZERO_Q,n); c[j]=ONE_Q
        for i in 1:size(basis,2)
            work+=1
            work <= max_work || return nothing
            u=basis[:,i]
            scale=qdot(v,u)/qdot(u,u)
            v=v-scale*u
            c=c-scale*combinations[:,i]
            all(bounded,v) && all(bounded,c) || return nothing
        end
        if any(x -> !iszero(x),v)
            basis=hcat(basis,v)
            combinations=hcat(combinations,c)
            push!(pivots,j)
        end
    end
    OrthogonalStudyBasis(basis,combinations,pivots,work)
end

"""Exact least-squares projection onto the supplied finite feature span.
A rank-deficient design has a unique fitted vector, but coefficients need
not be unique. This deterministic representative uses the selected basis.
The scoped result is not a physical or statistical generalization claim."""
function exact_projection(a::AbstractMatrix,y::AbstractVector; max_work::Int=4096)
    size(a,1)==length(y) || throw(DimensionMismatch("target length differs from rows"))
    design=validate_design(a)
    target=Vector{Q}(map(q,y))
    all(bounded,target) || throw(ArgumentError("target outside 4096-bit bound"))
    basis=exact_basis(design;max_work=max_work)
    basis===nothing && return nothing
    coeff=fill(ZERO_Q,size(design,2))
    fitted=fill(ZERO_Q,length(target))
    work=basis.work
    for i in 1:size(basis.vectors,2)
        work+=1
        work <= max_work || return nothing
        u=basis.vectors[:,i]
        scale=qdot(target,u)/qdot(u,u)
        fitted=fitted+scale*u
        coeff=coeff+scale*basis.combinations[:,i]
        all(bounded,fitted) && all(bounded,coeff) || return nothing
    end
    residual=target-fitted
    sse=qdot(residual,residual)
    all(bounded,residual) && bounded(sse) || return nothing
    ExactProjection(basis,coeff,fitted,residual,sse,work)
end
end

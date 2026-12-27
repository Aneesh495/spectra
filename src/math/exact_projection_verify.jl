module ExactProjectionVerification
using LinearAlgebra
using ..ExactProjectionStudy
export verify_exact_projection, projection_gap
const EPS=ExactProjectionStudy
const Q=EPS.Q

"""Independently check the supplied exact projection certificate.
No call to basis construction or the fitting routine. Orthogonal nonzero
vectors span the design exactly, and residual orthogonality proves the
minimum over the entire finite feature span."""
function verify_exact_projection(a::AbstractMatrix,y::AbstractVector,proof::ExactProjection)
    A=EPS.validate_design(a)
    size(A,1)==length(y) || return false
    target=Vector{Q}(map(EPS.q,y))
    all(EPS.bounded,target) || return false
    m,n=size(A)
    b=proof.basis
    r=length(b.pivots)
    0<=r<=min(m,n) || return false
    size(b.vectors)==(m,r) && size(b.combinations)==(n,r) || return false
    length(proof.coefficients)==n && length(proof.residual)==m &&
        length(proof.fitted)==m || return false
    issorted(b.pivots) && length(unique(b.pivots))==r &&
        all(i->1<=i<=n,b.pivots) || return false
    # Each pivot contributes one inner update for every later input column.
    # The detached work metadata must agree with that independent count.
    expected_basis_work=n+sum((n-j for j in b.pivots);init=0)
    b.work==expected_basis_work && proof.work==expected_basis_work+r || return false
    all(EPS.bounded,b.vectors) && all(EPS.bounded,b.combinations) &&
        all(EPS.bounded,proof.coefficients) && all(EPS.bounded,proof.fitted) &&
        all(EPS.bounded,proof.residual) && EPS.bounded(proof.squared_error) || return false
    A*b.combinations==b.vectors || return false
    for i in 1:r
        b.combinations[b.pivots[i],i]==EPS.ONE_Q || return false
        all(j->j in b.pivots[1:i] || iszero(b.combinations[j,i]),1:n) || return false
        dot(b.vectors[:,i],b.vectors[:,i])>0 || return false
        for j in 1:i-1
            iszero(dot(b.vectors[:,i],b.vectors[:,j])) || return false
        end
    end
    # Check the reverse span inclusion independently; rank metadata alone
    # would not detect an omitted independent feature direction.
    for v in eachcol(A)
        reconstruction=fill(EPS.ZERO_Q,m)
        for u in eachcol(b.vectors)
            reconstruction+=u*(dot(v,u)/dot(u,u))
        end
        reconstruction==v || return false
    end
    A*proof.coefficients==proof.fitted || return false
    target-proof.fitted==proof.residual || return false
    all(iszero,transpose(A)*proof.residual) || return false
    dot(proof.residual,proof.residual)==proof.squared_error
end

"""Pythagorean optimality witness against a specific alternative coefficient
vector. The gap is exact and nonnegative; it is not a statistical guarantee."""
function projection_gap(a::AbstractMatrix,y::AbstractVector,proof::ExactProjection,candidate::AbstractVector)
    verify_exact_projection(a,y,proof) || return nothing
    A=EPS.validate_design(a)
    length(candidate)==size(A,2) || throw(DimensionMismatch("candidate coefficient size"))
    x=Vector{Q}(map(EPS.q,candidate))
    all(EPS.bounded,x) || throw(ArgumentError("candidate outside coefficient bound"))
    yq=Vector{Q}(map(EPS.q,y))
    alternative=A*x
    diff=alternative-proof.fitted
    residual=yq-alternative
    objective=dot(residual,residual)
    gap=dot(diff,diff)
    all(EPS.bounded,alternative) && EPS.bounded(objective) && EPS.bounded(gap) || return nothing
    objective==proof.squared_error+gap || error("Pythagorean identity failed")
    (optimum=proof.squared_error,alternative=objective,gap=gap)
end
end

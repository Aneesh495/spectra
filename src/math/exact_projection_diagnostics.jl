module ExactProjectionDiagnostics
using ..ExactProjectionStudy

export exact_multi_projection, exact_feature_ablation
const EPS = ExactProjectionStudy
const Q = EPS.Q

struct MultiProjection
    basis::EPS.OrthogonalStudyBasis
    coefficients::Matrix{Q}
    fitted::Matrix{Q}
    residual::Matrix{Q}
    squared_errors::Vector{Q}
    work::Int
end

"""Fit multiple synthetic target columns using one exact basis.
The global work counter charges every basis construction and projection step."""
function exact_multi_projection(a::AbstractMatrix,y::AbstractMatrix;max_work::Int=4096)
    size(a,1)==size(y,1) || throw(DimensionMismatch("target row mismatch"))
    size(y,2)<=16 || throw(ArgumentError("at most 16 target columns"))
    design=EPS.validate_design(a)
    targets=Matrix{Q}(map(EPS.q,y))
    all(EPS.bounded,targets) || throw(ArgumentError("target outside coefficient bound"))
    basis=exact_basis(design;max_work=max_work)
    basis===nothing && return nothing
    coeff=fill(EPS.ZERO_Q,size(design,2),size(targets,2))
    fitted=fill(EPS.ZERO_Q,size(targets))
    work=basis.work
    for j in 1:size(targets,2),i in 1:size(basis.vectors,2)
        work+=1
        work<=max_work || return nothing
        u=basis.vectors[:,i]
        scale=EPS.qdot(targets[:,j],u)/EPS.qdot(u,u)
        fitted[:,j]=fitted[:,j]+scale*u
        coeff[:,j]=coeff[:,j]+scale*basis.combinations[:,i]
        all(EPS.bounded,fitted[:,j]) && all(EPS.bounded,coeff[:,j]) || return nothing
    end
    residual=targets-fitted
    errors=Q[EPS.qdot(residual[:,j],residual[:,j]) for j in 1:size(targets,2)]
    all(EPS.bounded,residual) && all(EPS.bounded,errors) || return nothing
    MultiProjection(basis,coeff,fitted,residual,errors,work)
end

"""Exact increase in residual squared error on deleting each labelled feature.
Zero may identify redundancy in the span, not statistical irrelevance.
A single operation budget covers the baseline and all reduced fits."""
function exact_feature_ablation(a::AbstractMatrix,y::AbstractVector;max_work::Int=4096)
    baseline=exact_projection(a,y;max_work=max_work)
    baseline===nothing && return nothing
    work=baseline.work
    effects=NamedTuple[]
    for j in 1:size(a,2)
        remaining=[i for i in 1:size(a,2) if i!=j]
        removed=exact_projection(a[:,remaining],y;max_work=max_work-work)
        removed===nothing && return nothing
        work+=removed.work
        increase=removed.squared_error-baseline.squared_error
        increase>=0 || error("exact projection nesting invariant failed")
        EPS.bounded(increase) || return nothing
        push!(effects,(feature=j,rank=length(removed.basis.pivots),increase=increase))
    end
    (baseline_error=baseline.squared_error,rank=length(baseline.basis.pivots),effects=effects,work=work)
end
end

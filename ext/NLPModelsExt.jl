#=
Author: Cooper Simpson

NLPModels extension.
=#
module NLPModelsExt

    using QuasiNewton: Objective, QuasiNewton
    using NLPModels: AbstractNLPModel, hprod!, obj, objgrad!, unconstrained

    function QuasiNewton.Objective(nlp::AbstractNLPModel{R}) where {R<:AbstractFloat}
        return Objective(nlp.meta.x0, nlp)
    end

    function QuasiNewton.Objective(x::AbstractVector{R}, nlp::AbstractNLPModel{R}) where {R<:AbstractFloat}
        unconstrained(nlp) ||
            throw(ArgumentError("QuasiNewton only supports unconstrained problems."))
        length(x) == nlp.meta.nvar ||
            throw(DimensionMismatch("Input vector has length $(length(x)), but model has $(nlp.meta.nvar) variables"))

        f = x -> obj(nlp, x)
        fg! = (g, x) -> first(objgrad!(nlp, x, g))
        hvp! = (w, v, u) -> hprod!(nlp, u, v, w)

        return Objective(x, f, fg!, hvp!)
    end

end

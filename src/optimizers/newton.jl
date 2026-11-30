#=
Author: Cooper Simpson

(Regularized/Damped) Newton.
=#

#########################################################
# Newton Optimizer
#########################################################

"""
(Regularized) Newton optimizer.

# Fields
- `solver::AbstractQuasiNewtonSolver`: Solver for computing the search direction
- `M::AbstractFloat`: Hessian regularization scaling
- `linesearch!::Function`: Linesearch function
- `η::AbstractFloat`: Stepsize
- `η₋::AbstractFloat`: Linesearch reduction factor
- `atol::AbstractFloat`: Absolute gradient tolerance
- `rtol::AbstractFloat`: Relative gradient tolerance
"""
mutable struct Newton{Q<:AbstractQuasiNewtonSolver, R<:AbstractFloat, F} <: AbstractQuasiNewtonOptimizer
    const solver::Q # search direction solver
    M::R # hessian regularization scaling
    const linesearch!::F # linesearch function
    const η::R # stepsize
    const η₋::R # linesearch reduction factor
    const atol::R # absolute gradient norm tolerance
    const rtol::R # relative gradient norm tolerance

    """
    Constructor for `Newton`.

    # Arguments
    - `dim::Int`: Problem dimension
    - `posdef::Bool`: Whether Hessian is positive definite (default: `false`)
    - `M::Float`: Hessian regularization scaling (default: `0.0`)
    - `linesearch::Function`: Linesearch function (default: `backtrack_armijo`)
    - `η::Float`: Stepsize in (0,1] (default: `1.0`)
    - `η₋::Float`: Linesearch reduction factor in (0,1) (default: `0.5`)
    - `atol::Float`: Absolute gradient norm tolerance (default: `1e-5`)
    - `rtol::Float`: Relative gradient norm tolerance (default: `1e-6`)
    - `kwargs`: Keyword arguments passed to solver constructor

    # Returns
    - `Newton` instance
    """
    function Newton{R}(dim::Int;
                                solver::Solver=NewtonSolver,
                                posdef::Bool=false,
                                M::Union{Nothing,Real}=0,
                                η::Real=1, η₋::Real=1//2,
                                linesearch::Function=backtrack_armijo,
                                atol::Real=1e-5, rtol::Real=1e-6,
                                kwargs...
        ) where {R<:AbstractFloat, Solver}

        # Hessian Lipschitz constant
        if isnothing(M)
            M = NaN
        else
            @assert 0 ≤ M
        end

        # Linesearch parameters
        if isnothing(linesearch)
            @assert 0 < η ≤ 1
            linesearch = fixed_step!
        else
            @assert 0 < η₋ < 1
        end

        # Solver
        solver_ = solver(dim; posdef=posdef, kwargs...)

        return new{typeof(solver_), R, typeof(linesearch)}(solver, R(M), linesearch, R(η), R(η₋), R(atol), R(rtol))
    end
end

Newton(dim::Int; kwargs...) = Newton{Float64}(dim; kwargs...)

"""
Perform setup operations before beginning optimization process.

# Arguments
- `opt::Newton`: Optimizer instance
- `x::S`: Current iterate
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization Statistics

# Updates
- `opt`

# Returns
- `nothing`
"""
@inline function setup!(opt::Newton,
                        x::S,
                        obj::Objective
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    # Estimate regularization
    if isnan(opt.M)
        samples = ceil(Int, log2(length(x)))
        M_est = estimate_M(x, obj; samples=samples)
        opt.M = clamp(M_est, R(1e-12), R(1e16))
    end

    return nothing
end

"""
Compute regularization parameter for Newton optimizer.

# Arguments
- `opt::Newton`
- `g_norm::Real`: Gradient norm.

# Returns
- `λ::Real`: Regularization parameter
"""
@inline function regularizer(opt::Newton, M::Real, g_norm::R) where {R}
    return iszero(M) ? zero(R) : clamp(sqrt(R(M)*g_norm), eps(R), R(1e32))
end

#########################################################
# Newton Solver
#########################################################

"""
Newton solver using Krylov.jl.

Uses:
- CG Lanczos for positive definite systems
- SYMMLQ for indefinite systems

# Fields
- `workspace::KrylovWorkspace`: Workspace for Krylov iterations
- `posdef::Bool`: Whether the system is positive definite
- `krylov_order::Int`: Maximum Krylov subspace size
- `p::Vector`: Search direction
"""
struct NewtonSolver{W<:KrylovWorkspace} <: AbstractQuasiNewtonSolver
    workspace::W # krylov workspace
    posdef::Bool # positive definite
    krylov_order::Int # maximum Krylov subspace size
end

function newton_solver(dim::Int, type::Type{<:AbstractVector{<:AbstractFloat}}, krylov_order::Int, ::Val{true})
    workspace = CgLanczosShiftWorkspace(dim, dim, 1, type)

    return NewtonSolver(workspace, true, krylov_order)
end

function newton_solver(dim::Int, type::Type{<:AbstractVector{<:AbstractFloat}}, krylov_order::Int, ::Val{false})
    workspace = SymmlqWorkspace(dim, dim, type)

    return NewtonSolver(workspace, false, krylov_order)
end

"""
Constructor for `NewtonSolver`.

# Arguments
- `dim::Int`: Problem dimension
- `type`: Vector type (default: `Vector{Float64}`)
- `krylov_order::Int`: Maximum Krylov iterations (default: `0`)
- `posdef::Bool`: Whether the system is positive definite

# Returns
- `NewtonSolver` instance with correct Krylov solver
"""
@inline function NewtonSolver(dim::Int;
                                type::Type{<:AbstractVector{<:AbstractFloat}}=Vector{Float64},
                                krylov_order::Int=0,
                                posdef::Bool=false
    )

    return posdef ? newton_solver(dim, type, krylov_order, Val(true)) : newton_solver(dim, type, krylov_order, Val(false))
end

"""
Compute a single Newton step using `NewtonSolver`.

# Arguments
- `opt::Newton`: Optimizer
- `solver::NewtonSolver`: Solver instance
- `x::S`: Current iterate
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization statistics
- `timer::Runtimer`: Timer struct (optional)

# Updates
- `x` updated iterate
- `stats` with iteration info
"""
function step!(opt::Newton,
                solver::NewtonSolver,
                x::S,
                obj::Objective,
                stats::QuasiNewtonStats;
                timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    # Regularization
    λ = regularizer(opt, opt.M, obj.g_norm)

    # Tolerance
#     ζ = 0.5
#     ξ = R(0.01)
#
#     atol = max(sqrt(eps(R)), min(ξ, ξ*obj.g_norm^(1+ζ)))
#     rtol = max(sqrt(eps(R)), min(ξ, ξ*obj.g_norm^(ζ)))
#
    atol = 1e-5
    rtol = 1e-6

    # Solve
    if solver.posdef
        krylov_solve!(solver.workspace, obj.H, obj.g, [λ];
                        itmax=solver.krylov_order, timemax=remaining(timer), atol=atol, rtol=rtol, history=stats.history)
        p = solution(solver.workspace)[1]
    else
        krylov_solve!(solver.workspace, obj.H, obj.g;
                        λ=λ, itmax=solver.krylov_order, timemax=remaining(timer), atol=atol, rtol=rtol, history=stats.history)
        p = solution(solver.workspace)
    end

    # Record Hessian products
    obj.H_evals += Aprod_count(solver.workspace) + Atprod_count(solver.workspace)

    # Linesearch
    η, M, status = opt.linesearch!(opt, p, x, obj, stats)

    # Stats
    record!(stats; reg_val=M, krylov_iters=iteration_count(solver.workspace),
            res_norm=statistics(solver.workspace).residuals[end])

    # Update
    if status
        @. x -= η*p
    end

    return status
end

#########################################################
# Linesearch
#########################################################

"""
"""
function fixed_step!(opt::Newton,
                        p::S,
                        x::S,
                        obj::Objective,
                        stats::QuasiNewtonStats
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    return opt.η, opt.M, true
end

"""
Perform a backtracking Armijo line search.

# Arguments
- `opt::Newton`: Optimizer instance
- `x::S`: Current iterate
- `p::F`: Step function
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization Statistics

# Updates
- `opt.solver.p` with scaled search direction
- `opt.M` with updated regularization

# Returns
- `status::Bool`: Always returns `true`
"""
function backtrack_armijo(opt::Newton,
                            p::S,
                            x::S,
                            obj::Objective,
                            stats::QuasiNewtonStats
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    # Setup
    status = false
    f0  = obj.f_val
    η = one(R)
    M = opt.M
    c = R(1e-4)

    p_norm = twonorm(p)

    gTp = -dot(obj.g, p)

    if gTp > 0
        p .*= -1.0
        gTp *= -1.0
    end

    s = similar(x)

    # Backtrack
    while !status
        # Check search direction
        if isnan(p_norm) || p_norm ≤ eps(R)
            stats.status = "Linesearch failure"
            break
        end

        # Check descent
        @. s = x - η*p
        fs = obj.f(s); obj.f_evals += 1

        if fs ≤ f0 + η*c*gTp
            status = true
            break
        else
            η *= opt.η₋ # decrease stepsize
            p_norm *= opt.η₋
        end
    end

    return η, M, status
end

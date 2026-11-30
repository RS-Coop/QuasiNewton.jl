#=
Author: Cooper Simpson

Adaptive Regularization with Cubics (ARC).
=#

export ARC

#########################################################
# ARC Optimizer
#########################################################

"""
Adaptive Regularization with Cubics (ARC) optimizer.

# Fields
- `solver::ARCSolver`: Subproblem solver for computing search directions
- `type`: Vector type (default: `Vector{Float64}`)
- `M::Float`: Cubic regularization
- `η1::Float`: ARC acceptance threshold (lower bound)
- `η2::Float`: ARC acceptance threshold (upper bound for very successful step)
- `γ1::Float`: Factor to reduce `M` when step unsuccessful
- `γ2::Float`: Factor to increase `M` when step very successful
- `atol::Float`: Absolute gradient norm tolerance
- `rtol::Float`: Relative gradient norm tolerance
"""
mutable struct ARC{R<:AbstractFloat, Q<:AbstractQuasiNewtonSolver} <: AbstractQuasiNewtonOptimizer
    const solver::Q # search direction solver
    M::R #
    const η1::R #
    const η2::R #
    const γ1::R #
    const γ2::R #
    const atol::R # absolute gradient norm tolerance
    const rtol::R # relative gradient norm tolerance

    """
    Constructor for `ARC`.

    # Arguments
    - `dim::Int`: Problem dimension
    - `M::Real`: Initial cubic regularization (default: `10.0`)
    - `η1::Float`: ARC lower acceptance threshold (default: `0.1`)
    - `η2::Float`: ARC upper acceptance threshold (default: `0.75`)
    - `γ1::Float`: Factor for reducing `M` on unsuccessful step (default: `0.1`)
    - `γ2::Float`: Factor for increasing `M` on very successful step (default: `5.0`)
    - `atol::Float`: Absolute gradient norm tolerance (default: `1e-5`)
    - `rtol::Float`: Relative gradient norm tolerance (default: `1e-6`)
    - `kwargs...`: Passed to `ARCSolver` constructor

    # Returns
    - `ARC` instance
    """
    function ARC{R}(dim::Int;
                            solver::Solver=ARCSolver,
                            type::Type{<:AbstractVector{R}}=Vector{R},
                            M::Real=10,
                            η1::Real=1//10,
                            η2::Real=3//4,
                            γ1::Real=1//10,
                            γ2::Real=5,
                            atol::Real=1e-5,
                            rtol::Real=1e-6,
                            kwargs...
        ) where {R<:AbstractFloat, Solver}

        @assert 0 < M
        @assert 0 < η1 < η2 < 1
        @assert 0 < γ1 < 1 < γ2

        solver_ = solver{type}(dim; kwargs...)

        return new{R, typeof(solver_)}(solver_, R(M), R(η1), R(η2), R(γ1), R(γ2), R(atol), R(rtol))
    end
end

ARC(dim::Int; kwargs...) = ARC{Float64}(dim; kwargs...)

"""
Perform setup operations before beginning optimization process.

# Arguments
- `opt::ARC`: Optimizer instance
- `x::S`: Current iterate
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization Statistics

# Updates
- `opt`

# Returns
- `nothing`
"""
@inline function setup!(opt::ARC, x::S, obj::Objective) where {R<:AbstractFloat, S<:AbstractVector{R}}
    return nothing
end

#########################################################
# ARC Solver
#########################################################

"""
ARC subproblem solver using shifted CG Lanczos.

# Fields
- `workspace::CgLanczosShiftWorkspace`: Workspace for Krylov subspace computation
- `krylov_order::Int`: Maximum Krylov subspace size
- `shifts::Vector`: Shift values for cubic regularization
"""
struct ARCSolver{S<:AbstractVector, R<:AbstractFloat} <: AbstractQuasiNewtonSolver
    workspace::CgLanczosShiftWorkspace{R,R,S} # Krylov workspace
    krylov_order::Int # maximum Krylov subspace size
    shifts::Vector{R} # shifts
    cache1::S # temporary memory
    cache2::S # temporary memory

    """
    Constructor for `ARCSolver`.

    # Arguments
    - `dim::Int`: Dimension of parameter space
    - `type`: Vector type (default: `Vector{Float64}`)
    - `num_shifts::Int`: Number of shifts to try (default: 61)
    - `krylov_order::Int`: Maximum Krylov iterations (default: 0)

    # Returns
    - `ARCSolver` instance with precomputed shifts and workspace
    """
    function ARCSolver{S}(dim::Int;
                        num_shifts::Int=61,
                        krylov_order::Int=0) where {R<:AbstractFloat, S<:AbstractVector{R}}

        # Shifts
        shifts = exp10.(range(R(-10), R(20), length=num_shifts))

        # Krylov workspace
        workspace = CgLanczosShiftWorkspace(dim, dim, num_shifts, S)

        return new{S, R}(workspace, krylov_order, shifts, S(undef, dim), S(undef, dim))
    end
end

"""
Compute a single ARC step using `ARCSolver`.

# Arguments
- `opt::ARC`: Optimizer
- `solver::ARCSolver`: Solver instance
- `x::S`: Current iterate
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization statistics
- `tol::Real`: Step tolerance (optional)
- `timer::Runtimer`: Timer struct (optional)

# Updates
- `x` updated iterate
- `stats` with iteration info
"""
function step!(opt::ARC,
                solver::ARCSolver,
                x::S,
                obj::Objective,
                stats::QuasiNewtonStats;
                timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    # Tolerance
    ξ = R(1//100)

    atol = max(sqrt(eps(R)), min(ξ, ξ*obj.g_norm*sqrt(obj.g_norm)))
    rtol = max(sqrt(eps(R)), min(ξ, ξ*sqrt(obj.g_norm)))

    # Solver callback, exits when at least one solution that will work has been found
    cb = (slv) -> begin
        for i = eachindex(solver.shifts)
            if !slv.not_cv[i] && (norm(slv.x[i]) / solver.shifts[i] - opt.M > 0)
                return true
            end
        end
        return false
    end

    # Solve subproblem
    krylov_solve!(solver.workspace, obj.H, obj.g, solver.shifts, itmax=solver.krylov_order, timemax=remaining(timer), check_curvature=true, atol=atol, rtol=rtol, callback=cb, history=stats.history)

    # Record Hessian products
    obj.H_evals += Aprod_count(solver.workspace) + Atprod_count(solver.workspace)

    # Update stats
    record!(stats; krylov_iters=iteration_count(solver.workspace))

    # Cubic sub-problem
    res = solver.cache1
    @inline cubic_subprob = (d) -> begin
        mul!(res, obj.H, d); obj.H_evals += 1
        return obj.f_val - dot(obj.g, d) + dot(d, res)/2
    end

    status = false
    shift_failure = false
    M_new = opt.M

    i = findfirst(solver.workspace.converged)

    if i === nothing
        stats.status = "No systems converged"
        return status
    end

    X = solution(solver.workspace)

    j = argmin(k -> abs(opt.M*solver.shifts[k] - twonorm(X[k])), i:length(solver.shifts))

    while !status && !shift_failure
        solver.cache2 .= x - X[j]
        ρ = (obj.f_val - obj.f(solver.cache2)) / (obj.f_val - cubic_subprob(X[j])); obj.f_evals += 1

        # Unsuccessful
        if ρ < opt.η1
            M_new = opt.M

            while M_new > opt.γ1*opt.M
                if j == length(solver.shifts)
                    stats.status = "No next shift"
                    shift_failure = true
                    break
                end
                M_new = twonorm(X[j+1]) / solver.shifts[j+1]
                j += 1
            end

        # Successful
        else
            status = true

            # Update stats
            record!(stats; reg_val=solver.shifts[j], res_norm=solver.workspace.rNorms[j])

            # Update
            x .-= X[j]

            # Very successful
            if ρ > opt.η2
                M_new = opt.γ2*opt.M
            else
                M_new = opt.M
            end
        end
    end

    opt.M = min(M_new, R(1e16))

    return status
end

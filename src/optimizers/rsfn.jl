#=
Author: Cooper Simpson

Regularized Saddle-Free Newton (R-SFN).
=#

include("lanczos.jl")

export RSFN

#########################################################
# R-SFN Optimizer
#########################################################

# Fixed theoretical descent constants
ρ_global(::Type{R}) where {R} = (1 - 3*sqrt(R(3)))/6
ρ_local(::Type{R}) where {R} = -R(1//4)

"""
Regularized Saddle-Free Newton (R-SFN) optimizer.

# Fields
- `solver::AbstractQuasiNewtonSolver`: Solver for computing the search direction
- `type`: Vector type (default: `Vector{Float64}`)
- `M::AbstractFloat`: local Hessian Lipschitz constant
- `linesearch!::Function`: Linesearch function
- `η::AbstractFloat`: Stepsize
- `M₊::AbstractFloat`: M increase factor
- `M₋::AbstractFloat`: M decrease factor
- `η₋::AbstractFloat`: η decrease factor
- `atol::AbstractFloat`: Absolute gradient tolerance
- `rtol::AbstractFloat`: Relative gradient tolerance
"""
mutable struct RSFN{R<:AbstractFloat, Q<:AbstractQuasiNewtonSolver, F} <: AbstractQuasiNewtonOptimizer
    const solver::Q # search direction solver
    M::R # local Hessian Lipschitz constant
    const M₊::R # M increase factor
    const M₋::R # M decrease factor
    const η::R # stepsize
    const η₋::R # η decrease factor
    const η_min::R # minimum η
    const linesearch!::F # linesearch function
    const atol::R # absolute gradient norm tolerance
    const rtol::R # relative gradient norm tolerance

    """
    Constructor for `RSFN`.

    # Arguments
    - `dim::Int`: Problem dimension
    - `solver`: Search direction solver type (default: `LFASolver`)
    - `M::Float`: Hessian Lipschitz constant (default: `NaN` for auto-estimation)
    - `η::Float`: Stepsize in (0,1] (default: `1.0`)
    - `M₊::Float`: M increase factor in [1,∞) (default: `10.0`)
    - `M₋::Float`: M decrease factor in (0,1] (default: `0.25`)
    - `η₋::Float`: η decrease factor in (0,1) (default: `0.5`)
    - `η_min::Float`: Minimum η in (0,1] (default: `2e-5`)
    - `linesearch::Function`: Optional linesearch function (default: `search_η!`)
    - `atol::Float`: Absolute gradient norm tolerance (default: `1e-5`)
    - `rtol::Float`: Relative gradient norm tolerance (default: `1e-6`)
    - `kwargs`: Keyword arguments passed to solver constructor

    # Returns
    - `RSFN` instance
    """
    function RSFN{R}(dim::Int;
                            solver::Solver=LFASolver,
                            type::Type{<:AbstractVector{R}}=Vector{R},
                            M::Union{Nothing,Real}=nothing, M₊::Real=10, M₋::Real=1//4,
                            η::Real=1, η₋::Real=1//2, η_min::Real=1//32,
                            linesearch::Function=linesearch!,
                            atol::Real=1e-5, rtol::Real=1e-6,
                            kwargs...
        ) where {R<:AbstractFloat, Solver}

        # Hessian Lipschitz constant
        if isnothing(M)
            M = NaN
        else
            @assert 0 ≤ M
        end

        @assert 1 ≤ M₊ && 0 < M₋ ≤ 1

        # Linesearch parameters
        if isnothing(linesearch)
            @assert 0 < η ≤ 1
            linesearch = fixed_step!
        else
            @assert 0 < η₋ < 1 && 0 < η_min ≤ 1
        end

        # Solver
        solver_ = solver{type}(dim; kwargs...)

        return new{R, typeof(solver_), typeof(linesearch)}(solver_, R(M), R(M₊), R(M₋), R(η), R(η₋), R(η_min), linesearch, R(atol), R(rtol))
    end
end

RSFN(dim::Int; kwargs...) = RSFN{Float64}(dim; kwargs...)

"""
Perform setup operations before beginning optimization process.

# Arguments
- `opt::RSFN`: Optimizer instance.
- `x::S`: Current iterate.
- `obj::Objective`: Objective function instance.
- `stats::QuasiNewtonStats`: Optimization Statistics

# Updates
- `opt`

# Returns
- `nothing`
"""
@inline function setup!(opt::RSFN,
                        x::S,
                        obj::Objective
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    # Estimate regularization
    if isnan(opt.M)
        samples = max(1, ceil(Int, log2(length(x))))
        M_est = estimate_M(x, obj; samples=samples)
        opt.M = clamp(M_est, R(1e-12), R(1e16))
    end

    return nothing
end

"""
Compute regularization parameter for R-SFN.

# Arguments
- `opt::RSFN`: Optimizer
- `g_norm::Real`: Gradient norm

# Returns
- `λ::Real`: Regularization parameter
"""
@inline function regularizer(opt::RSFN, M::Real, g_norm::R) where {R}
    return iszero(M) ? zero(R) : clamp(R(M)*g_norm, eps(R), R(1e32))
end

#########################################################
# EigenSolver: Full eigendecomposition solver
#########################################################

"""
Full eigendecomposition R-SFN search direction solver.

# Fields
- `p::Vector`: Search direction
- `cache::Vector`: Temporary memory
"""
struct EigenSolver{S<:AbstractVector, R<:AbstractFloat}  <: AbstractQuasiNewtonSolver
    eigenstep::Bool # add eigenstep in negative eigenspace
    p::S # search direction
    cache1::S # temporary memory
    cache2::S # temporary memory
    H_cache::Matrix{R} # temporary Hessian memory

    """
    Constructor for `EigenSolver`.

    # Arguments
    - `dim::Int`: Problem dimension

    # Returns
    - `EigenSolver` instance
    """
    function EigenSolver{S}(dim::Int; eigenstep::Bool=false) where {R<:AbstractFloat, S<:AbstractVector{R}}

        return new{S, R}(eigenstep, S(undef, dim), S(undef, dim), S(undef, dim), Matrix{R}(undef, dim, dim))
    end
end

"""
Compute a single R-SFN step using `EigenSolver`.

# Arguments
- `opt::RSFN`: Optimizer
- `solver::EigenSolver`: Solver instance
- `x::S`: Current iterate
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization statistics
- `timer::Runtimer`: Timer struct (optional)

# Updates
- `x` updated iterate
- `stats` with iteration info
"""
function step!(opt::RSFN,
                solver::EigenSolver,
                x::S,
                obj::Objective,
                stats::QuasiNewtonStats;
                timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    # Eigendecomposition
    E = eigen!(Symmetric(Matrix!(solver.H_cache, obj.H)))

    # Record Hessian products
    obj.H_evals += dim(obj)

    μ, i = findmin(E.values)

    obj.eigmin = μ

    # Precomputation
    vi = @view E.vectors[:,i]
    mul!(solver.cache1, E.vectors', obj.g, -one(R), zero(R))
    α = solver.cache1[i]

    #
    function p!(M)
        # Regularization
        λ = regularizer(opt, M, obj.g_norm)

        # Update search direction
        @. solver.cache2 = solver.cache1 / sqrt(E.values^2 + λ)
        mul!(solver.p, E.vectors, solver.cache2)

        #
        if solver.eigenstep && M > 0 && μ < 0 && 36*λ ≤ μ^2
            sgn = α ≥ 0 ? one(R) : -one(R)
            axpy!(sgn*2*abs(μ)/M, vi, solver.p)
            dec = ρ_local(R) * abs(μ)^3 / M^2
        else
            dec = ρ_global(R) * dot(solver.p, solver.p) * sqrt(λ)
        end

        return solver.p, dec
    end

    # Linesearch
    η, M, status = opt.linesearch!(opt, x, p!, obj, stats, timer=timer)

    # Update
    if status
        @. x += η*solver.p
    end

    # Update stats
    record!(stats; reg_val=M)

    return status
end

#########################################################
# LFASolver: Lanczos function approximation
#########################################################

"""
Lanczos-based R-SFN search direction solver.

# Fields
- `depth::Int`: Krylov depth
- `min_depth::Int`: Minimum Krylov depth
- `max_depth::Int`: Maximum Krylov depth
- `inc_depth::Int`: Krylov depth increase factor
- `dec_depth::Int`: Krylov depth decrease factor
- `eigenstep::Bool`: Whether to add eigenstep
- `p::Vector`: Search direction
"""
mutable struct LFASolver{S<:AbstractVector, R<:AbstractFloat}  <: AbstractQuasiNewtonSolver
    depth::Int # krylov depth
    const min_depth::Int # minimum krylov depth
    const max_depth::Int # maximum krylov depth
    const inc_depth::R # krylov depth increase factor
    const dec_depth::R # krylov depth reduction factor
    const eigenstep::Bool # add eigenstep in negative eigenspace
    const p::S # search direction
    const cache1::S # temporary memory
    const cache2::S # temporary memory
    const workspace::LanczosWorkspace{R} # lanczos workspace

    """
    Constructor for `LFASolver`.

    # Arguments
    - `dim::Int`: Problem dimension
    - `depth::Int`: Target Krylov subspace depth (default: `2`)
    - `adapt::Bool`: Whether to adapt Krylov depth dynamically (default: `true`)
    - `min_depth::Int`: Minimum Krylov depth if `adapt=true` (default: `2`)
    - `max_depth::Int`: Maximum Krylov depth if `adapt=true` (default: `dim`)
    - `inc_depth::Int`: Krylov depth increase factor (default: `1.5`)
    - `dec_depth::Int`: Krylov depth decrease factor (default: `0.5`)
    - `eigenstep::Bool`: Whether to add eigenstep (default: `true`)

    # Returns
    - `LFASolver` instance
    """
    function LFASolver{S}(dim::Int;
                        depth::Int=2,
                        adapt::Bool=true,
                        max_depth::Int=dim,
                        min_depth::Int=2,
                        inc_depth::Real=2.0,
                        dec_depth::Real=0.5,
                        eigenstep::Bool=true
        ) where {R<:AbstractFloat, S<:AbstractVector{R}}

        @assert 1 ≤ depth ≤ dim

        if adapt
            min_depth = max(1, min_depth)
            max_depth = min(dim, max_depth)

            @assert min_depth ≤ max_depth
            @assert 1 < inc_depth && 0 < dec_depth < 1
        else
            min_depth, max_depth = depth, depth
        end

        workspace = LanczosWorkspace{R}(dim, max_depth)

        return new{S, R}(depth, min_depth, max_depth, inc_depth, dec_depth, eigenstep, S(undef, dim), S(undef, max_depth), S(undef, max_depth), workspace)
    end
end

"""
Compute a single R-SFN step using `LFASolver`.

# Arguments
- `opt::RSFN`: Optimizer
- `solver::LFASolver`: Solver instance
- `x::S`: Current iterate
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization statistics
- `tol::Real`: Step tolerance (optional)
- `timer::Runtimer`: Timer struct (optional)

# Updates
- `x` updated iterate
- `stats` with iteration info
"""
function step!(opt::RSFN,
                solver::LFASolver,
                x::S,
                obj::Objective,
                stats::QuasiNewtonStats;
                timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    # Hermitian Lanczos: Unitary tridiagonalization
    Q, T, βₖ₊₁, status = lanczos(solver.workspace, obj.H, obj.g, solver.depth;
                                    reorthogonalize=false, timer=timer)

    solver.depth = size(Q, 2) # in case of early exit

    # Record Hessian products
    obj.H_evals += solver.depth

    if !status
        stats.status = "Time limit exceeded"
        return status
    end

    # Symmetric tridgiagonal eigendecomposition
    E = Eigen(LAPACK.stev!('V', T.dv, T.ev)...)

    μ, i = findmin(E.values)

    obj.eigmin = μ

    # Views
    v1 = @view E.vectors[1,:] # NOTE: This is the first entry of each eigenvector
    vi = @view E.vectors[:,i]
    cache1 = @view solver.cache1[1:solver.depth]
    cache2 = @view solver.cache2[1:solver.depth]

    function p!(M)
        # Regularization
        λ = regularizer(opt, M, obj.g_norm)

        # Update search direction
        @. cache1 = v1 / sqrt(E.values^2 + λ)
        mul!(cache2, E.vectors, cache1)
        mul!(solver.p, Q, cache2, -obj.g_norm, zero(R))

        # Negative eigenstep
        if solver.eigenstep && M > 0 && μ < 0 && 36*λ ≤ μ^2
            sgn = vi[1] ≥ 0 ? one(R) : -one(R)
            mul!(solver.p, Q, vi, -sgn*2*abs(μ)/M, one(R))
            dec = ρ_local(R) * abs(μ)^3 / M^2
        else
            dec = ρ_global(R) * dot(solver.p, solver.p) * sqrt(λ)
        end

        return solver.p, dec
    end

    # Linesearch
    η, M, status = opt.linesearch!(opt, x, p!, obj, stats; timer=timer)

    # Compute residual
    # @. cache1 = v1 / E.values
    @views z = dot(E.vectors[solver.depth,:], cache1)
    r_norm = abs(obj.g_norm*βₖ₊₁*z)

    # Tolerance
    ξ = R(1//100)

    atol = max(sqrt(eps(R)), min(ξ, ξ*obj.g_norm*sqrt(obj.g_norm)))
    rtol = max(sqrt(eps(R)), min(ξ, ξ*sqrt(obj.g_norm)))

    tol = atol + obj.g_norm*rtol

    # Depth change
    if solver.min_depth != solver.max_depth
        if r_norm ≥ tol
            solver.depth = min(solver.max_depth, ceil(Int, solver.depth*solver.inc_depth))
        elseif r_norm ≤ R(1e-2)*tol
            solver.depth = max(solver.min_depth, floor(Int, solver.depth*solver.dec_depth))
        end
    end

    # Update
    if status
        @. x += η*solver.p
    end

    # Update stats
    record!(stats; reg_val=M, krylov_iters=solver.depth, res_norm=r_norm)

    return status
end

#########################################################
# BlockLFASolver: Block Lanczos solver
#########################################################

"""
Block Lanczos R-SFN search direction solver.

# Fields
- `depth::Int`: Krylov depth
- `block_size::Int`: Krylov block size
- `Ω::Matrix`: Block right-hand side
- `p::Vector`: Search direction
"""
mutable struct BlockLFASolver{S<:AbstractVector, R<:AbstractFloat}  <: AbstractQuasiNewtonSolver
    depth::Int # krylov depth
    const block_size::Int # krylov block size
    const Ω::Matrix{R} # block RHS
    const enrichment::Bool
    const p::S # search direction

    """
    Constructor for `BlockLFASolver`.

    # Arguments
    - `dim::Int`: Problem dimension
    - `type`: Vector type (default: `Vector{Float64}`)
    - `depth::Int`: Target Krylov subspace depth (default: `ceil(log2(dim))`)
    - `block_size::Int`: Number of block vectors for block Lanczos (default: `2`)

    # Returns
    - `BlockLFASolver` instance
    """
    function BlockLFASolver{S}(dim::Int;
                            type::Type{<:AbstractVector{<:AbstractFloat}}=Vector{Float64},
                            depth::Int=ceil(Int, log2(dim)),
                            block_size::Int=2,
                            enrichment::Bool=false) where {R<:AbstractFloat, S<:AbstractVector{R}}

        if block_size > dim
            block_size = min(dim÷depth, block_size)
        end

        return new{S, R}(depth, block_size, randn(R, dim, block_size), enrichment, S(undef, dim))
    end
end

"""
Compute a single R-SFN step using `BlockLFASolver`.

# Arguments
- `opt::RSFN`: Optimizer
- `solver::BlockLFASolver`: Solver instance
- `x::S`: Current iterate
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization statistics
- `tol::Real`: Step tolerance (optional)
- `timer::Runtimer`: Timer struct (optional)

# Updates
- `x` updated iterate
- `stats` with iteration info
"""
function step!(opt::RSFN,
                solver::BlockLFASolver,
                x::S,
                obj::Objective,
                stats::QuasiNewtonStats;
                timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}}

    error("Block LFA not implemented")

    # Block Lanczos + eigendecomposition
    @views solver.Ω[:,1] = obj.g

    block_depth = solver.block_size*solver.depth # total size i.e. "rank"

    Q, T, B1 = block_lanczos(obj.H, solver.Ω, solver.depth; reorthogonalize=true)

    E = eigen(T) # Maybe replace this with LAPACK block diagonal solve

    if solver.enrichment
        @views mul!(solver.Ω[:,2:solver.block_size], Q, E.vectors[:,1:solver.block_size-1])
    end

    # Regularization
    λ = regularizer(opt, opt.M, obj.g_norm)

    # Temporary memory
    cache1 = similar(obj.g, block_depth)
    cache2 = similar(obj.g, block_depth)

    solver.p .= zero(R)

    # Update search direction
    @. cache1 = v1 / sqrt(E.values^2 + λ)
    mul!(cache2, E.vectors, cache1)
    @views mul!(solver.p, Q, cache2, -B1[1,1], zero(R))

    # Linesearch
    η, M, status = opt.linesearch!(opt, x, solver.p, obj, stats)

    # Update
    if status
        @. x += η*solver.p
    end

    # Update stats
    record!(stats; reg_val=M, krylov_iters=solver.depth)

    return status
end

#########################################################
# Linesearch
#########################################################

"""
"""
function fixed_step!(opt::RSFN,
                        x::S,
                        p!::F,
                        obj::Objective,
                        stats::QuasiNewtonStats;
                        timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}, F}

    M = opt.M
    p, _ = p!(M)

    return opt.η, M, true
end

"""
Perform in-place linesearch on stepsize and/or regularization.

# Arguments
- `opt::RSFN`: Optimizer instance
- `x::S`: Current iterate
- `p!::F`: Search function
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization Statistics

# Updates
- `opt.M` with updated regularization

# Returns
- `status::Bool`: `true` if a satisfactory step was found
- `η::Float`: Accepted stepsize
- `M::Float`: Accepted regularization
"""
function linesearch!(opt::RSFN,
                        x::S,
                        p!::F,
                        obj::Objective,
                        stats::QuasiNewtonStats;
                        timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}, F}

    # Setup
    status = false
    f0 = obj.f_val
    η = one(R)
    M = opt.M

    p, dec = p!(M)
    p_norm = twonorm(p)

    s = similar(x)

    # Backtrack
    while !status
        # Check exit conditions
        if overtime(timer) # time limit
            stats.status = "Time limit exceeded"
            break
        elseif isnan(p_norm) || p_norm ≤ eps(R) # search direction
            stats.status = "Linesearch failure"
            break
        end

        # Check descent
        @. s = x + η*p
        fs = obj.f(s); obj.f_evals += 1

        if fs - f0 ≤ dec*η^2
            # Update regularization
            M_est =
                if isone(η)
                    M*opt.M₋ # decrease regularization
                else
                    M/η # increase regularization
                end

            opt.M = clamp(M_est, R(1e-12), R(1e32))

            status = true
            break
        else
            η *= opt.η₋ # decrease stepsize
            p_norm *= opt.η₋
        end

        # Increase regularization
        if η < opt.η_min
            if M < 1e32
                M *= opt.M₊
                p, dec = p!(M)
                p_norm = twonorm(p)
                η = one(R)
            else
                stats.status = "Linesearch failure"
                break
            end
        end
    end

    return η, M, status
end

"""
Perform a backtracking Armijo line search.

# Arguments
- `opt::RSFN`: Optimizer instance
- `x::S`: Current iterate
- `p!::F`: Search function
- `obj:Objective`: Objective function instance
- `stats::QuasiNewtonStats`: Optimization Statistics

# Returns
- `status::Bool`: `true` if a satisfactory step was found
- `η::Float`: Accepted stepsize
- `M::Float`: Accepted regularization
"""
function backtrack_armijo(opt::RSFN,
                            x::S,
                            p!::F,
                            obj::Objective,
                            stats::QuasiNewtonStats;
                            timer::Runtimer=Runtimer()
    ) where {R<:AbstractFloat, S<:AbstractVector{R}, F}

    # Setup
    status = false
    f0 = obj.f_val
    η = one(R)
    M = opt.M
    c = R(1e-4)

    p, _ = p!(M)
    p_norm = twonorm(p)

    gTp = dot(obj.g, p)

    s = similar(x)

    # Backtrack
    while !status
        # Check search direction
        if isnan(p_norm) || p_norm ≤ eps(R)
            stats.status = "Linesearch failure"
            break
        end

        # Check descent
        @. s = x + η*p
        fs = obj.f(s); obj.f_evals += 1

        # Armijo condition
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

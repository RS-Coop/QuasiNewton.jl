# Improvements/Features
- Newton
  - What happens if Krylov processes haven't converged
  - What should be the (default) Krylov tolerance?
  - Take advantage of the `linesearch` parameter in Krylov
  - Take advantage of curvature checking in Krylov
  - Another linesearch for regularized Newton in the convex case
  - Reorthog or not in Minres?
- ARC
  - ...
- R-SFN
  - Should we be reorthogonalizing in Lanczos?
  - Do we need the tolerance we are asking for in LFA?
  - Preallocate the `s` vector
  - Type stability and overflow sorrounding the `M=1e32` type stuff
- General
  - Need to update toleranes for inner solvers and somehow pass this along
    - In R-SFN for example, we still pass `tol=NaN` which is from some old code
  - Extension for other modeling packages
      - SciML Optimization.jl
      - JuliaSmoothOptimizers NLPModels.jl)
  - Can the mutable but mostly const structs (thinking LFASolver) be made immutable with some cleverness
  - Instead of discarding computed values when `history=false` we could just track the running max/mean somehow
  - The `reset!` call in `minimize!` potentially reruns the AD prep, maybe there is a better way of doing this?
  - MatrixOperator(H) takes the matrix's eltype, so a Float64 H with a Float32 x gives a Float64 operator and promotes every product. Convert when they differ: MatrixOperator(convert(AbstractMatrix{eltype(x)}, H)).

# Method Additions
- Randomized coordinate projection (ARC and/or R-SFN)
- SketchySGD (how is their stepsize theoretically motivated)
- LBFGS

# Improvements/Features
- Newton
  - What happens if Krylov processes haven't converged
  - What should be the (default) Krylov tolerance?
  - Take advantage of the `linesearch` parameter in Krylov
  - Take advantage of curvature checking in Krylov
  - Another linesearch for regularized Newton in the convex case
- ARC
  - ...
- R-SFN
  - Should we be reorthogonalizing in Lanczos?
  - Do we need the tolerance we are asking for in LFA?
- General
  - Need to update toleranes for inner solvers and somehow pass this along
    - In R-SFN for example, we still pass `tol=NaN` which is from some old code
  - Extension for other modeling packages
      - SciML Optimization.jl
      - JuliaSmoothOptimizers NLPModels.jl)
  - Be better about type rigidty
  - Can the mutable but mostly const structs (thinking LFASolver) be made immutable with some cleverness
  - Can methods be less allocating
  - Instead of discarding computed values when `history=false` we could just track the running max/mean somehow
  - The `reset!` call in `minimize!` potentially reruns the AD prep, maybe there is a better way of doing this?

# Method Additions
- Randomized coordinate projection (ARC and/or R-SFN)
- SketchySGD (how is their stepsize theoretically motivated)
- LBFGS

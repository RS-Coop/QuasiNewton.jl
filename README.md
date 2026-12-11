# QuasiNewton.jl

A collection of quasi-Newton optimization algorithms.

### Author: [Cooper Simpson](https://rs-coop.github.io/)

**DISCLAIMER**: This package is still very much a work in progress and certainly not everything is completely covered by tests. For example, the AD functionality has only been tested (in a limited capacity) with the Enzyme.jl backend.

## License & Citation
All source code is made available under an MIT license. You can freely use and modify the code, without warranty, so long as you provide attribution to the authors. See [`LICENSE`](./LICENSE) for the full text.

This repository can be cited using the GitHub action in the sidebar, or using the metadata in [`CITATION`](./CITATION). See [Publications](#publications) for a list of publications related to and influencing this package. Please cite these individually when relevant for your own work.

## Contributing
Feel free to open issues, ask questions, or otherwise contribute! A list of current todo items can be found in [`TODO.md`](./TODO.md).

## Methods
Our use of the term *quasi* should not be taken in the traditional sense, i.e. only in reference to methods such as (L)BFGS, but instead in its broader sense to describe algorithms that are *similar* to or *resemble* Newton's method. As such, our algorithms are second-order and intended for smooth unconstrained (non-)convex optimization, i.e. we consider problems of the following form
```math
\min_{\mathbf{x}\in \mathbb{R}^n}f(\mathbf{x})
```
where $`f:\mathbb{R}^n\to\mathbb{R}`$ is a twice continuously differentiable function, possibly with a Lipschitz continuous Hessian. We then consider updates of the following form:
```math
\mathbf{x}_{(k+1)} = \mathbf{x}_{(k)} - \eta_{(k)}\mathbf{B}_{(k)}^{-1}\nabla f(\mathbf{x}_{(k)})
```
where $`\mathbf{B}_{(k)}`$ is some approximation or transformation of the Hessian $`\mathbf{H}_{(k)} = \nabla^2 f(\mathbf{x}_{(k)})`$ --- where different forms recover different algorithms.

All algorithms are compatible with matrix-free representations of the Hessian, e.g., when using Krylov subspace methods to compute the update, and can leverage mixed-mode automatic differentiation to compute cheap Hessian-vector products.

### (Regularized) Newton
```math
\mathbf{B}_{(k)} = \mathbf{H}_{(k)} + \lambda_{(k)}\mathbf{I}
```
where choosing $`\lambda_{(k)}=0`$ recovers the standard Newton's method and $`\lambda_{(k)}\propto\|\nabla f(\mathbf{x}_{(k)})\|^{1/2}`$ recovers the [regularized Newton's method](https://epubs.siam.org/doi/10.1137/22M1488752).

### Adaptive Regularization with Cubics (ARC)
```math
\mathbf{B}_{(k)} = \mathbf{H}_{(k)} + \lambda_{(k)}\mathbf{I}
```
where the analytic choice of regularization is $`\lambda_{(k)}\propto\|\mathbf{x}_{(k+1)} - \mathbf{x}_{(k)}\|`$, but in practice this is chosen adaptively. This particular implementation is based on [ARCqK](https://link.springer.com/article/10.1007/s10107-023-02007-6).

### Regularized Saddle-Free Newton (R-SFN)
```math
\mathbf{B}_{(k)} = \left(\mathbf{H}_{(k)}^2 + \lambda_{(k)}\mathbf{I}\right)^{1/2}
```
where the regularization term is $`\lambda_{(k)}\propto\|\nabla f(\mathbf{x}_{(k)})\|`$. The matrix function in question is a smooth approximation to the absolute value. See [Publications](#publications) for more details.

## Installation
This package is not currently registered, but can still be just as easily installed like any other Julia package. From the terminal, after starting the Julia REPL, run the following:
```julia
using Pkg
Pkg.add(url="https://github.com/RS-Coop/QuasiNewton.jl")
```
which will install the package and its dependencies. For automatic differentiation (AD), we use [DifferentiationInterface.jl](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface/stable/), which is agnostic to the backend. Backends such as `Enzyme.jl` or `Zygote.jl` can be installed by the user and specified in the optimization call (see [Usage](#usage)). For current details on the Julia AD ecosystem see [JuliaDiff](https://juliadiff.org/).

### Testing
To test the package, run the following command in the REPL:
```julia
using Pkg
Pkg.test("QuasiNewton"; test_args=["..."], coverage=true)
```
As mentioned, tests are currently quite limited.

## Usage
Loading the package as usual
```julia
using QuasiNewton
```
will export four in-place optimization routines: `minimize!`, `newton!`, `rsfn!`, and `arc!`. We will only cover the details of the first, as it covers the others as well. The optimization algorithm can be specified via the appropriate type and depending on the function information provided, the method is dispatched to an AD or [SciMLOperators.jl](https://docs.sciml.ai/SciMLOperators/stable/) based execution. All methods return a `QuasiNewtonStats` object containing relevant information about the procedure, with some information only being stored if `history=true`.

First, we consider the following example of minimizing a simple least-squares problem with Newton's method.
```julia
using LinearAlgebra # for norm

m = 100; n = 50 # problem size

A = randn(m, n) # random data
b = A*randn(n) # random rhs

f(x) = 0.5*norm(A*x-b)^2 # objective function
function fg!(g, x) # computes gradient in-place and returns objective function
  g .= A'*(A*x - b)
  return f(x)
end
H = A'*A # Hessian

stats = minimize!(Newton, randn(n), f, fg!, H;
                    M = 0, max_iter = 100, max_time = 10, history=true)
#=
##################################
Converged:                    true
Iterations:                      1
Runtime (s):              5.14e-05
Minimum:                  8.58e-09
Gradient Norm:            6.32e-04

Evaluations:
    Total:                      34
    Function:                    3
    Gradient:                    2
    Hessian:                    29

Est. Hessian Lipschitz Constant:
    Max:                  0.00e+00
    Avg:                  0.00e+00

Krylov Iterations:
    Max:                        29
    Avg:                  2.90e+01

Residual Norm:
    Max:                  6.32e-04
    Avg:                  6.32e-04

Status:                    Nominal
##################################
=#
```

Second, we consider the following example of minimizing the non-convex Rosenbrock function with R-SFN.
```julia
using DifferentiationInterface # AD
import Enzyme # AD backend

function rosenbrock(x) # objective function
	res = 0.0
	for i = 1:size(x,1)-1
		res += 100*(x[i+1]-x[i]^2)^2 + (1-x[i])^2
	end

	return res
end

stats = minimize!(RSFN, zeros(10), rosenbrock, AutoEnzyme();
                    M = 1e-8,
                    max_iter = 100, max_time = 10, history = true)
#=
##################################
Converged:                    true
Iterations:                     32
Runtime (s):              1.60e-03
Minimum:                  4.08e-15
Gradient Norm:            3.80e-07

Evaluations:
    Total:                     380
    Function:                  129
    Gradient:                   33
    Hessian:                   218

Est. Hessian Lipschitz Constant:
    Max:                  4.00e-01
    Avg:                  3.64e-02

Krylov Iterations:
    Max:                        10
    Avg:                  7.06e+00

Residual Norm:
    Max:                  1.03e+01
    Avg:                  1.26e+00

Status:                    Nominal
##################################
=#
```

## Publications
More information about R-SFN can be found in the following publications. Please cite them as appropriate!

### [Regularized Saddle-Free Newton: A Globally Convergent and Efficient Non-Convex Newton Method](https://arxiv.org/abs/2612.15946)
See also the companion repository [R-SFN](https://github.com/RS-Coop/R-SFN).
```bibtex
@article{simpson2026rsfn,
	title = {{Regularized Saddle-Free Newton: A Globally Convergent and Efficient Non-Convex Newton Method}},
	author = {Simpson, Cooper and Becker, Stephen},
	year = {2026},
	journal = {arXiv},
	doi = {10.48550/arXiv.2612.15946}
}
```

### [Regularized Saddle-Free Newton: Saddle Avoidance and Efficient Implementation](https://rs-coop.github.io/projects/research/rsfn)
```bibtex
@mastersthesis{simpson2022rsfn,
	title = {{Regularized Saddle-Free Newton: Saddle Avoidance and Efficient Implementation}},
	author = {Simpson, Cooper},
	school = {Dept. of Applied Mathematics, CU Boulder},
	year = {2022},
	type = {{M.S.} Thesis}
}
```

#=
Author: Cooper Simpson

Tests for functionality found in src/hvp.jl
=#

#########################################################

if run_all || "hessian" in ARGS
    @testset "Hessian operator" begin

        # Define the quadratic
        n = 10
        A = randn((n,n))
        f(x) = dot(x,A,x)

        # Setup
        x = randn(n)
        v = randn(n)
        product = (A+A')*v

        #  Hvp operator
        @testset "AD Hvp" begin

            result = similar(v)
            ϵ = randn(n)

            @testset "Enzyme.jl" begin
                H = ADHessianOperator(f, x, AutoEnzyme())
                mul!(result, H, v)

                @test eltype(H) == eltype(x)
                @test size(H) == (n, n)
                @test result ≈ product

                SciMLOperators.update_coefficients!(H, x+ϵ, nothing, nothing)
                mul!(result, H, v)
                @test result ≈ product
            end
        end
    end
end

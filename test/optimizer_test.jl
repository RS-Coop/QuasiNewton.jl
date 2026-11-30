#=
Author: Cooper Simpson

Tests for functionality found in src/optimizer.jl
=#

#########################################################

if run_all || "optimizer" in ARGS
    @testset "Optimizer" begin

        # Test objective function
        function rosenbrock(x)
            res = 0.0
            for i = 1:size(x,1)-1
                res += 100*(x[i+1]-x[i]^2)^2 + (1-x[i])^2
            end
            return res
        end

        dim = 2
        max_iter = 100
        max_time = 20.0

        # Newton
        @testset "Newton" begin
            x = zeros(dim)

            @test_nowarn minimize!(Newton, x, rosenbrock, AutoEnzyme();
                                    M = 0,
                                    max_iter = max_iter, max_time = max_time,
                                    rtol = 0, atol = 1e-8)

            @test x ≈ ones(dim) atol = 1e-5
        end

        # R-SFN
        @testset "R-SFN" begin
            x = zeros(dim)

            @test_nowarn minimize!(RSFN, x, rosenbrock, AutoEnzyme();
                                    M = 1e-8, solver = EigenSolver,
                                    max_iter = max_iter, max_time = max_time,
                                    rtol = 0, atol = 1e-8)

            @test x ≈ ones(dim) atol = 1e-5
        end

        # ARC
        @testset "ARC" begin
            x = zeros(dim)

            @test_nowarn minimize!(ARC, x, rosenbrock, AutoEnzyme();
                                    max_iter = max_iter, max_time = max_time,
                                    rtol = 0, atol = 1e-8)

            @test x ≈ ones(dim) atol = 1e-5
        end
    end
end

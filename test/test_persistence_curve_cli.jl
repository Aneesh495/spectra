using Test

@testset "native standalone persistence curve CLI" begin
    script = joinpath(@__DIR__, "..", "tools", "persistence_curve.jl")
    julia = Base.julia_cmd()
    mktempdir() do dir
        square = joinpath(dir, "square.csv")
        write(square, "0,0\n1,0\n1,1\n0,1\n")
        command = `$julia --startup-file=no $script $square 2 1 0 1`
        @test read(command, String) == "radius,beta0,beta1\n2.0,1,0\n1.0,1,1\n0.0,4,0\n1.0,1,1\n"
        @test occursin("Usage:", read(`$julia --startup-file=no $script --help`, String))
        for (name, content) in [("ragged", "0,0\n1\n"), ("nonfinite", "NaN,0\n"),
                                ("empty", ""), ("malformed", "0,\n"),
                                ("too_many", repeat("0,0\n", 65))]
            file = joinpath(dir, name * ".csv")
            write(file, content)
            @test !success(pipeline(`$julia --startup-file=no $script $file 1`; stdout=devnull, stderr=devnull))
        end
        @test !success(pipeline(`$julia --startup-file=no $script $square -1`; stdout=devnull, stderr=devnull))
        @test !success(pipeline(`$julia --startup-file=no $script $square Inf`; stdout=devnull, stderr=devnull))
    end
end

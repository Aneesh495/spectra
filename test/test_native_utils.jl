using Test
using LinearAlgebra

# Exercise the actual standalone numerical utility source without loading any
# model, physical simulation, bridge, external package or dataset.
include(joinpath(@__DIR__, "..", "src", "core", "utils.jl"))

@testset "native log-sum-exp extended real controls" begin
    @test log_sum_exp(Float64[]) == -Inf
    @test log_sum_exp([-Inf, -Inf]) == -Inf
    @test log_sum_exp([Inf, 0.0]) == Inf
    @test log_sum_exp([Inf, Inf]) == Inf
    @test isnan(log_sum_exp([NaN, 0.0]))
    @test log_sum_exp([0.0, 0.0]) ≈ log(2.0)
    @test log_sum_exp([1000.0, 1000.0]) ≈ 1000.0 + log(2.0)
    @test log_sum_exp([-1000.0, -1000.0]) ≈ -1000.0 + log(2.0)
end

@testset "native polynomial arithmetic control" begin
    @test horner([1, 2, 3], 4) == 57
    @test horner(Int[], 4) == 0
end

# Standalone topology implementation is tested through the existing exact
# native utility workflow entrypoint, independent of optional ML dependencies.
include(joinpath(@__DIR__, "..", "src", "sheaves", "persistent_homology.jl"))

function literal_rips(points, radius)
    n = size(points, 1)
    d = [norm(points[i, :] - points[j, :]) for i in 1:n, j in 1:n]
    parts = [(0, [i], 0.0) for i in 1:n]
    for i in 1:n, j in (i+1):n
        if d[i, j] <= radius
            push!(parts, (1, [i, j], d[i, j]))
        end
    end
    for i in 1:n, j in (i+1):n, k in (j+1):n
        birth = max(d[i, j], d[j, k], d[i, k])
        if birth <= radius
            push!(parts, (2, [i, j, k], birth))
        end
    end
    sort!(parts, by=s -> (s[3], s[1]))
end

@testset "native sparse Rips triangle enumeration" begin
    for n in 0:14, phase in 0:3, radius in (-1.0, 0.0, 1.0, 2.0, Inf)
        points = [Float64(mod(i * (axis + phase + 1) + phase, 7)) for i in 1:n, axis in 1:2]
        actual = [(s.dim, s.vertices, s.birth) for s in vietoris_rips_filtration(points; max_radius=radius)]
        @test actual == literal_rips(points, radius)
    end
    n = 512
    points = hcat(Float64.(0:n-1), zeros(n))
    forward = [collect((i+1):min(i+2, n)) for i in 1:n]
    d = [Float64(abs(i-j)) for i in 1:n, j in 1:n]
    triangles = FilteredSimplex[]
    @test _append_rips_triangles!(triangles, forward, d, 2.0) == 510
    @test [(s.vertices, s.birth) for s in triangles] == [([i, i+1, i+2], 2.0) for i in 1:n-2]
    @test count(s -> s.dim == 2, vietoris_rips_filtration(points; max_radius=2.0)) == 510
    @info "native Rips structural triangle candidates" literal=binomial(n, 3) sparse=510

    square = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
    open_diagram = compute_persistence_diagram(square; max_radius=1.0)
    @test any(p -> p.dim == 1 && p.birth == 1.0 && p.death == Inf, open_diagram)
    full_diagram = compute_persistence_diagram(square; max_radius=2.0)
    @test any(p -> p.dim == 1 && p.birth == 1.0 && p.death ≈ sqrt(2.0), full_diagram)
end

@testset "native persistence retains every strictly positive interval across units" begin
    square = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
    for exponent in (-60, -45, -41, -40, -20, 0, 20, 40)
        scale = 2.0^exponent
        closed = compute_persistence_diagram(square .* scale; max_radius=2.0 * scale)
        h0 = filter(p -> p.dim == 0, closed)
        h1 = filter(p -> p.dim == 1, closed)
        @test length(h0) == 4
        @test count(p -> p.birth == 0.0 && p.death == Inf, h0) == 1
        @test count(p -> p.birth == 0.0 && p.death == scale, h0) == 3
        @test length(h1) == 1
        @test all(p -> p.birth == scale && isapprox(p.death / scale, sqrt(2.0); rtol=1e-14), h1)
        open = compute_persistence_diagram(square .* scale; max_radius=scale)
        @test count(p -> p.dim == 1 && p.birth == scale && p.death == Inf, open) == 1
        @test all(p -> p.birth < p.death, closed)
    end
    duplicates = compute_persistence_diagram(zeros(4, 2); max_radius=0.0)
    @test length(duplicates) == 1
    @test duplicates[1].dim == 0 && duplicates[1].birth == 0.0 && duplicates[1].death == Inf
    @test isempty(compute_persistence_diagram(zeros(0, 2)))
end

# Independent per-radius dense binary row elimination, with no barcode
# pairing, persistence intervals, or reuse of the production filtration.
function literal_rank_f2(input)
    a = copy(input)
    rows, cols = size(a)
    pivot = 1
    for col in 1:cols
        found = 0
        for row in pivot:rows
            if a[row, col]
                found = row
                break
            end
        end
        found == 0 && continue
        for j in 1:cols
            a[pivot, j], a[found, j] = a[found, j], a[pivot, j]
        end
        for row in (pivot+1):rows
            if a[row, col]
                for j in col:cols
                    a[row, j] = xor(a[row, j], a[pivot, j])
                end
            end
        end
        pivot += 1
        pivot > rows && break
    end
    return pivot - 1
end

function literal_betti_at(points, radius)
    n = size(points, 1)
    d = [norm(points[i, :] - points[j, :]) for i in 1:n, j in 1:n]
    edges = [(i, j) for i in 1:n for j in i+1:n if d[i, j] <= radius]
    triangles = [(i, j, k) for i in 1:n for j in i+1:n for k in j+1:n
                 if max(d[i, j], d[i, k], d[j, k]) <= radius]
    d1 = falses(n, length(edges))
    edge_index = Dict(edge => index for (index, edge) in enumerate(edges))
    for (col, (u, v)) in enumerate(edges)
        d1[u, col] = true
        d1[v, col] = true
    end
    d2 = falses(length(edges), length(triangles))
    for (col, (u, v, w)) in enumerate(triangles)
        for edge in ((u, v), (u, w), (v, w))
            d2[edge_index[edge], col] = true
        end
    end
    r1, r2 = literal_rank_f2(d1), literal_rank_f2(d2)
    return (n - r1, length(edges) - r1 - r2)
end

@testset "native Betti curve matches independent boundary ranks" begin
    # Query order is deliberately unsorted with duplicates and exact births.
    for n in 0:9, phase in 0:5, exponent in (-40, 0, 20)
        unit = 2.0^exponent
        points = [unit * Float64(mod(i*i + axis*i*(phase+1) + phase, 7))
                  for i in 1:n, axis in 1:2]
        radii = unit .* [2.0, 0.0, 1.0, sqrt(2.0), 9.0, 1.0, 0.5]
        @test persistence_betti_curve(points, radii) == [literal_betti_at(points, r) for r in radii]
    end
    square = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
    @test persistence_betti_curve(square, [sqrt(2.0), 1.0, 0.0, 1.0, prevfloat(1.0)]) ==
        [(1, 0), (1, 1), (4, 0), (1, 1), (4, 0)]
    @test persistence_betti_curve(zeros(0, 2), [0.0, 1.0]) == [(0, 0), (0, 0)]
    @test persistence_betti_curve(square, Float64[]) == NTuple{2,Int}[]
    @test_throws ArgumentError persistence_betti_curve(square, [-1.0])
    @test_throws ArgumentError persistence_betti_curve(square, [Inf])
    @test_throws ArgumentError persistence_betti_curve(square, [NaN])
    @test_throws ArgumentError persistence_betti_curve(reshape([NaN, 0.0], 1, 2), [0.0])
end

include("test_persistence_curve_cli.jl")

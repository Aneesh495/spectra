#!/usr/bin/env julia
# Standalone, bounded mathematical point-cloud reader. Julia standard library only.
using LinearAlgebra
include(joinpath(@__DIR__, "..", "src", "sheaves", "persistent_homology.jl"))

const MAX_POINTS = 64
const MAX_DIMENSIONS = 16
const MAX_RADII = 256
const MAX_FILE_BYTES = 65536

function finite_number(text, context)
    parsed = tryparse(Float64, strip(text))
    parsed !== nothing && isfinite(parsed) ||
        throw(ArgumentError("invalid finite number in " * context))
    return parsed
end

function read_persistence_points(path)
    filesize(path) <= MAX_FILE_BYTES || throw(ArgumentError("point file exceeds 64 KiB"))
    rows = Vector{Float64}[]
    width = 0
    for (line_number, line) in enumerate(eachline(path))
        length(rows) < MAX_POINTS || throw(ArgumentError("point limit exceeded"))
        cells = split(line, ','; keepempty=true)
        1 <= length(cells) <= MAX_DIMENSIONS || throw(ArgumentError("dimension limit exceeded"))
        width == 0 && (width = length(cells))
        length(cells) == width || throw(ArgumentError("inconsistent point dimensions"))
        push!(rows, [finite_number(cell, "point row $line_number") for cell in cells])
    end
    isempty(rows) && throw(ArgumentError("point file is empty"))
    points = Matrix{Float64}(undef, length(rows), width)
    for i in eachindex(rows), j in 1:width
        points[i, j] = rows[i][j]
    end
    return points
end

function persistence_cli(args, out=stdout, err=stderr)
    if args == ["--help"]
        println(out, "Usage: julia tools/persistence_curve.jl POINTS.csv RADIUS [RADIUS ...]")
        println(out, "Headerless finite numeric CSV, 1–64 rows, 1–16 dimensions, up to 256 radii.")
        return 0
    end
    try
        2 <= length(args) <= MAX_RADII + 1 ||
            throw(ArgumentError("provide a point CSV and between 1 and 256 radii"))
        points = read_persistence_points(args[1])
        radii = [finite_number(value, "radius") for value in args[2:end]]
        curve = persistence_betti_curve(points, radii)
        println(out, "radius,beta0,beta1")
        for (radius, (beta0, beta1)) in zip(radii, curve)
            println(out, radius, ',', beta0, ',', beta1)
        end
        return 0
    catch error
        if error isa ArgumentError || error isa SystemError || error isa Base.IOError
            println(err, "persistence_curve: ", sprint(showerror, error))
            return 2
        end
        rethrow()
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(persistence_cli(ARGS))
end

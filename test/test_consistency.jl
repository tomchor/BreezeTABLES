# Checks that read the files of the repository without running them.
#
#     julia test/test_consistency.jl
#
# They use Julia's standard libraries only, so they take seconds and need no installed
# environment. They cover what no small run can show: the full-size defaults of run_case.jl, the
# organizers' files, and the versions that have to agree between files.

using Test
using SHA
using TOML

const repository = normpath(joinpath(@__DIR__, ".."))

read_file(path) = read(joinpath(repository, path), String)

#####
##### Defaults of run_case.jl
#####
##### Without `TABLES_*` variables, run_case.jl has to run the case that the protocol describes
##### (Rauchoecker_QJRMS_TABLES.pdf). The tests run it with reduced settings, so its defaults are
##### read here from its text.
#####

"""
Return the text of the default of every setting that `script` reads from the environment with
`setting(Int, "TABLES_NX", 512)` or with `get(ENV, "TABLES_ARCH", "gpu")`, and the names of all
the `TABLES_*` variables in its code.
"""
function settings_read(script)
    code = join(filter(line -> !startswith(lstrip(line), "#"), split(script, '\n')), '\n')
    defaults = Dict{String, String}()

    for found in eachmatch(r"(?:setting\(\s*\w+|get\(\s*ENV)\s*,\s*\"(TABLES_[A-Z_]+)\"\s*,\s*([^)]+)\)", code)
        defaults[found[1]] = strip(found[2], [' ', '"'])
    end

    return defaults, Set(found[1] for found in eachmatch(r"\"(TABLES_[A-Z_]+)\"", code))
end

"The value in seconds of a default such as `0.2`, `30minutes` or `3hours`."
function seconds(text)
    found = match(r"^([0-9.]+)(hours?|minutes?)?$", text)
    isnothing(found) && error("Cannot read the time $text")
    unit = isnothing(found[2]) ? 1 : startswith(found[2], "hour") ? 3600 : 60
    return parse(Float64, found[1]) * unit
end

#####
##### The organizers' files
#####
##### The soundings define the initial profiles, and interpolation_tables.py has the routine that
##### brings the output to the common grid. Both are unmodified copies of what the organizers
##### sent. When they send a new version, these sums change with it.
#####

const soundings = "Rauchoecker_QJRMS_TABLES/ModelSetUps/TABLES_soundings"
const routine = "Rauchoecker_QJRMS_TABLES/interpolation_routine"

const organizers_files = [
    "$soundings/input_sounding_teamx_u00_flat"      => "3c81651cd3f5b110f10cfe31188672a7c35ba51cbbda8669cb032934f416b8cb",
    "$soundings/input_sounding_teamx_u00_ridge100"  => "3c81651cd3f5b110f10cfe31188672a7c35ba51cbbda8669cb032934f416b8cb",
    "$soundings/input_sounding_teamx_u00_ridge1000" => "3debffbdf1b69cf970f797e261f0a133d50257ffdefb78e925499cd45cbb4d71",
    "$soundings/input_sounding_teamx_u10_flat"      => "7e5b7e0b2d1b41015cc7b9204e6ab0cf58f15eb98b01c1b51c43e4de1ec09b6b",
    "$soundings/input_sounding_teamx_u10_ridge100"  => "7e5b7e0b2d1b41015cc7b9204e6ab0cf58f15eb98b01c1b51c43e4de1ec09b6b",
    "$soundings/input_sounding_teamx_u10_ridge1000" => "40f3703da025177719c6f967619b087323dcac99f3aaa39dada8877e6401cfce",
    "$routine/config_interpolation.py"              => "a4e0841402f0008ac7025f0471ae8bfb25d0715942738c52115a07a3dadfccf7",
    "$routine/interpolation_tables.py"              => "60c24515d20bc2d57da1f56eb165526fc8a35832b62f65c6bf022444e865ebfd"]

minor(version) = VersionNumber(version.major, version.minor)

#####
##### Tests
#####

@testset "consistency" begin
    @testset "defaults of run_case.jl" begin
        script = read_file("run_case.jl")
        defaults, names = settings_read(script)

        @testset "every setting has a default and is in the header" begin
            @test names == Set(keys(defaults))

            header = join(Iterators.takewhile(line -> startswith(line, "#"), split(script, '\n')), '\n')
            documented = Set(found[1] for found in eachmatch(r"(TABLES_[A-Z_]+)", header))
            @test isempty(setdiff(names, documented))  # read by the script and missing in the header
            @test isempty(setdiff(documented, names))  # in the header and not read by the script
        end

        @testset "the defaults are the case of the protocol" begin
            # Section 1.1: 512 x 1024 columns at 20 m
            @test parse(Int, defaults["TABLES_NX"]) == 512
            @test parse(Int, defaults["TABLES_NY"]) == 1024
            @test parse(Float64, defaults["TABLES_DX"]) == 20

            # Section 1.2: 10 m in the lowest 2 km at least
            @test parse(Float64, defaults["TABLES_DZ"]) == 10
            @test parse(Float64, defaults["TABLES_UNIFORM_HEIGHT"]) >= 2000

            # Section 1.6: a time step of 0.2 s at most
            @test seconds(defaults["TABLES_DT"]) <= 0.2

            # Section 2: 3 h, with the statistics over the last 30 minutes
            @test seconds(defaults["TABLES_STOP_TIME"]) == 3 * 3600
            @test seconds(defaults["TABLES_STATISTICS_WINDOW"]) == 30 * 60

            # Section 4, second way of averaging: every time step is a sample
            @test parse(Int, defaults["TABLES_STATISTICS_STRIDE"]) == 1

            # The wall model of the row for Breeze in the model table of the manuscript (see CLAUDE.md)
            @test defaults["TABLES_WALL_MODEL"] == "similarity"

            # The production runs are in double precision. A run starts from the initial
            # condition and without a wall time limit unless it is told otherwise.
            @test defaults["TABLES_FLOAT_TYPE"] == "Float64"
            @test defaults["TABLES_PICKUP"] == "false"
            @test defaults["TABLES_WALL_TIME_LIMIT"] == "Inf"
        end
    end

    @testset "the organizers' files are unmodified" begin
        @testset "$(basename(path))" for (path, sum) in organizers_files
            @test bytes2hex(sha256(read(joinpath(repository, path)))) == sum
        end
    end

    @testset "interpolate_output.py uses the organizers' routine" begin
        script = read_file("interpolate_output.py")
        @test occursin(r"^\s*from interpolation_tables import intdata\s*$"m, script)
        @test !occursin(r"^\s*def intdata\b"m, script)
        @test occursin("\"Rauchoecker_QJRMS_TABLES\", \"interpolation_routine\"", script)
    end

    @testset "Julia version" begin
        # The standard libraries differ between minor versions of Julia, so the environment only
        # installs as the Manifest records it with the minor version that resolved it
        manifest = minor(VersionNumber(TOML.parsefile(joinpath(repository, "Manifest.toml"))["julia_version"]))

        # `version:` of setup-julia in the workflow (anchored, so that `python-version:` does not
        # match), and `julia +1.13` in the job scripts
        places = [".github/workflows/CI.yml" => r"^\s*version:\s*['\"]?([0-9][0-9.]*)"m,
                  "jobs/run_case.pbs"        => r"julia \+([0-9][0-9.]*)",
                  "jobs/spectra.pbs"         => r"julia \+([0-9][0-9.]*)"]

        @testset "$path" for (path, pattern) in places
            versions = [minor(VersionNumber(found[1])) for found in eachmatch(pattern, read_file(path))]
            @test !isempty(versions)
            @test unique(versions) == [manifest]
        end
    end

    @testset "Python packages" begin
        # The tests on GitHub install the versions of the environment that post-processes the
        # production runs. That only holds while every package of test/requirements.txt has one
        # exact version.
        lines = filter(line -> !isempty(line) && !startswith(line, "#"), strip.(split(read_file("test/requirements.txt"), '\n')))
        @test !isempty(lines)
        @test all(occursin(r"^[A-Za-z0-9_.-]+==[0-9][0-9.]*$", line) for line in lines)
    end

    @testset "workflows" begin
        trigger = read_file(".github/workflows/test_trigger.yml")
        tests = read_file(".github/workflows/CI.yml")

        # The trigger starts the workflow by its file name, and passes the commit as the input
        # that the workflow declares
        started = match(r"gh workflow run (\S+)", trigger)
        @test !isnothing(started) && isfile(joinpath(repository, ".github", "workflows", started[1]))
        @test occursin("-f head_sha=", trigger)
        @test occursin(r"^\s*head_sha:"m, tests)

        # Every job reports its status twice, pending and then its result, under a name of its own
        contexts = [found[1] for found in eachmatch(r"^\s*STATUS_CONTEXT:\s*(.+?)\s*$"m, tests)]
        @test !isempty(contexts)
        @test allunique(contexts)
        @test count("-f state=pending", tests) == length(contexts)
        @test count("-f state=\"\$state\"", tests) == length(contexts)

        # The tests of a pull request only run when they are asked for
        @test !occursin(r"^\s*pull_request(_target)?:"m, tests)
    end
end

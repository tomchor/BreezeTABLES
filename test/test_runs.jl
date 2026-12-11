# End-to-end tests: small runs of run_case.jl, with restarts, then spectra.jl,
# interpolate_output.py and protocol_files.py, and checks of every file that they write.
#
#     julia --project test/runtests.jl runs
#
# The scripts run as they do in production, as processes of their own with their settings in the
# environment. The runs are small in x and y only. They have the vertical grid, the time step
# and the precision of the production runs:
#
#     flat      flat_u10 on 16 x 16 columns of 20 m. Statistics over the last 8 of its 24 s, and
#               sections at every step, which the statistics are compared with.
#     ridge     ridge1000_u10 on 64 x 4 columns of 160 m, which keeps the ridge at 10240 m.
#               Statistics over the whole run.
#     restart   the same as ridge, in three parts: stopped after its first step, as by the wall
#               time limit of a job; continued to its end; and continued once more from the same
#               checkpoint, as after a job that was killed. It has to give what ridge gives.
#
# See runtests.jl for the settings of this group and for what it needs.

include(joinpath(@__DIR__, "test_output.jl"))

const test_architecture = lowercase(get(ENV, "TABLES_TEST_ARCH", "cpu"))
const python = get(ENV, "TABLES_TEST_PYTHON", "python")

# On GitHub nothing may be skipped for lack of a program
const nothing_skipped = get(ENV, "CI", "false") == "true"

# A value that no field takes, written over the records that a restart has to write again
const marker = 9999f0

const time_series = ("slices", "xy_slices", "sections")

#####
##### The runs
#####

# Settings of run_case.jl that the runs share
const shared_settings = (; TABLES_ARCH = test_architecture, TABLES_STOP_TIME = 24, TABLES_PROGRESS_INTERVAL = 40)

const flat_run = (; case = "flat_u10",
                    settings = (; TABLES_NX = 16, TABLES_NY = 16, TABLES_STATISTICS_WINDOW = 8,
                                  TABLES_SECTION_INTERVAL = 0.2, TABLES_SLICE_INTERVAL = 2),
                    expected = merge(protocol_settings, (; Nx = 16, Ny = 16, stop_time = 24.0, statistics_window = 8.0,
                                                           slice_interval = 2.0, section_interval = 0.2)))

const ridge_run = (; case = "ridge1000_u10",
                     settings = (; TABLES_NX = 64, TABLES_NY = 4, TABLES_DX = 160, TABLES_STATISTICS_WINDOW = 24,
                                   TABLES_SECTION_INTERVAL = 2, TABLES_SLICE_INTERVAL = 2),
                     expected = merge(protocol_settings, (; Nx = 64, Ny = 4, Δx = 160.0, stop_time = 24.0, statistics_window = 24.0,
                                                            slice_interval = 2.0, section_interval = 2.0)))

"""
    run_logged(command, log; settings = (;))

Run `command` and return whether it succeeded. Its output is added to the file `log`. It gets
the environment of this process without its `TABLES_*` variables, and with `settings`.
"""
function run_logged(command, log; settings = (;))
    environment = Dict(name => value for (name, value) in ENV if !startswith(name, "TABLES_"))

    for (name, value) in pairs(settings)
        environment[string(name)] = string(value)
    end

    process = open(log, "a") do io
        println(io, "\n######## ", join(command.exec[max(1, end - 3):end], " "), " ", join(("$name=$value" for (name, value) in pairs(settings)), " "))
        flush(io)
        run(pipeline(ignorestatus(setenv(command, environment)); stdout = io, stderr = io))
    end

    return success(process)
end

"The command that runs a Julia script of the repository as this process runs: same Julia, same options, one thread."
julia_script(script, arguments...) =
    `$(Base.julia_cmd()) --project=$repository --startup-file=no --threads=1 $(joinpath(repository, script)) $arguments`

"The command that runs a Python script of the repository."
python_script(script, arguments...) = `$python $(joinpath(repository, script)) $arguments`

"Run `run_case.jl` for `run` in `directory` with `settings` on top of those of the run."
run_case(run, directory, log; settings = (;)) =
    run_logged(julia_script("run_case.jl", run.case), log;
               settings = merge(shared_settings, run.settings, settings, (; TABLES_OUTPUT_DIR = directory)))

"""
Run `run` in `directory`, then compute its spectra and interpolate its output, as the jobs after a
run do, and write the files of the protocol from the interpolated files. Return whether the run
finished and whether each of the three steps after it did.
"""
function run_and_post_process(run, directory, log)
    ran = run_case(run, directory, log)
    spectra = ran && run_logged(julia_script("spectra.jl", directory, run.case), log)
    interpolated = ran && run_logged(python_script("interpolate_output.py", directory, run.case), log)
    protocol = interpolated && run_logged(python_script("protocol_files.py", directory, run.case, "test"), log)
    return (; ran, spectra, interpolated, protocol)
end

"The last lines of the file `log`, for the message of a test that failed."
function show_log(log; lines = 60)
    isfile(log) || return nothing
    println("######## end of $log")
    foreach(println, last(readlines(log), lines))
    return nothing
end

"The path of the file `kind` of `run` in `directory`."
output_file(run, directory, kind) = joinpath(directory, "tables-$(run.case)_$kind.nc")

"""
Write `marker` over every record after the first one of the time series of `run` in `directory`.
A run that continues from a checkpoint older than its last output finds such records in its
files and has to write them again.
"""
function mark_later_records(run, directory)
    for kind in time_series
        NCDataset(output_file(run, directory, kind), "a") do dataset
            for name in keys(dataset)
                variable = dataset[name].var
                (name != "time" && "time" in dimnames(variable)) || continue
                record = fill(marker, size(variable)[1:end-1])

                for n in 2:size(variable)[end]
                    variable[ntuple(_ -> Colon(), ndims(variable) - 1)..., n] = record
                end
            end
        end
    end

    return nothing
end

"""
Run the restart test of `run` in `directory` and return how each of its three parts went. The
files after the second part are copied to `directory/continued`, because the third part writes
them again.
"""
function run_restarts(run, directory, log)
    # Stops after its first step and writes a checkpoint there, as a job at its wall time limit
    stopped = run_case(run, directory, log; settings = (; TABLES_WALL_TIME_LIMIT = 0))
    files_when_stopped = readdir(directory)

    continued = stopped && run_case(run, directory, log; settings = (; TABLES_PICKUP = true))
    continued || return (; stopped, files_when_stopped, continued, continued_again = false)

    copies = mkpath(joinpath(directory, "continued"))
    final_files = filter(name -> endswith(name, ".nc") || endswith(name, ".done"), readdir(directory))
    foreach(name -> cp(joinpath(directory, name), joinpath(copies, name)), final_files)

    # A job that is killed leaves no final files, and time series that go beyond its last checkpoint
    foreach(kind -> rm(output_file(run, directory, kind)), ("statistics", "snapshot"))
    rm(joinpath(directory, "tables-$(run.case).done"))
    mark_later_records(run, directory)

    continued_again = run_case(run, directory, log; settings = (; TABLES_PICKUP = true))

    return (; stopped, files_when_stopped, continued, continued_again)
end

#####
##### Comparisons
#####

"Test that the file `kind` of `run` is the same in `directory` as in `reference`: every variable, value for value."
function test_same_file(run, directory, reference, kind)
    NCDataset(output_file(run, directory, kind)) do ours
        NCDataset(output_file(run, reference, kind)) do theirs
            @test Set(keys(ours)) == Set(keys(theirs))

            for name in intersect(keys(ours), keys(theirs))
                a, b = raw(ours, name), raw(theirs, name)

                if name == "time"
                    # Every output time once. The clock of a run that continues may differ in its last digits.
                    @test size(a) == size(b) && isapprox(a, b; atol = 1e-9)
                else
                    @test !any(==(marker), a)
                    @test isequal(a, b)
                end
            end

            # The window of the statistics and the time of the snapshot
            haskey(theirs.attrib, "samples_in_time") && @test ours.attrib["samples_in_time"] == theirs.attrib["samples_in_time"]

            for name in ("averaging_start", "averaging_end", "time")
                haskey(theirs.attrib, name) && @test isapprox(ours.attrib[name], theirs.attrib[name]; atol = 1e-9)
            end
        end
    end

    return nothing
end

"Test that all the files of `run` on model levels are the same in `directory` as in `reference`."
function test_same_output(run, directory, reference)
    @testset "$kind" for kind in ("statistics", "snapshot", time_series...)
        @test isfile(output_file(run, directory, kind))
        isfile(output_file(run, directory, kind)) && test_same_file(run, directory, reference, kind)
    end
end

"""
Test the means of the statistics of `run` against its sections, which have the averages along y
at every step: their mean over the averaging window is the mean over y and time. The two are
computed by different code, during the run.
"""
function test_statistics_against_sections(run, directory)
    NCDataset(output_file(run, directory, "statistics")) do statistics
        NCDataset(output_file(run, directory, "sections")) do sections
            (; stop_time, statistics_window) = run.expected
            window = findall(>=(stop_time - statistics_window - 1e-6), raw(sections, "time"))
            @test length(window) == statistics.attrib["samples_in_time"]

            for (mean, section) in (("u_mean", "u"), ("v_mean", "v"), ("w_mean", "w"), ("t_mean", "t"))
                expected = sum(Float64.(sections[section].var[:, :, n]) for n in window) ./ length(window)
                @test largest(raw(statistics, mean) .- expected) <= single_precision(expected)
            end

            # The wind has hardly begun to fluctuate, so the friction velocity is that of the mean wind
            z₁ = raw(statistics, "height")[:, 1] .- raw(statistics, "surface_height")
            speed = sqrt.(raw(statistics, "u_mean")[:, 1] .^ 2 .+ raw(statistics, "v_mean")[:, 1] .^ 2)
            ust = raw(statistics, "ust")
            @test isapprox(ust, von_karman_constant .* speed ./ log.(z₁ ./ protocol_roughness_length); rtol = 1e-3)

            # 10 m/s at 5 m gives 1.02 m/s, and the drag has slowed the lowest level since
            @test all(0.5 .< ust .< von_karman_constant * 10 / log(5 / protocol_roughness_length))
        end
    end

    return nothing
end

#####
##### Spectra of known lines
#####

"""
Write a file with the layout of a snapshot to `directory`, as the snapshot of the case `sines`,
whose lines along y have known spectra. Return the amplitudes that it uses.
"""
function write_sines(directory; Nx = 2, Ny = 16, Nz = 3, Δy = 20.0)
    y = Δy .* ((1:Ny) .- 0.5)
    Ly = Ny * Δy
    wave(n, phase) = reshape(cos.(2π * n .* y ./ Ly .+ phase), 1, Ny, 1)
    amplitude = [i + k / 2 for i in 1:Nx, j in 1:1, k in 1:Nz]

    fields = (; t = 300 .+ amplitude .* wave(3, 0.4),                                  # one wave
                u = amplitude .* wave(1, 1.0) .+ 0.5 .* amplitude .* wave(5, 2.0),     # two waves
                p = 1e5 .+ amplitude .* wave(Ny ÷ 2, π / 2),                           # the shortest wave: ±1 from point to point
                v = fill(4.0, Nx, Ny, Nz),                                             # no variation
                w = randn(Xoshiro(3), Nx, Ny, Nz + 1))                                 # every wave

    NCDataset(joinpath(directory, "tables-sines_snapshot.nc"), "c") do dataset
        defDim(dataset, "x", Nx);  defDim(dataset, "xf", Nx)
        defDim(dataset, "y", Ny);  defDim(dataset, "yf", Ny)
        defDim(dataset, "z", Nz);  defDim(dataset, "zf", Nz + 1)
        defVar(dataset, "y", y, ("y",))

        defVar(dataset, "u", fields.u, ("xf", "y", "z"))
        defVar(dataset, "v", fields.v, ("x", "yf", "z"))
        defVar(dataset, "w", fields.w, ("x", "y", "zf"))
        defVar(dataset, "t", fields.t, ("x", "y", "z"))
        defVar(dataset, "p", fields.p, ("x", "y", "z"))
    end

    return amplitude, fields.w, 2π / Ly
end

function test_spectra_of_sines(directory, log)
    amplitude, w, Δκ = write_sines(directory)
    @test run_logged(julia_script("spectra.jl", directory, "sines"), log)

    NCDataset(joinpath(directory, "tables-sines_spectra.nc")) do spectra
        Nκ = spectra.dim["kappa"]
        @test raw(spectra, "kappa") ≈ Δκ .* (1:Nκ)

        # A wave of amplitude A has the variance A² / 2, all of it at its own wavenumber
        expected(waves...) = [sum(n == m ? (a * amplitude[i, 1, k])^2 / 2 / Δκ : 0.0 for (m, a) in waves) for i in axes(amplitude, 1), n in 1:Nκ, k in axes(amplitude, 3)]
        matches(name, density) = largest(raw(spectra, name) .- density) <= 1e-6 * largest(density)

        @test matches("t", expected(3 => 1))
        @test matches("u", expected(1 => 1, 5 => 0.5))

        # The shortest wave is sampled at its crests and troughs only: its variance is A²
        @test matches("p", expected(Nκ => sqrt(2)))

        @test all(iszero, raw(spectra, "v"))

        # Random lines: the sum over the wavenumbers gives the variance
        variance = dropdims(sum(abs2, w .- sum(w; dims = 2) ./ size(w, 2); dims = 2); dims = 2) ./ size(w, 2)
        total = dropdims(sum(Float64.(raw(spectra, "w")); dims = 2); dims = 2) .* Δκ
        @test isapprox(total, variance; rtol = 1e-6)
    end

    return nothing
end

"""
Write a file with the layout of an interpolated snapshot to `directory`, as that of the case
`sines`, whose lines along y have the spectra of `write_sines`. Its lowest level has no values in
the first column, as below a ridge. Return the amplitudes that it uses, its random lines and the
spacing of the wavenumbers.
"""
function write_interpolated_sines(directory; Nx = 2, Ny = 16, Δy = 20.0)
    y = Δy .* (0:Ny-1)
    Ly = Ny * Δy
    Nz = length(common_levels)
    wave(n, phase) = reshape(cos.(2π * n .* y ./ Ly .+ phase), 1, 1, Ny)
    amplitude = [i + k / 200 for i in 1:Nx, k in 1:Nz, j in 1:1]

    # y starts at zero here, so the shortest wave is at its crests and troughs without a phase
    fields = (; t = 300 .+ amplitude .* wave(3, 0.4),
                u = amplitude .* wave(1, 1.0) .+ 0.5 .* amplitude .* wave(5, 2.0),
                p = 1e5 .+ amplitude .* wave(Ny ÷ 2, 0.0),
                v = fill(4.0, Nx, Nz, Ny),
                w = randn(Xoshiro(3), Nx, Nz, Ny))

    foreach(field -> field[1, 1, :] .= NaN, fields)

    NCDataset(joinpath(directory, "tables-sines_snapshot_interpolated.nc"), "c") do dataset
        defDim(dataset, "x", Nx);  defDim(dataset, "z", Nz);  defDim(dataset, "y", Ny)
        defVar(dataset, "x", Δy .* (0:Nx-1), ("x",))
        defVar(dataset, "y", collect(y), ("y",))
        defVar(dataset, "z", collect(common_levels), ("z",))
        defVar(dataset, "surface_height", zeros(Nx), ("x",))

        # (y, z, x) in the order of Python, as interpolate_output.py writes them
        for name in snapshot_names
            defVar(dataset, name, fields[Symbol(name)], ("x", "z", "y"); fillvalue = NaN,
                   attrib = Dict("long_name" => "line $name", "units" => "1"))
        end
    end

    return amplitude, fields.w, 2π / Ly
end

"The spectra of protocol_files.py of the lines of `write_interpolated_sines`, on the levels of the protocol."
function test_protocol_spectra_of_sines(directory, log)
    amplitude, w, Δκ = write_interpolated_sines(directory)
    @test run_logged(python_script("protocol_files.py", directory, "sines", "test"), log)

    # The statistics are not there: protocol_files.py skips them
    @test sort(readdir(directory)) == ["tables-sines_snapshot_interpolated.nc", "tables_sines_snapshots_breeze_test.nc", "tables_sines_spectra_breeze_test.nc"]

    N = length(protocol_levels)
    defined = trues(size(amplitude, 1), N)
    defined[1, 1] = false

    NCDataset(joinpath(directory, "tables_sines_spectra_breeze_test.nc")) do spectra
        Nκ = spectra.dim["kappa"]
        @test raw(spectra, "kappa") ≈ Δκ .* (1:Nκ)
        @test spectra.dim["z"] == N

        # A wave of amplitude A has the variance A² / 2, all of it at its own wavenumber
        expected(waves...) = [sum(n == m ? (a * amplitude[i, k, 1])^2 / 2 / Δκ : 0.0 for (m, a) in waves) for i in axes(amplitude, 1), k in 1:N, n in 1:Nκ]

        # The spectra in the order (x, z, kappa) of Julia: missing for the missing line, right elsewhere
        function matches(name, density)
            ours = raw(spectra, name)
            return all(isnan, ours[1, 1, :]) && !any(isnan, ours[defined, :]) &&
                   largest(ours[defined, :] .- density[defined, :]) <= 1e-6 * largest(density[defined, :])
        end

        @test matches("t", expected(3 => 1))
        @test matches("u", expected(1 => 1, 5 => 0.5))

        # The shortest wave is sampled at its crests and troughs only: its variance is A²
        @test matches("p", expected(Nκ => sqrt(2)))
        @test matches("v", zeros(size(amplitude, 1), N, Nκ))

        # Random lines: the sum over the wavenumbers gives the variance
        lines = w[:, 1:N, :]
        variance = dropdims(sum(abs2, lines .- sum(lines; dims = 3) ./ size(lines, 3); dims = 3); dims = 3) ./ size(lines, 3)
        total = dropdims(sum(Float64.(raw(spectra, "w")); dims = 3); dims = 3) .* Δκ
        @test isapprox(total[defined], variance[defined]; rtol = 1e-6)
    end

    return nothing
end

#####
##### Interpolation of a profile that is linear in height
#####

"""
Write the statistics and the snapshot of a model without noise over the 1000 m ridge, whose
potential temperature is linear in height, with the code of the repository. Interpolate them,
and test that the line comes back at the heights of the common grid.
"""
function test_interpolation_of_a_line(directory, log)
    case = :ridge1000_u00
    model, _ = small_model(case; noise_amplitude = 0)
    grid = model.grid
    prefix = joinpath(directory, "tables-$case")

    statistics = TurbulenceStatistics(grid; window_start = 0)
    sample!(statistics, model)
    write_statistics(prefix * "_statistics.nc", statistics, model; case_name = case)
    write_snapshot(prefix * "_snapshot.nc", model; case_name = case)

    @test run_logged(python_script("interpolate_output.py", directory, string(case), "statistics", "snapshot"), log)

    heights = node_heights(grid, Center(), Center(), Center())[:, 1, :]
    inside = [heights[i, 1] <= level <= heights[i, end] for i in axes(heights, 1), level in common_levels]
    line = [initial_potential_temperature(case, level) for i in axes(heights, 1), level in common_levels]

    NCDataset(prefix * "_statistics_interpolated.nc") do common
        t = raw(common, "t_mean")
        @test isnan.(t) == .!inside
        @test largest(t[inside] .- line[inside]) < 1e-9

        # Nothing moves in this model
        @test all(iszero, raw(common, "u_mean")[inside]) && all(iszero, raw(common, "wpwp_res")[inside])
    end

    NCDataset(prefix * "_snapshot_interpolated.nc") do common
        for j in 1:common.dim["y"]
            t = common["t"].var[:, :, j]
            @test isnan.(t) == .!inside
            @test largest(t[inside] .- line[inside]) <= single_precision(line)
        end
    end

    # The levels of this model are 100 m apart, so the common grid has several levels between two of them
    @test count(inside[1, :]) > 400

    return nothing
end

#####
##### Tests
#####

@testset "runs" begin
    root = haskey(ENV, "TABLES_TEST_OUTPUT") ? mkpath(abspath(ENV["TABLES_TEST_OUTPUT"])) : mktempdir()
    directories = (; flat = joinpath(root, "flat"), ridge = joinpath(root, "ridge"), restart = joinpath(root, "restart"),
                     sines = joinpath(root, "sines"), protocol_sines = joinpath(root, "protocol_sines"),
                     line = joinpath(root, "line"), animations = joinpath(root, "animations"))

    # Nothing of an earlier test may be left: a run would continue its files
    foreach(directory -> rm(directory; recursive = true, force = true), directories)
    foreach(mkpath, directories)
    log_file(name) = joinpath(root, "$name.log")
    foreach(name -> rm(log_file(name); force = true), keys(directories))

    @info "Files of the runs in $root"

    has_python = success(pipeline(ignorestatus(`$python -c "import numpy, scipy, xarray, netCDF4"`); stdout = devnull, stderr = devnull))
    @test has_python
    has_python || error("The group `runs` needs Python with the packages of test/requirements.txt: `$python` does not have them.")

    # The three sets of runs at once, each in a process of its own. Tests are not recorded from
    # other tasks, so the tasks only return what happened.
    flat = @async run_and_post_process(flat_run, directories.flat, log_file(:flat))
    ridge = @async run_and_post_process(ridge_run, directories.ridge, log_file(:ridge))
    restart = @async run_restarts(ridge_run, directories.restart, log_file(:restart))

    # Meanwhile, what needs no run
    @testset "spectra of known lines" test_spectra_of_sines(directories.sines, log_file(:sines))
    @testset "spectra of known lines on the common grid" test_protocol_spectra_of_sines(directories.protocol_sines, log_file(:protocol_sines))
    @testset "interpolation of a profile that is linear in height" test_interpolation_of_a_line(directories.line, log_file(:line))

    @testset "interpolate_output.py without its files" begin
        # A file that is not there is skipped, and a name that is not a file of a run is an error
        empty = mktempdir()
        @test run_logged(python_script("interpolate_output.py", empty, "flat_u00"), log_file(:line))
        @test isempty(readdir(empty))
        @test !run_logged(python_script("interpolate_output.py", empty, "flat_u00", "spectra"), log_file(:line))
    end

    @testset "protocol_files.py without its files" begin
        # The files that are not there are skipped. The parts of the names of the protocol are
        # separated by underscores, which a surname cannot have.
        empty = mktempdir()
        @test run_logged(python_script("protocol_files.py", empty, "flat_u00", "test"), log_file(:line))
        @test isempty(readdir(empty))
        @test !run_logged(python_script("protocol_files.py", empty, "flat_u00", "two_names"), log_file(:line))
    end

    flat, ridge, restart = fetch(flat), fetch(ridge), fetch(restart)

    @testset "the runs and their post-processing finish" begin
        @test flat.ran && flat.spectra && flat.interpolated && flat.protocol
        @test ridge.ran && ridge.spectra && ridge.interpolated && ridge.protocol
        @test restart.stopped && restart.continued && restart.continued_again

        all(flat) || show_log(log_file(:flat))
        all(ridge) || show_log(log_file(:ridge))
        (restart.stopped && restart.continued && restart.continued_again) || show_log(log_file(:restart))

        for (run, directory) in ((flat_run, directories.flat), (ridge_run, directories.ridge), (ridge_run, directories.restart))
            @test isfile(joinpath(directory, "tables-$(run.case).done"))
            @test isfile(joinpath(directory, "tables-$(run.case)_checkpoint_iteration0.jld2"))
        end
    end

    # The files of a run are checked even if a step after it failed: what that step did not
    # write then fails its own test
    if flat.ran
        test_output(directories.flat, flat_run.case; settings = flat_run.expected, complete = true)
        @testset "statistics and sections of every step" test_statistics_against_sections(flat_run, directories.flat)
    end

    ridge.ran && test_output(directories.ridge, ridge_run.case; settings = ridge_run.expected, complete = true)

    @testset "restart" begin
        @testset "a run that stops at its wall time limit" begin
            # It has made a checkpoint where it stopped and none of the files of a finished run
            done = "tables-$(ridge_run.case).done"
            @test restart.stopped
            @test any(name -> occursin(r"_checkpoint_iteration[1-9][0-9]*\.jld2$", name), restart.files_when_stopped)
            @test !(done in restart.files_when_stopped)
            @test !any(endswith("_statistics.nc"), restart.files_when_stopped) && !any(endswith("_snapshot.nc"), restart.files_when_stopped)
            @test occursin("Stopped by the wall time limit", read(log_file(:restart), String))
        end

        if ridge.ran && restart.continued
            @testset "continued to its end" test_same_output(ridge_run, joinpath(directories.restart, "continued"), directories.ridge)
        end

        if ridge.ran && restart.continued_again
            @testset "continued again from a checkpoint older than its output" test_same_output(ridge_run, directories.restart, directories.ridge)
        end
    end

    @testset "animations" begin
        if !(ridge.ran && ridge.interpolated)
            @test_skip "the ridge run or its interpolation did not finish"
        elseif isnothing(Sys.which("ffmpeg")) && !nothing_skipped
            @info "No ffmpeg: the animation scripts are not run"
            @test_skip "no ffmpeg"
        else
            # The scripts name their files after the directory of the run
            arguments = (directories.ridge, ridge_run.case, directories.animations)
            @test run_logged(python_script("animate.py", arguments...), log_file(:animations))
            @test run_logged(python_script("animate_interpolation.py", arguments...), log_file(:animations))

            for name in ("tables-ridge.mp4", "tables-ridge_final.png", "tables-ridge_interpolation.mp4", "tables-ridge_interpolation_final.png")
                @test filesize(joinpath(directories.animations, name)) > 0
            end
        end
    end
end

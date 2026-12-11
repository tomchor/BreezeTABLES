# Checks of the files of a finished TABLES run: the statistics, the snapshot, the time series,
# the spectra, what interpolate_output.py makes of them on the common grid, and the files of the
# protocol that protocol_files.py makes of those.
#
#     julia --project test/test_output.jl output_directory case_name [setting=value ...]
#
# The tests of the repository call `test_output` on their small runs (test_runs.jl). As a script
# it checks any run, the production runs among them, and then expects what the protocol asks for:
# 512 x 1024 columns of 20 m, a step of 0.2 s, 3 h, the statistics over the last 30 minutes, and
# time series every minute. The settings change that, with the names of `protocol_settings`
# below, for example `Nx=64 Ny=128 stop_time=1200`. Files that a run does not have, such as the
# time series of the runs that saved them in another format, are reported and skipped.
#
# Everything is read from the NetCDF files, so the script loads neither Breeze nor Oceananigans.
# What the files should hold is computed here from the protocol and with the test's own
# interpolation (utilities.jl). Large fields are read and compared a level or a row at a time,
# on a spread of them.

@isdefined(interpolate_columns) || include(joinpath(@__DIR__, "utilities.jl"))

const protocol_settings = (; Nx = 512, Ny = 1024,            # columns along x and y (Section 1.1)
                             Δx = 20.0,                      # horizontal spacing in m
                             Δz = 10.0,                      # vertical spacing in m below 3 km (Section 1.2)
                             levels = 363,                   # number of levels of the production runs
                             Δt = 0.2,                       # time step in s (Section 1.6)
                             stop_time = 10800.0,            # duration in s (Section 2)
                             statistics_window = 1800.0,     # length in s of the averaging at the end
                             slice_interval = 60.0,          # time in s between slices
                             section_interval = 60.0)        # time in s between sections

# Heights of the common grid (Section 5), continued to the top of the domain. The offset is the
# one of the organizers' routine.
const common_levels = (5:10:4995) .+ 1e-6

# The levels of the common grid in the files of the protocol: those below 3 km
const protocol_levels = filter(<(protocol_damping_base), common_levels)

const protocol_contents = ("statistics", "snapshots", "spectra")

const statistics_names = string.((protocol_means..., protocol_second_moments..., protocol_third_moments...))
const snapshot_names = ("u", "v", "w", "t", "p")

#####
##### Helpers
#####

"Whether the file `path` is there. A missing file fails a test if the run has to be `complete`, and is reported otherwise."
function available(path, complete)
    isfile(path) && return true
    complete ? (@test isfile(path)) : (@info "No $(basename(path)): skipped")
    return false
end

"Twice the spacing of single-precision numbers at the largest of `values`: what rounding to single precision may change."
single_precision(values) = 2 * Float64(eps(Float32(largest(values))))

"x of the cell centers and of the cell faces, and the terrain height at both, for a case and its settings."
function horizontal_grid(case, settings)
    (; Nx, Δx) = settings
    centers = Δx .* ((1:Nx) .- 0.5)
    faces = Δx .* (0:Nx-1)
    terrain = terrain_height.(centers, ridge_height(case), Nx * Δx)
    return centers, faces, terrain
end

"""
Test the heights `height[x, z]` of the cell centers of a file: the terrain of the protocol, levels
that follow it with linear decay up to a lid at 5 km, and the spacing of the settings below 3 km.
Return the heights of the levels where the terrain is zero.
"""
function test_center_heights(height, case, settings)
    terrain = last(horizontal_grid(case, settings))

    # The levels over flat ground, from the column with the lowest terrain
    reference = (height[1, :] .- terrain[1]) ./ (1 - terrain[1] / protocol_domain_height)

    @test size(height) == (settings.Nx, settings.levels)
    @test isapprox(height, level_height.(reference', terrain); atol = 1e-7)

    uniform = round(Int, protocol_damping_base / settings.Δz)
    @test isapprox(reference[1:uniform], settings.Δz .* ((1:uniform) .- 0.5); atol = 1e-7)
    @test all(diff(reference) .> 0) && reference[end] < protocol_domain_height

    return reference
end

"The index of the level of `heights[x, level]` that is at `target[x]`, which has to be one of them."
function matching_level(heights, target)
    k = argmin([largest(heights[:, k] .- target) for k in axes(heights, 2)])
    @test heights[:, k] == target
    return k
end

"The index of the value of `coordinate` that equals `value`."
function matching_index(coordinate, value)
    n = argmin(abs.(coordinate .- value))
    @test coordinate[n] == value
    return n
end

#####
##### Statistics (Sections 3 to 5 of the protocol)
#####

function test_statistics_file(prefix, case, settings)
    path = prefix * "_statistics.nc"
    @test isfile(path)
    isfile(path) || return nothing

    NCDataset(path) do dataset
        (; Nx, Δx, Δt, stop_time, statistics_window) = settings

        @testset "variables" begin
            # The names of Sections 3.1 and 3.2. A run without an explicit closure cannot give the
            # subfilter-scale terms and the dissipation rates, and its file says so.
            names = Set(keys(dataset))
            @test names == Set((statistics_names..., "ust", "x", "z", "height", "surface_height"))
            @test isempty(intersect(names, string.(protocol_variables_without_closure)))

            note = get(dataset.attrib, "missing_variables", "")
            @test occursin("_sfs", note) && occursin("eps", note) && occursin("eps_t", note)

            # One field for each variable, along x and the levels (z, x in the order of Python and ncdump)
            for name in statistics_names
                variable = dataset[name]
                @test dimnames(variable) == ("x", "z")
                @test eltype(variable.var) == Float64
                @test haskey(variable.attrib, "units") && haskey(variable.attrib, "long_name")
            end

            @test dimnames(dataset["ust"]) == ("x",)
            @test dataset["ust"].attrib["units"] == "m s-1"
            @test dataset["t_mean"].attrib["units"] == "K" && dataset["p_mean"].attrib["units"] == "Pa"
        end

        @testset "averaging" begin
            # Every time step of the window is a sample: its two ends are both in it
            @test dataset.attrib["samples_in_time"] == round(Int, statistics_window / Δt) + 1
            @test isapprox(dataset.attrib["averaging_start"], stop_time - statistics_window; atol = 1e-6)
            @test isapprox(dataset.attrib["averaging_end"], stop_time; atol = 1e-6)
            @test isapprox(dataset.attrib["time"], stop_time; atol = 1e-6)
            @test occursin(string(case), dataset.attrib["title"])
            @test occursin("Breeze", dataset.attrib["model"])
        end

        height = raw(dataset, "height")
        surface = raw(dataset, "surface_height")
        terrain = last(horizontal_grid(case, settings))

        @testset "grid" begin
            # Section 5: x starts at zero
            @test isapprox(raw(dataset, "x"), Δx .* (0:Nx-1); atol = 1e-9)
            @test isapprox(surface, terrain; atol = 1e-8)
            test_center_heights(height, case, settings)
        end

        fields = Dict(name => raw(dataset, name) for name in statistics_names)
        ust = raw(dataset, "ust")

        @testset "values" begin
            @test all(all(isfinite, field) for field in values(fields)) && all(isfinite, ust)

            # A dry atmosphere between 300 K at the surface and 315 K at 5 km, below 1000 hPa
            @test all(295 .< fields["t_mean"] .< 320)
            @test all(4e4 .< fields["p_mean"] .< 1.001e5)
            @test all(0.5 .< fields["rho"] .< 1.25)
            @test all(diff(fields["p_mean"]; dims = 2) .< 0)

            # A variance is not negative, up to the rounding of the raw moments that it is the
            # difference of
            rounding(name) = 1e-12 * (1 + largest(fields[name]))^2
            variances = ("upup_res" => "u_mean", "vpvp_res" => "v_mean", "wpwp_res" => "w_mean", "tptp_res" => "t_mean")
            for (variance, mean) in variances
                @test minimum(fields[variance]) >= -rounding(mean)
            end

            # A covariance is bounded by its two variances
            pairs = (("upvp_res", "upup_res", "vpvp_res"), ("upwp_res", "upup_res", "wpwp_res"), ("vpwp_res", "vpvp_res", "wpwp_res"),
                     ("uptp_res", "upup_res", "tptp_res"), ("vptp_res", "vpvp_res", "tptp_res"), ("wptp_res", "wpwp_res", "tptp_res"))
            means = Dict(variances)
            for (covariance, first_variance, second_variance) in pairs
                bound = sqrt.(max.(fields[first_variance], 0) .* max.(fields[second_variance], 0))
                slack = 1e-10 * (1 + largest(fields[means[first_variance]])) * (1 + largest(fields[means[second_variance]]))
                @test all(abs.(fields[covariance]) .<= bound .* (1 + 1e-6) .+ slack)
            end
        end

        @testset "friction velocity (Section 3.1)" begin
            # u★ is the mean of κ |U| / log(z₁ / z₀) at the lowest level, so it lies between that
            # expression for the mean wind and for the root of the mean square of the wind
            z₁ = height[:, 1] .- surface
            log_law = von_karman_constant ./ log.(z₁ ./ protocol_roughness_length)
            mean_square = fields["u_mean"][:, 1] .^ 2 .+ fields["v_mean"][:, 1] .^ 2
            fluctuations = max.(fields["upup_res"][:, 1], 0) .+ max.(fields["vpvp_res"][:, 1], 0)

            @test all(ust .>= 0)
            @test all(ust .>= log_law .* sqrt.(mean_square) .* (1 - 1e-9) .- 1e-12)
            @test all(ust .<= log_law .* sqrt.(mean_square .+ fluctuations) .* (1 + 1e-9) .+ 1e-12)
        end
    end

    return nothing
end

#####
##### Snapshot (Section 3.1)
#####

function test_snapshot_file(prefix, case, settings)
    path = prefix * "_snapshot.nc"
    @test isfile(path)
    isfile(path) || return nothing

    NCDataset(path) do snapshot
        (; Nx, Ny, Δx, stop_time) = settings
        centers, faces, terrain = horizontal_grid(case, settings)

        @testset "variables" begin
            @test Set(keys(snapshot)) == Set((snapshot_names..., "x", "xf", "y", "yf", "z", "zf", "height", "height_u", "height_w"))

            # Every field at its own points of the staggered grid, in single precision
            @test dimnames(snapshot["u"]) == ("xf", "y", "z")
            @test dimnames(snapshot["v"]) == ("x", "yf", "z")
            @test dimnames(snapshot["w"]) == ("x", "y", "zf")
            @test dimnames(snapshot["t"]) == dimnames(snapshot["p"]) == ("x", "y", "z")
            @test all(eltype(snapshot[name].var) == Float32 for name in snapshot_names)
            @test all(haskey(snapshot[name].attrib, "units") for name in snapshot_names)

            # The state at the end of the run
            @test isapprox(snapshot.attrib["time"], stop_time; atol = 1e-6)
            @test occursin(string(case), snapshot.attrib["title"])
        end

        @testset "grid" begin
            @test isapprox(raw(snapshot, "x"), centers; atol = 1e-9) && isapprox(raw(snapshot, "xf"), faces; atol = 1e-9)
            @test isapprox(raw(snapshot, "y"), Δx .* ((1:Ny) .- 0.5); atol = 1e-9) && isapprox(raw(snapshot, "yf"), Δx .* (0:Ny-1); atol = 1e-9)

            height = raw(snapshot, "height")
            test_center_heights(height, case, settings)

            # The faces in z: from the terrain to the lid, with the cell centers halfway
            height_w = raw(snapshot, "height_w")
            @test isapprox(height_w[:, 1], terrain; atol = 1e-8)
            @test all(height_w[:, end] .== protocol_domain_height)
            @test isapprox(centers_of_bounded_faces(height_w, 2), height; atol = 1e-7)

            # The faces in x: at the mean height of the two cells that they separate
            @test isapprox(raw(snapshot, "height_u"), (height .+ circshift(height, (1, 0))) ./ 2; atol = 1e-7)
        end

        @testset "values" begin
            for k in spread(snapshot.dim["z"], 12)
                t = snapshot["t"].var[:, :, k]
                p = snapshot["p"].var[:, :, k]
                @test all(isfinite, t) && all(290 .< t .< 320)
                @test all(isfinite, p) && all(4f4 .< p .< 1.001f5)
                @test all(all(isfinite, snapshot[name].var[:, :, k]) for name in ("u", "v", "w"))
            end
        end
    end

    return nothing
end

#####
##### Slices and sections during the run
#####

"Test the time axis of a time series: every multiple of `interval` up to the end of the run, once."
function test_times(dataset, interval, settings)
    times = raw(dataset, "time")
    expected = 0:interval:settings.stop_time

    @test length(times) == length(expected)
    @test all(diff(times) .> 0)
    length(times) == length(expected) && @test largest(times .- expected) < 1e-6

    return times
end

function test_slices_file(prefix, case, settings)
    NCDataset(prefix * "_slices.nc") do slices
        (; Ny, Δx) = settings
        terrain = last(horizontal_grid(case, settings))
        times = test_times(slices, settings.slice_interval, settings)

        # One x-z plane in the middle of the domain, every field at its own points
        @test dimnames(slices["t"]) == ("x", "y", "z", "time")
        @test dimnames(slices["u"]) == ("xf", "y", "z", "time")
        @test dimnames(slices["v"]) == ("x", "yf", "z", "time")
        @test dimnames(slices["w"]) == ("x", "y", "zf", "time")
        @test slices.dim["y"] == slices.dim["yf"] == 1
        @test raw(slices, "y") ≈ [Δx * (Ny ÷ 2 - 0.5)] && raw(slices, "yf") ≈ [Δx * (Ny ÷ 2 - 1)]
        @test all(eltype(slices[name].var) == Float32 for name in ("u", "v", "w", "t"))
        @test occursin(string(case), slices.attrib["title"])

        height = raw(slices, "height")
        test_center_heights(height, case, settings)
        @test isapprox(raw(slices, "surface_height"), terrain; atol = 1e-8)
        @test isapprox(raw(slices, "height_w")[:, 1], terrain; atol = 1e-8)

        # The first record is the initial condition of the protocol: the profiles of Section 2
        # at the true heights, with noise of up to 0.25 K on the potential temperature
        t = Float64.(slices["t"].var[:, 1, :, 1])
        u = Float64.(slices["u"].var[:, 1, :, 1])
        noise = t .- initial_potential_temperature.(case, height)
        @test largest(noise) <= protocol_noise_amplitude + single_precision(t)
        @test largest(noise) > 0.2
        @test largest(u .- initial_wind.(case, raw(slices, "height_u"))) <= single_precision(10)
        @test all(iszero, slices["v"].var[:, 1, :, 1])
        @test all(iszero, slices["w"].var[:, 1, 2:end, 1])

        for n in spread(length(times), 6)
            @test all(all(isfinite, slices[name].var[:, :, :, n]) for name in ("u", "v", "w", "t"))
        end
    end

    return nothing
end

function test_xy_slices_file(prefix, case, settings)
    NCDataset(prefix * "_xy_slices.nc") do slices
        test_times(slices, settings.slice_interval, settings)

        # One model level, the one whose w is nearest to 500 m over flat ground
        @test dimnames(slices["t"]) == ("x", "y", "z", "time")
        @test dimnames(slices["w"]) == ("x", "y", "zf", "time")
        @test slices.dim["z"] == slices.dim["zf"] == 1
        @test abs(only(raw(slices, "zf")) - 500) <= settings.Δz / 2
        @test only(raw(slices, "z")) ≈ only(raw(slices, "zf")) + settings.Δz / 2
        @test all(eltype(slices[name].var) == Float32 for name in ("u", "v", "w", "t"))
        @test all(isfinite, slices["w"].var[:, :, 1, end])
    end

    return nothing
end

function test_sections_file(prefix, case, settings)
    NCDataset(prefix * "_sections.nc") do sections
        terrain = last(horizontal_grid(case, settings))
        times = test_times(sections, settings.section_interval, settings)

        # Averages along y at the cell centers
        names = ("u", "v", "w", "t", "ww", "wt")
        @test all(dimnames(sections[name]) == ("x", "z", "time") for name in names)
        @test all(eltype(sections[name].var) == Float32 for name in names)
        @test occursin(string(case), sections.attrib["title"])

        height = raw(sections, "height")
        test_center_heights(height, case, settings)
        @test isapprox(raw(sections, "surface_height"), terrain; atol = 1e-8)

        # The first record: the mean of the noise along y is much smaller than the noise
        t = Float64.(sections["t"].var[:, :, 1])
        @test largest(t .- initial_potential_temperature.(case, height)) <= protocol_noise_amplitude
        @test largest(sections["u"].var[:, :, 1] .- initial_wind.(case, height)) <= largest(initial_wind.(case, height)) * 0.2 + 1e-6

        for n in spread(length(times), 6)
            @test all(all(isfinite, sections[name].var[:, :, n]) for name in names)
            @test all(>=(0), sections["ww"].var[:, :, n])
        end
    end

    return nothing
end

"""
Test that the snapshot is the last record of the time series: of the x-z slice and of the x-y
slice as they are, and of the sections after the average along y. The three are written by
different parts of the code.
"""
function test_snapshot_against_time_series(prefix, case, settings; complete)
    NCDataset(prefix * "_snapshot.nc") do snapshot
        if available(prefix * "_slices.nc", complete)
            NCDataset(prefix * "_slices.nc") do slices
                j = matching_index(raw(snapshot, "y"), only(raw(slices, "y")))
                jᶠ = matching_index(raw(snapshot, "yf"), only(raw(slices, "yf")))

                for (name, row) in (("u", j), ("w", j), ("t", j), ("v", jᶠ))
                    @test slices[name].var[:, 1, :, end] == snapshot[name].var[:, row, :]
                end
            end
        end

        if available(prefix * "_xy_slices.nc", complete)
            NCDataset(prefix * "_xy_slices.nc") do slices
                k = matching_level(raw(snapshot, "height"), raw(slices, "height")[:, 1])
                kᶠ = matching_level(raw(snapshot, "height_w"), raw(slices, "height_w")[:, 1])

                for (name, level) in (("u", k), ("v", k), ("t", k), ("w", kᶠ))
                    @test slices[name].var[:, :, 1, end] == snapshot[name].var[:, :, level]
                end
            end
        end

        if available(prefix * "_sections.nc", complete)
            NCDataset(prefix * "_sections.nc") do sections
                along_y(values) = vec(sum(values; dims = 2)) ./ size(values, 2)

                for k in spread(snapshot.dim["z"], 12)
                    u = centers_of_periodic_faces(Float64.(snapshot["u"].var[:, :, k]), 1)
                    v = centers_of_periodic_faces(Float64.(snapshot["v"].var[:, :, k]), 2)
                    w = (Float64.(snapshot["w"].var[:, :, k]) .+ Float64.(snapshot["w"].var[:, :, k+1])) ./ 2
                    t = Float64.(snapshot["t"].var[:, :, k])

                    for (name, values) in (("u", u), ("v", v), ("w", w), ("t", t))
                        section = sections[name].var[:, k, end]
                        @test largest(section .- along_y(values)) <= single_precision(values)
                    end
                end
            end
        end
    end

    return nothing
end

#####
##### Spectra (Section 3.2)
#####

function test_spectra_file(prefix, case, settings)
    NCDataset(prefix * "_spectra.nc") do spectra
        NCDataset(prefix * "_snapshot.nc") do snapshot
            (; Ny, Δx) = settings

            # One spectrum along y for every x and level, at the wavenumbers 2π n / Ly
            Δκ = 2π / (Ny * Δx)
            @test isapprox(raw(spectra, "kappa"), Δκ .* (1:Ny÷2); rtol = 1e-12)
            @test spectra["kappa"].attrib["units"] == "rad m-1"
            @test Set(keys(spectra)) == Set((snapshot_names..., "kappa", "x", "xf", "z", "zf", "height", "height_u", "height_w"))

            for name in ("x", "xf", "height", "height_u", "height_w")
                @test raw(spectra, name) == raw(snapshot, name)
            end

            @testset "$name" for name in snapshot_names
                x_dimension, y_dimension, z_dimension = dimnames(snapshot[name])
                @test dimnames(spectra[name]) == (x_dimension, "kappa", z_dimension)
                @test eltype(spectra[name].var) == Float32

                # The sum of a spectrum over the wavenumbers, times their spacing, is the variance
                # of its line along y
                for k in spread(snapshot.dim[z_dimension], 8)
                    line = Float64.(snapshot[name].var[:, :, k])
                    variance = vec(sum(abs2, line .- sum(line; dims = 2) ./ Ny; dims = 2)) ./ Ny
                    density = Float64.(spectra[name].var[:, :, k])

                    @test all(>=(0), density)
                    @test largest(vec(sum(density; dims = 2)) .* Δκ .- variance) <= 1e-5 * largest(variance)
                end
            end
        end
    end

    return nothing
end

#####
##### Common grid (Section 5)
#####

"Test the heights of the common grid in a file of interpolate_output.py, and return them."
function test_common_levels(common)
    levels = raw(common, "z")

    # Every 10 m from 5 m, with the offset of the organizers' routine. Up to 3 km these are the
    # levels of the protocol.
    @test length(levels) == length(common_levels) && isapprox(levels, common_levels; atol = 1e-9)
    @test count(<(protocol_damping_base), levels) == 300
    @test occursin("interpolation_tables.py", common.attrib["vertical_grid"])

    return levels
end

"""
Test `theirs`, a field of a file on the common grid, against `values` on model levels at the
cell centers, which are interpolated here: the same points are missing, and the others agree to
`tolerance`.
"""
function test_interpolated_field(theirs, values, heights, levels; tolerance)
    ours = interpolate_columns(values, heights, levels)
    defined = .!isnan.(ours)

    @test isnan.(theirs) == isnan.(ours)
    isnan.(theirs) == isnan.(ours) && @test largest(theirs[defined] .- ours[defined]) <= tolerance

    return nothing
end

function test_interpolated_statistics(prefix, case, settings)
    NCDataset(prefix * "_statistics.nc") do model
        NCDataset(prefix * "_statistics_interpolated.nc") do common
            levels = test_common_levels(common)
            heights = raw(model, "height")

            @test Set(keys(common)) == Set((statistics_names..., "ust", "surface_height", "x", "z"))
            @test raw(common, "x") == raw(model, "x")

            # What does not depend on height is unchanged
            @test raw(common, "ust") == raw(model, "ust")
            @test raw(common, "surface_height") == raw(model, "surface_height")

            # The file is in double precision, as the statistics on model levels
            for name in statistics_names
                @test dimnames(common[name]) == ("x", "z")  # (z, x) in the order of the routine
                @test eltype(common[name].var) == Float64
                @test common[name].attrib["units"] == model[name].attrib["units"]

                values = raw(model, name)
                test_interpolated_field(raw(common, name), values, heights, levels; tolerance = 1e-12 * largest(values))
            end

            # A level has a value where it lies between the lowest and the highest cell center of
            # its column, and nowhere else: not below the terrain, and not in the half cell above it
            below = [level < heights[i, 1] for i in axes(heights, 1), level in levels]
            above = [level > heights[i, end] for i in axes(heights, 1), level in levels]
            missing_values = isnan.(raw(common, "t_mean"))
            @test missing_values == (below .| above)

            # The two highest levels are above the highest cell center in every case
            @test all(missing_values[:, end-1:end])

            if ridge_height(case) == 0
                # Over flat ground the cell centers below 3 km are the levels of the common grid, up
                # to the offset: the interpolation gives the input back, changed by 1e-7 of the
                # difference between two levels at most
                @test !any(missing_values[:, 1:end-2])
                uniform = 1:300

                for name in statistics_names
                    values = raw(model, name)
                    changes = abs.(raw(common, name)[:, uniform] .- values[:, uniform])
                    allowed = 1.01e-7 .* abs.(values[:, uniform.+1] .- values[:, uniform]) .+ 1e-13 * largest(values)
                    @test all(changes .<= allowed)
                end
            else
                # Over a ridge the lowest cell center is above 5 m everywhere, because the levels
                # are measured from the foot of the ridge: the lowest level of the common grid is empty
                @test all(missing_values[:, 1])
                @test all(heights[:, 1] .> levels[1])
            end
        end
    end

    return nothing
end

function test_interpolated_snapshot(prefix, case, settings)
    NCDataset(prefix * "_snapshot.nc") do model
        NCDataset(prefix * "_snapshot_interpolated.nc") do common
            levels = test_common_levels(common)
            heights = raw(model, "height")
            Ny = model.dim["y"]

            @test Set(keys(common)) == Set((snapshot_names..., "surface_height", "x", "y", "z"))

            # Section 5: the horizontal coordinates start at zero
            @test raw(common, "x") == raw(model, "x") .- minimum(raw(model, "x"))
            @test raw(common, "y") == raw(model, "y") .- minimum(raw(model, "y"))
            @test raw(common, "surface_height") == raw(model, "height_w")[:, 1]

            # All five fields at the cell centers
            north(j) = mod1(j + 1, Ny)
            centered = Dict(
                "u" => j -> centers_of_periodic_faces(Float64.(model["u"].var[:, j, :]), 1),
                "v" => j -> (Float64.(model["v"].var[:, j, :]) .+ Float64.(model["v"].var[:, north(j), :])) ./ 2,
                "w" => j -> centers_of_bounded_faces(Float64.(model["w"].var[:, j, :]), 2),
                "t" => j -> Float64.(model["t"].var[:, j, :]),
                "p" => j -> Float64.(model["p"].var[:, j, :]))

            @testset "$name" for name in snapshot_names
                @test dimnames(common[name]) == ("x", "z", "y")  # (y, z, x) in the order of the routine
                @test eltype(common[name].var) == Float32
                @test common[name].attrib["units"] == model[name].attrib["units"]

                for j in spread(Ny, 24)
                    values = centered[name](j)
                    test_interpolated_field(common[name].var[:, :, j], values, heights, levels; tolerance = 2 * single_precision(values))
                end
            end
        end
    end

    return nothing
end

"Test the interpolated file of the time series `kind`, which is `slices` or `sections`."
function test_interpolated_time_series(prefix, case, kind, settings)
    NCDataset(prefix * "_$kind.nc") do model
        NCDataset(prefix * "_$(kind)_interpolated.nc") do common
            levels = test_common_levels(common)
            heights = raw(model, "height")
            names = [name for name in keys(model) if "time" in dimnames(model[name]) && name != "time"]

            @test Set(keys(common)) == Set((names..., "surface_height", "x", "z", "time"))
            @test raw(common, "x") == raw(model, "x") .- minimum(raw(model, "x"))
            @test raw(common, "time") == raw(model, "time")
            @test raw(common, "surface_height") == raw(model, "surface_height")

            @testset "$name" for name in names
                dimensions = dimnames(model[name])
                sliced = any(in(dimensions), ("y", "yf"))

                @test dimnames(common[name]) == ("x", "z", "time")  # (time, z, x) in the order of Python
                @test eltype(common[name].var) == Float32
                @test common[name].attrib["units"] == model[name].attrib["units"]

                # A slice keeps its position along y, which differs by half a cell for v
                sliced && @test common[name].attrib["y"] == only(raw(model, "yf" in dimensions ? "yf" : "y"))

                for n in spread(model.dim["time"], 6)
                    values = Float64.(sliced ? model[name].var[:, 1, :, n] : model[name].var[:, :, n])
                    "xf" in dimensions && (values = centers_of_periodic_faces(values, 1))
                    "zf" in dimensions && (values = centers_of_bounded_faces(values, 2))
                    test_interpolated_field(common[name].var[:, :, n], values, heights, levels; tolerance = 2 * single_precision(values))
                end
            end
        end
    end

    return nothing
end

#####
##### Files of the protocol (Section 5), written by protocol_files.py
#####

"""
The path of the file `content` of `case` in `directory` under the name of the protocol,
`tables_<case>_<content>_breeze_<surname>.nc` whatever the surname, or `nothing` if there is none.
"""
function protocol_file(directory, case, content)
    pattern = Regex("^tables_$(case)_$(content)_breeze_[A-Za-z0-9-]+\\.nc\$")
    names = filter(name -> occursin(pattern, name), readdir(directory))
    @test length(names) <= 1
    return isempty(names) ? nothing : joinpath(directory, first(names))
end

"Test the heights of a file of the protocol: the 300 levels of the common grid below 3 km."
function test_protocol_levels(dataset)
    levels = raw(dataset, "z")
    @test length(levels) == 300 && isapprox(levels, protocol_levels; atol = 1e-9)
    @test occursin("2995 m", dataset.attrib["vertical_grid"]) && occursin("interpolation_tables.py", dataset.attrib["vertical_grid"])
    return nothing
end

"""
Test the file of the protocol `path` against the file of interpolate_output.py that it is made
of, `interpolated`: the same variables with the same dimensions, precision, names and units, the
same values at the levels of the protocol, which are the lowest ones of `interpolated`, and the
same attributes but the description of the vertical grid. A field with a dimension y is compared
on a spread of rows along y.
"""
function test_protocol_copy(path, interpolated)
    NCDataset(path) do ours
        NCDataset(interpolated) do theirs
            test_protocol_levels(ours)
            N = length(protocol_levels)

            @test Set(keys(ours)) == Set(keys(theirs))
            @test raw(ours, "z") == raw(theirs, "z")[1:N]

            for name in intersect(keys(ours), keys(theirs))
                name == "z" && continue
                dimensions = dimnames(theirs[name])

                @test dimnames(ours[name]) == dimensions
                @test eltype(ours[name].var) == eltype(theirs[name].var)
                for key in ("long_name", "units")
                    @test get(ours[name].attrib, key, nothing) == get(theirs[name].attrib, key, nothing)
                end

                if !("z" in dimensions)
                    @test raw(ours, name) == raw(theirs, name)
                elseif dimensions == ("x", "z")
                    @test isequal(raw(ours, name), theirs[name].var[:, 1:N])
                else
                    @test dimensions == ("x", "z", "y")
                    for j in spread(theirs.dim["y"], 24)
                        @test isequal(ours[name].var[:, :, j], theirs[name].var[:, 1:N, j])
                    end
                end
            end

            for (key, value) in theirs.attrib
                key == "vertical_grid" || @test get(ours.attrib, key, nothing) == value
            end
        end
    end

    return nothing
end

"""
Test the spectra of the protocol `path` against its snapshots, `snapshots`: one spectrum along y
at every x and level, at the wavenumbers 2π n / Ly, missing where the line of the snapshots is
missing, and whose sum times the spacing of the wavenumbers is the variance of its line.
"""
function test_protocol_spectra(path, snapshots, settings)
    NCDataset(path) do spectra
        NCDataset(snapshots) do lines
            (; Ny, Δx) = settings
            Δκ = 2π / (Ny * Δx)

            test_protocol_levels(spectra)
            @test isapprox(raw(spectra, "kappa"), Δκ .* (1:Ny÷2); rtol = 1e-12)
            @test spectra["kappa"].attrib["units"] == "rad m-1"
            @test Set(keys(spectra)) == Set((snapshot_names..., "kappa", "x", "z", "surface_height"))

            for name in ("x", "z", "surface_height")
                @test raw(spectra, name) == raw(lines, name)
            end

            @testset "$name" for name in snapshot_names
                @test dimnames(spectra[name]) == ("x", "z", "kappa")  # (kappa, z, x) in the order of Python
                @test eltype(spectra[name].var) == Float32

                for k in spread(length(protocol_levels), 12)
                    line = Float64.(lines[name].var[:, k, :])
                    density = Float64.(spectra[name].var[:, k, :])

                    # Below the terrain a line has no values, and its spectrum none either
                    missing_lines = vec(all(isnan, line; dims = 2))
                    @test vec(any(isnan, line; dims = 2)) == missing_lines
                    @test isnan.(density) == repeat(missing_lines, 1, size(density, 2))

                    defined = .!missing_lines
                    variance = vec(sum(abs2, line .- sum(line; dims = 2) ./ Ny; dims = 2))[defined] ./ Ny
                    @test all(>=(0), density[defined, :])
                    @test largest(vec(sum(density[defined, :]; dims = 2)) .* Δκ .- variance) <= 1e-5 * largest(variance)
                end
            end
        end
    end

    return nothing
end

"""
Test the files of the protocol of `case` in `directory`, if they are there or `complete`, against
the interpolated files that they are made of.
"""
function test_protocol_files(directory, case, settings; complete)
    prefix = joinpath(directory, "tables-$case")
    paths = Dict(content => protocol_file(directory, case, content) for content in protocol_contents)

    for content in protocol_contents
        if isnothing(paths[content])
            complete ? (@test !isnothing(paths[content])) : @info "No $content file of the protocol: skipped"
        end
    end

    isnothing(paths["statistics"]) || @testset "statistics" test_protocol_copy(paths["statistics"], prefix * "_statistics_interpolated.nc")
    isnothing(paths["snapshots"]) || @testset "snapshots" test_protocol_copy(paths["snapshots"], prefix * "_snapshot_interpolated.nc")
    isnothing(paths["spectra"]) || isnothing(paths["snapshots"]) ||
        @testset "spectra" test_protocol_spectra(paths["spectra"], paths["snapshots"], settings)

    return nothing
end

#####
##### All of the files of a run
#####

"""
    test_output(directory, case; settings = protocol_settings, complete = false)

Test the files of the finished run of `case` in `directory` against `settings`, which are those
of the protocol unless given. The statistics and the snapshot have to be there. With `complete`,
so do the time series, the spectra, the interpolated files and the files of the protocol.
Otherwise the ones that are missing are reported and skipped.
"""
function test_output(directory, case; settings = protocol_settings, complete = false)
    case = string(case)
    prefix = joinpath(directory, "tables-$case")
    has(file) = available("$(prefix)_$file.nc", complete)

    @testset "files of $case" begin
        @testset "statistics" test_statistics_file(prefix, case, settings)
        @testset "snapshot" test_snapshot_file(prefix, case, settings)

        has("slices") && @testset "x-z slices" test_slices_file(prefix, case, settings)
        has("xy_slices") && @testset "x-y slices" test_xy_slices_file(prefix, case, settings)
        has("sections") && @testset "sections" test_sections_file(prefix, case, settings)

        # The checks below read the snapshot, whose absence has failed a test above
        if isfile(prefix * "_snapshot.nc")
            @testset "snapshot and time series" test_snapshot_against_time_series(prefix, case, settings; complete)
            has("spectra") && @testset "spectra" test_spectra_file(prefix, case, settings)
        end

        @testset "common grid" begin
            isfile(prefix * "_statistics.nc") && has("statistics_interpolated") &&
                @testset "statistics" test_interpolated_statistics(prefix, case, settings)

            isfile(prefix * "_snapshot.nc") && has("snapshot_interpolated") &&
                @testset "snapshot" test_interpolated_snapshot(prefix, case, settings)

            for kind in ("slices", "sections")
                isfile("$(prefix)_$kind.nc") && has("$(kind)_interpolated") &&
                    @testset "$kind" test_interpolated_time_series(prefix, case, kind, settings)
            end
        end

        @testset "files of the protocol" test_protocol_files(directory, case, settings; complete)
    end

    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) >= 2 || error("Usage: julia --project test/test_output.jl output_directory case_name [setting=value ...]")

    # Settings on the command line, with dx, dz and dt for Δx, Δz and Δt
    names = Dict("dx" => :Δx, "dz" => :Δz, "dt" => :Δt)
    given = map(ARGS[3:end]) do argument
        name, value = split(argument, "=")
        name = get(names, name, Symbol(name))
        haskey(protocol_settings, name) || error("Unknown setting $name. The settings are $(keys(protocol_settings)), with dx, dz and dt.")
        name => parse(typeof(protocol_settings[name]), value)
    end

    test_output(ARGS[1], ARGS[2]; settings = merge(protocol_settings, (; given...)))
end

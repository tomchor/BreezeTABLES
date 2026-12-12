# Tests of the turbulence statistics of protocol_output.jl against the definitions of the
# protocol (Sections 3 and 4 of Rauchoecker_QJRMS_TABLES.pdf), and of the two files that
# run_case.jl writes at the end of a run.
#
#     julia --project test/runtests.jl statistics
#
# The statistics are accumulated in a kernel as sums of raw moments, from which
# `protocol_statistics` forms the central moments. The tests give that kernel random states and
# compute every statistic a second time, straight from its definition
#
#     ⟨a′b′⟩ = ⟨(a - ⟨a⟩) (b - ⟨b⟩)⟩,   with ⟨⟩ the average over y and over the samples,
#
# with their own interpolation of the velocities to the cell centers.

"Set random winds, potential temperature and density in `model`."
function randomize!(model, rng)
    grid = model.grid
    u, v, w = XFaceField(grid), YFaceField(grid), ZFaceField(grid)
    θ, ρ = CenterField(grid), CenterField(grid)

    random(field) = randn(rng, size(interior(field))...)

    interior(u) .= 3 .+ random(u)
    interior(v) .= -1 .+ random(v)
    interior(w) .= 0.5 .* random(w)
    interior(θ) .= 300 .+ 2 .* random(θ)
    interior(ρ) .= interior(model.dynamics.reference_state.density) .* (1 .+ 0.02 .* random(ρ))

    set!(model; ρ, θ, u, v, w, enforce_mass_conservation = false)

    return nothing
end

"The fields that the statistics are made of, at the cell centers, as arrays `(x, y, z)`."
function centered_state(model)
    u, v, w = model.velocities

    return (; u = centers_of_periodic_faces(values_of(u), 1),
              v = centers_of_periodic_faces(values_of(v), 2),
              w = centers_of_bounded_faces(values_of(w), 3),
              t = values_of(model.formulation.potential_temperature),
              p = values_of(model.dynamics.pressure),
              rho = values_of(model.dynamics.total_density))
end

"Average of an array `(x, y, z)` over y."
average_along_y(values) = dropdims(sum(values; dims = 2); dims = 2) ./ size(values, 2)

"Average over y and over the `samples` of the array that `quantity` returns for each sample."
average(quantity, samples) = sum(average_along_y(quantity(sample)) for sample in samples) ./ length(samples)

"The moment `name` of the protocol from its definition, for states at the cell centers."
function moment_from_definition(name, samples)
    fluctuation(sample, field) = sample[field] .- reshape(average(s -> s[field], samples), size(sample[field], 1), 1, :)
    return average(sample -> reduce((a, b) -> a .* b, [fluctuation(sample, field) for field in factors(name)]), samples)
end

"Height above the terrain of the lowest cell centers of `grid`, for each x."
function lowest_level_height(grid)
    faces = node_heights(grid, Center(), Center(), Face())
    return (faces[:, 1, 2] .- faces[:, 1, 1]) ./ 2
end

@testset "statistics" begin
    @testset "names of the moments" begin
        @test factors(:upwp_res) == [:u, :w]
        @test factors(:tptp_res) == [:t, :t]
        @test factors(:uppp) == [:u, :p]
        @test factors(:vpvpup) == [:v, :v, :u]
        @test factors(:wpwptp) == [:w, :w, :t]
        @test_throws ErrorException factors(:u_mean)
    end

    # Over the 1000 m ridge, where the levels slope and the lowest one is thinner over the crest
    model, case = small_model(:ridge1000_u10; Nx = 16, Ny = 6, Δx = 640)
    grid = model.grid
    Nx, Ny, Nz = size(grid)

    statistics = TurbulenceStatistics(grid; window_start = 0)
    @test_throws ErrorException protocol_statistics(statistics, grid)  # nothing sampled yet

    rng = Xoshiro(1)
    samples = map(1:4) do n
        randomize!(model, rng)
        sample!(statistics, model)
        centered_state(model)
    end

    fields, ust = protocol_statistics(statistics, grid)

    @testset "moments against their definitions (Sections 3 and 4)" begin
        @test statistics.samples[] == 4
        @test Set(keys(fields)) == Set((protocol_means..., protocol_second_moments..., protocol_third_moments...))
        @test all(size(field) == (Nx, Nz) for field in fields)

        # The states differ from sample to sample and along y, with a wind through the levels
        @test largest(samples[1].u .- samples[2].u) > 1 && largest(samples[1].w) > 0.1

        @testset "$name" for (name, field) in zip(protocol_means, (:u, :v, :w, :t, :p, :rho))
            expected = average(sample -> sample[field], samples)
            @test largest(fields[name] .- expected) <= 1e-12 * largest(expected)
        end

        # The sums are in double precision, and a central moment is a small difference of raw
        # moments: with p near 1e5 Pa, that leaves 1e-9 of the largest value and more
        @testset "$name" for name in (protocol_second_moments..., protocol_third_moments...)
            expected = moment_from_definition(name, samples)
            @test largest(expected) > 0
            @test largest(fields[name] .- expected) <= 1e-9 * largest(expected)
        end

        # A variance is a mean of squares
        for name in (:upup_res, :vpvp_res, :wpwp_res, :tptp_res)
            @test all(>(0), fields[name])
        end
    end

    @testset "friction velocity (Section 3.1)" begin
        # u★ = κ |U(z₁)| / log(z₁ / z₀) from the wind at the lowest level, whose height z₁ above
        # the terrain varies along the ridge, averaged over y and over the samples
        z₁ = lowest_level_height(grid)
        @test z₁[Nx÷2+1] < z₁[1]

        expected = average(samples) do sample
            von_karman_constant .* sqrt.(sample.u[:, :, 1:1] .^ 2 .+ sample.v[:, :, 1:1] .^ 2) ./ log.(z₁ ./ protocol_roughness_length)
        end

        @test size(ust) == (Nx,)
        @test largest(ust .- vec(expected)) <= 1e-12 * largest(expected)
        @test all(>(0), ust)
    end

    @testset "friction velocity and wall model" begin
        # The friction velocity of the statistics is that of the logarithmic law, as Section 3.1
        # defines it, with its own κ and z₀. Without heating, the wall model of tables.jl is
        # that law: for a uniform wind over flat ground, u★² is its stress over the density.
        flat, _ = small_model(:flat_u00; noise_amplitude = 0, kinematic_heat_flux = 0)
        set!(flat; u = 6, v = -8)

        one_sample = TurbulenceStatistics(flat.grid; window_start = 0)
        sample!(one_sample, flat)
        _, friction_velocity = protocol_statistics(one_sample, flat.grid)

        state = Oceananigans.fields(flat)
        τˣ = x_momentum_flux(2, 2, flat.grid, flat.clock, state, wall_drag_coefficient(flat))
        τʸ = y_momentum_flux(2, 2, flat.grid, flat.clock, state, wall_drag_coefficient(flat))
        ρ = flat.dynamics.dry_density[2, 2, 1]

        @test all(≈(friction_velocity[1]), friction_velocity)
        @test friction_velocity[2] ≈ von_karman_constant * 10 / log(50 / protocol_roughness_length)
        @test friction_velocity[2]^2 ≈ hypot(τˣ, τʸ) / ρ
        @test τˣ < 0 < τʸ   # against the wind

        # With the heat flux of the protocol the surface layer is unstable, and the stress of
        # the wall model is larger than u★² of the statistics: by 20 % at the 50 m of this grid
        heated, _ = small_model(:flat_u00; noise_amplitude = 0)
        set!(heated; u = 6, v = -8)

        state = Oceananigans.fields(heated)
        τˣ = x_momentum_flux(2, 2, heated.grid, heated.clock, state, wall_drag_coefficient(heated))
        τʸ = y_momentum_flux(2, 2, heated.grid, heated.clock, state, wall_drag_coefficient(heated))
        ρ = heated.dynamics.dry_density[2, 2, 1]

        @test hypot(τˣ, τʸ) / ρ ≈ reference_friction_velocity(10, 50)^2
        @test 1.19 < hypot(τˣ, τʸ) / ρ / friction_velocity[2]^2 < 1.22
        @test τˣ / τʸ ≈ 6 / -8
    end

    @testset "the files of the statistics and of the snapshot" begin
        directory = mktempdir()

        @testset "statistics" begin
            path = write_statistics(joinpath(directory, "statistics.nc"), statistics, model; case_name = :ridge1000_u10)

            NCDataset(path) do dataset
                for name in keys(fields)
                    @test raw(dataset, string(name)) == fields[name]
                end

                @test raw(dataset, "ust") == ust
                @test dataset.attrib["samples_in_time"] == 4

                # The file says which wall model the run had
                @test dataset.attrib["wall_model"] == wall_model_description(wall_drag_coefficient(model))
                @test occursin("Monin-Obukhov similarity", dataset.attrib["wall_model"])

                # Section 5: x from zero. The levels are given by their heights.
                @test raw(dataset, "x") == grid.Lx / Nx .* (0:Nx-1)
                @test raw(dataset, "height") == node_heights(grid, Center(), Center(), Center())[:, 1, :]
                @test raw(dataset, "surface_height") == node_heights(grid, Center(), Center(), Face())[:, 1, 1]
            end
        end

        @testset "snapshot" begin
            path = write_snapshot(joinpath(directory, "snapshot.nc"), model; case_name = :ridge1000_u10)
            u, v, w = model.velocities

            # The fields of the model as they are, in single precision and at their own points
            NCDataset(path) do dataset
                @test raw(dataset, "u") == Float32.(values_of(u))
                @test raw(dataset, "v") == Float32.(values_of(v))
                @test raw(dataset, "w") == Float32.(values_of(w))
                @test raw(dataset, "t") == Float32.(values_of(model.formulation.potential_temperature))
                @test raw(dataset, "p") == Float32.(values_of(model.dynamics.pressure))
                @test dataset.attrib["wall_model"] == wall_model_description(wall_drag_coefficient(model))

                @test raw(dataset, "height") == node_heights(grid, Center(), Center(), Center())[:, 1, :]
                @test raw(dataset, "height_u") == node_heights(grid, Face(), Center(), Center())[:, 1, :]
                @test raw(dataset, "height_w") == node_heights(grid, Center(), Center(), Face())[:, 1, :]
            end
        end
    end

    @testset "averaging window" begin
        quiet, _ = small_model(:flat_u00; Nx = 8)
        simulation = tables_simulation(quiet; stop_time = 2)
        window = TurbulenceStatistics(quiet.grid; window_start = 1)

        # Call the statistics as the simulation does at the model time `time`, and return the number of samples
        function samples_at(time)
            quiet.clock.time = time
            window(simulation)
            return window.samples[]
        end

        @test samples_at(0.6) == 0
        @test samples_at(0.8) == 0
        @test samples_at(1.0 - 1e-12) == 1   # the start of the window, which the clock reaches up to rounding
        @test samples_at(1.2) == 2

        # A simulation calls back twice at a time that it has set its clock to. That state has
        # been sampled.
        @test samples_at(1.2) == 2
        @test samples_at(1.2 + 1e-13) == 2
        @test samples_at(1.4) == 3

        @test window.first_sample_time[] ≈ 1.0 && window.last_sample_time[] == 1.4
    end

    @testset "restart inside the averaging window" begin
        directory = mktempdir()

        # As run_case.jl sets a run up: the statistics are a callback with a name, and the
        # checkpoints hold its sums
        function simulation_with_statistics()
            small, _ = small_model(:ridge100_u00)
            simulation = tables_simulation(small; stop_time = 1.6, progress_interval = 1000)
            sums = TurbulenceStatistics(small.grid; window_start = 0.4)
            add_callback!(simulation, sums, IterationInterval(1); name = :statistics)
            simulation.output_writers[:checkpointer] = Checkpointer(small; dir = directory, prefix = "restart", schedule = IterationInterval(4))
            return simulation, sums
        end

        simulation, reference = simulation_with_statistics()
        quietly(() -> run!(simulation))
        @test reference.samples[] == 7   # iterations 2 to 8

        # Continue from the checkpoint of iteration 4, which has three of the samples
        rm(joinpath(directory, "restart_iteration8.jld2"))
        simulation, restarted = simulation_with_statistics()
        quietly(() -> run!(simulation; pickup = 4))

        @test iteration(simulation) == 8
        @test restarted.samples[] == reference.samples[]
        @test restarted.first_sample_time[] == reference.first_sample_time[]
        @test restarted.last_sample_time[] == reference.last_sample_time[]
        @test restarted.moment_sums == reference.moment_sums
        @test restarted.friction_velocity_sum == reference.friction_velocity_sum
    end
end

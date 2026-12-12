# Tests of tables.jl: the setup of the cases against the protocol (Rauchoecker_QJRMS_TABLES.pdf).
#
#     julia --project test/runtests.jl setup
#
# The numbers of the protocol come from utilities.jl and from the organizers' sounding files, not
# from tables.jl. The models are small (see small_models.jl) and take at most twenty time steps.

const sounding_directory = joinpath(repository, "Rauchoecker_QJRMS_TABLES", "ModelSetUps", "TABLES_soundings")

"""
Read the organizers' sounding file of `case`. Return the values at the surface (pressure in hPa,
potential temperature in K, water vapor in g/kg) and a matrix with one row for each level:
height in m, potential temperature in K, water vapor in g/kg, and u and v in m/s.
"""
function read_sounding(case)
    terrain, wind = split(string(case), "_")
    path = joinpath(sounding_directory, "input_sounding_teamx_$(wind)_$(terrain)")
    rows = [parse.(Float64, split(line)) for line in eachline(path) if !startswith(line, "|") && !isempty(strip(line))]
    return rows[1], permutedims(reduce(hcat, rows[2:end]))
end

"Whether every element of `values` is within `rtol` of its element of `expected`, or within `atol` where that is smaller."
close_to(values, expected; rtol, atol) = all(abs.(values .- expected) .<= rtol .* abs.(expected) .+ atol)

"Volume integral of ρθ, in kg K."
function heat_content(model)
    grid = model.grid
    ρθ = model.formulation.potential_temperature_density
    Nx, Ny, Nz = size(grid)
    return sum(ρθ[i, j, k] * Vᶜᶜᶜ(i, j, k, grid) for i in 1:Nx, j in 1:Ny, k in 1:Nz)
end

"Volume integral of ρu, in kg m/s."
function x_momentum(model)
    grid = model.grid
    ρu = model.momentum.ρu
    Nx, Ny, Nz = size(grid)
    return sum(ρu[i, j, k] * Vᶠᶜᶜ(i, j, k, grid) for i in 1:Nx, j in 1:Ny, k in 1:Nz)
end

@testset "setup" begin
    Δt = 0.2

    #####
    ##### Cases and initial profiles (Section 2)
    #####

    @testset "cases and initial profiles (Section 2)" begin
        @test length(tables_case_names) == 6
        @test_throws ArgumentError tables_case(:flat_u05)

        @testset "$name" for name in tables_case_names
            case = tables_case(name)
            surface, levels = read_sounding(name)
            z, θ, qᵛ, u, v = eachcol(levels)

            # The file: 1000 hPa and 300 K at the surface, dry, levels every 10 m to above the domain
            @test surface == [1000, 300, 0]
            @test z == 10:10:z[end] && z[end] >= protocol_domain_height
            @test all(iszero, qᵛ) && all(iszero, v)

            # The profiles of tables.jl are those of the file at every level
            @test largest(case.sounding.(z) .- θ) < 1e-6
            @test largest(case.wind.(z) .- u) < 1e-6
            @test case.sounding(0) == surface[2]

            # So are the profiles that the tests use to check the output
            @test largest(initial_potential_temperature.(name, z) .- θ) < 1e-6
            @test largest(initial_wind.(name, z) .- u) < 1e-6

            # Section 1.7: the geostrophic wind is the wind of the free atmosphere in the profile
            @test case.geostrophic_wind == u[end] == geostrophic_wind(name)

            # Section 1.8
            @test case.ridge_height == ridge_height(name)

            # GPU kernels only take plain data, in the precision of the model
            for FT in (Float64, Float32)
                profiles = tables_case(name, FT)
                @test isbits(profiles.sounding) && isbits(profiles.wind)
                @test profiles.sounding(FT(1020)) isa FT && profiles.wind(FT(1200)) isa FT
            end
        end
    end

    #####
    ##### Grid (Sections 1.1, 1.2 and 1.8)
    #####

    @testset "vertical levels (Section 1.2)" begin
        faces = vertical_faces()
        spacings = diff(faces)
        centers = (faces[1:end-1] .+ faces[2:end]) ./ 2

        @test faces[1] == 0 && faces[end] == protocol_domain_height
        @test length(spacings) == 363   # the number of levels of the production runs
        @test length(spacings) >= 250   # what the protocol asks for at least

        # 10 m up to the base of the damping layer, which is more than the 2 km of the protocol
        @test faces[301] == protocol_damping_base
        @test all(==(10), spacings[1:300])

        # Stretched above: by 5 % a level at most, up to 40 m
        ratios = spacings[301:end] ./ spacings[300:end-1]
        @test all(1 - 1e-9 .<= ratios .<= 1.05 + 1e-9)
        @test maximum(spacings) <= 40

        # Below 3 km the cell centers are the heights of the common grid (Section 5): 5, 15, ...
        @test centers[1:300] == 5:10:2995

        @test_throws ArgumentError vertical_faces(uniform_height = 2995)
    end

    @testset "grid at full size (Sections 1.1 and 1.8)" begin
        reference_faces = vertical_faces()
        reference_centers = (reference_faces[1:end-1] .+ reference_faces[2:end]) ./ 2

        # A grid stores its coordinates and, with a ridge, the terrain as fields in (x, y): it
        # is small even at full size
        @testset "$name" for name in (:flat_u00, :ridge100_u00, :ridge1000_u00)
            grid = tables_grid(CPU(), Float64, tables_case(name))
            Nx, Ny, Nz = size(grid)
            height = ridge_height(name)

            @test (Nx, Ny, Nz) == (512, 1024, 363)
            @test (grid.Lx, grid.Ly, grid.Lz) == (10240, 20480, protocol_domain_height)
            @test Oceananigans.Grids.topology(grid) == (Periodic, Periodic, Bounded)
            @test all(>=(3), Oceananigans.Grids.halo_size(grid))  # what the fifth-order advection needs

            x = xnodes(grid, Center())
            @test x ≈ 10:20:10230
            @test ynodes(grid, Center()) ≈ 10:20:20470
            @test xnodes(grid, Face())[1] == 0 && ynodes(grid, Face())[1] == 0

            # The terrain of Section 1.8 at the cell centers: the valley at the edges of the
            # domain, the crest in the middle, and no change along y
            terrain = [znode(i, 1, 1, grid, Center(), Center(), Face()) for i in 1:Nx]
            @test isapprox(terrain, terrain_height.(x, height, grid.Lx); atol = 1e-9)
            @test all(znode(i, j, 1, grid, Center(), Center(), Face()) == terrain[i] for i in spread(Nx, 9), j in spread(Ny, 5))

            if height > 0
                @test argmax(terrain) in (256, 257) && terrain[256] ≈ terrain[257]
                @test argmin(terrain) in (1, 512) && terrain[1] ≈ terrain[512]
                @test 0 <= height - maximum(terrain) < 1e-4 * height
                @test 0 <= minimum(terrain) < 1e-4 * height
                @test grid.z isa TerrainFollowingVerticalDiscretization
            else
                @test all(iszero, terrain)
            end

            # A rigid lid at 5 km, and levels that follow the terrain less and less with height
            columns = spread(Nx, 17)
            @test all(znode(i, 1, Nz + 1, grid, Center(), Center(), Face()) == protocol_domain_height for i in 1:Nx)
            @test all(isapprox(znode(i, 1, k, grid, Center(), Center(), Center()), level_height(reference_centers[k], terrain[i]); atol = 1e-8)
                      for i in columns, k in 1:Nz)

            # At the cell faces in x the terrain is the mean of the two cells. The interpolation
            # of the output relies on it when it moves u to the cell centers.
            @test all(isapprox(znode(i, 1, 1, grid, Face(), Center(), Face()), (terrain[i] + terrain[mod1(i - 1, Nx)]) / 2; atol = 1e-9) for i in 1:Nx)
        end
    end

    #####
    ##### Rayleigh damping (Section 1.3)
    #####

    @testset "Rayleigh damping (Section 1.3)" begin
        # Eq. (1): nothing up to 3 km, the full coefficient at the top
        @test damping_rate(3000) == 0 && damping_rate(2000) == 0
        @test damping_rate(4000) ≈ protocol_damping_coefficient / 2
        @test damping_rate(5000) ≈ protocol_damping_coefficient

        @testset "$name" for name in (:flat_u10, :ridge1000_u10)
            case = tables_case(name)
            grid = small_grid(case)
            Nx, Ny, Nz = size(grid)

            parameters = (; damping_coefficient = protocol_damping_coefficient, damping_base = protocol_damping_base,
                            domain_height = protocol_domain_height, case.sounding, case.wind)

            # A state far from the initial profiles
            state = (; u = fill(3.0, Nx, Ny, Nz), v = fill(2.0, Nx, Ny, Nz), w = fill(1.0, Nx, Ny, Nz + 1), θ = fill(310.0, Nx, Ny, Nz))

            zᵘ = node_heights(grid, Face(), Center(), Center())
            zᵛ = node_heights(grid, Center(), Face(), Center())
            zʷ = node_heights(grid, Center(), Center(), Face())
            zᶜ = node_heights(grid, Center(), Center(), Center())

            # Every field is damped toward its initial profile at the true height of its node,
            # which over a ridge is not the height of the level over flat ground
            j = 2
            columns = (1, Nx ÷ 4, Nx ÷ 2 + 1)
            @test all(isapprox(u_damping(i, j, k, grid, nothing, state, parameters), -damping_rate(zᵘ[i, j, k]) * (3 - initial_wind(name, zᵘ[i, j, k])); atol = 1e-14) for i in columns, k in 1:Nz)
            @test all(isapprox(v_damping(i, j, k, grid, nothing, state, parameters), -damping_rate(zᵛ[i, j, k]) * 2; atol = 1e-14) for i in columns, k in 1:Nz)
            @test all(isapprox(w_damping(i, j, k, grid, nothing, state, parameters), -damping_rate(zʷ[i, j, k]) * 1; atol = 1e-14) for i in columns, k in 1:Nz+1)
            @test all(isapprox(θ_damping(i, j, k, grid, nothing, state, parameters), -damping_rate(zᶜ[i, j, k]) * (310 - initial_potential_temperature(name, zᶜ[i, j, k])); atol = 1e-12) for i in columns, k in 1:Nz)

            # The damping reaches lower model levels over the crest than over the valley
            @test count(!iszero, [u_damping(Nx ÷ 2 + 1, j, k, grid, nothing, state, parameters) for k in 1:Nz]) >=
                  count(!iszero, [u_damping(1, j, k, grid, nothing, state, parameters) for k in 1:Nz]) > 0
        end
    end

    #####
    ##### Coriolis force, large-scale pressure gradient and damping in the model (Sections 1.3 and 1.7)
    #####

    @testset "Coriolis force, geostrophic wind and damping in the model (Sections 1.3 and 1.7)" begin
        f = protocol_coriolis_parameter

        # Without heating and without noise, so that the wind is all that changes
        quiet = (; noise_amplitude = 0, kinematic_heat_flux = 0)

        model, case = small_model(:flat_u10; quiet...)
        z = node_heights(model.grid, Center(), Center(), Center())[1, 1, :]

        # Levels that the drag at the surface does not reach in a few steps
        away = findall(>(400), z)
        @test model.coriolis.f == f

        @testset "the model damps every field" begin
            # The four fields share the parameters, which the response of u and v below tests
            for (name, damping) in ((:ρu, u_damping), (:ρv, v_damping), (:ρw, w_damping), (:ρθ, θ_damping))
                @test occursin(string(nameof(damping)), string(typeof(model.forcing[name])))
            end
        end

        @testset "the initial wind is in geostrophic balance" begin
            for n in 1:5
                time_step!(model, Δt)
            end

            u, v, w = model.velocities
            @test largest(values_of(u)[:, :, away] .- 10) < 1e-9
            @test largest(values_of(v)[:, :, away]) < 1e-9
            @test largest(values_of(w)) < 1e-9

            # The drag has slowed the lowest level down and nothing else
            @test all(<(10), values_of(u)[:, :, 1])
        end

        @testset "response to a wind that differs from the geostrophic one" begin
            δu, δv = 1.0, 0.5
            model, case = small_model(:flat_u10; quiet...)
            set!(model; u = 10 + δu, v = δv)
            time_step!(model, Δt)

            u, v, w = model.velocities
            u_tendency = (values_of(u) .- (10 + δu)) ./ Δt
            v_tendency = (values_of(v) .- δv) ./ Δt

            # Eqs. (3) and (4) of the protocol: the Coriolis force acts on the difference from the
            # geostrophic wind. Eq. (1): the damping acts on the difference from the initial wind.
            rate = reshape(damping_rate.(z[away]), 1, 1, :)
            @test close_to(u_tendency[:, :, away], f * δv .- rate .* δu; rtol = 2e-3, atol = 2e-8)
            @test close_to(v_tendency[:, :, away], -f * δu .- rate .* δv; rtol = 2e-3, atol = 2e-8)

            # Both parts are there: the Coriolis force alone below 3 km, and mostly damping at the top
            below = findall(<(protocol_damping_base), z[away])
            @test close_to(u_tendency[:, :, away[below]], f * δv; rtol = 2e-3, atol = 0)
            @test u_tendency[1, 1, end] < -0.9 * protocol_damping_coefficient * δu
        end
    end

    #####
    ##### Surface fluxes (Section 1.4)
    #####

    @testset "surface heat flux (Section 1.4)" begin
        # The flux of 0.12 K m/s is per horizontal area, as the organizers confirmed: the heat that
        # enters is the same with and without a ridge. Per area of the sloping surface it would be
        # 2.3 % more over the 1000 m ridge, and 0.023 % more over the 100 m ridge.
        @testset "$name" for name in (:flat_u00, :ridge100_u00, :ridge1000_u00)
            model, case = small_model(name; noise_amplitude = 0)
            grid = model.grid
            Nx, Ny, Nz = size(grid)
            ρ = model.dynamics.dry_density

            horizontal_area = sum(Azᶜᶜᶜ(i, j, 1, grid) for i in 1:Nx, j in 1:Ny)
            @test horizontal_area ≈ grid.Lx * grid.Ly

            expected = protocol_heat_flux * Δt * sum(ρ[i, j, 1] * Azᶜᶜᶜ(i, j, 1, grid) for i in 1:Nx, j in 1:Ny)

            before = heat_content(model)
            time_step!(model, Δt)
            @test isapprox(heat_content(model) - before, expected; rtol = 1e-5)

            # The flux that the model is given, with the density of the lowest cell
            fields = Oceananigans.fields(model)
            @test potential_temperature_flux(1, 1, grid, model.clock, fields, (; kinematic_heat_flux = protocol_heat_flux)) ==
                  ρ[1, 1, 1] * protocol_heat_flux
        end

        # Surface pressure of 1000 hPa at z = 0, which is the foot of the ridge
        model, case = small_model(:flat_u00; noise_amplitude = 0)
        reference = model.dynamics.reference_state
        @test model.dynamics.base_pressure == 100000
        @test isapprox(reference.pressure[1, 1, 1] + reference.density[1, 1, 1] * 9.81 * 50, 100000; rtol = 1e-4)
    end

    @testset "wall model (Section 1.4)" begin
        κ, z₀ = von_karman_constant, protocol_roughness_length
        buoyancy_flux = gravitational_acceleration * protocol_heat_flux / surface_potential_temperature

        logarithmic = SimilarityDragCoefficient(; roughness_length = z₀)
        heated = SimilarityDragCoefficient(; roughness_length = z₀, buoyancy_flux)

        @testset "without heating: the logarithmic law" begin
            # At the 5 m of the lowest level of the production runs, whatever the wind
            @test all(logarithmic(U, 5.0) ≈ (κ / log(50))^2 for U in (0.0, 0.3, 10.0))

            # The same without a stability function, also over a heated surface
            unstratified = SimilarityDragCoefficient(; roughness_length = z₀, buoyancy_flux, stability_function = nothing)
            @test unstratified(3.0, 5.0) ≈ (κ / log(50))^2
        end

        @testset "stability function" begin
            # Where the surface layer is unstable the dimensionless shear is that of Högström
            # (1996), and the Ψ of Breeze is its integral: φ = 1 - ζ dΨ/dζ on both sides of ζ = 0
            parameters = StabilityFunction(Float64)
            @test all(dimensionless_shear(ζ, parameters) ≈ reference_shear(ζ) for ζ in (-100.0, -1.0, -0.01, 0.0))

            for ζ in (-50.0, -2.0, -0.3, -0.01, 0.02, 0.5, 3.0)
                δ = 1e-5 * abs(ζ)
                slope = (integrated_stability_momentum(ζ + δ, parameters) - integrated_stability_momentum(ζ - δ, parameters)) / 2δ
                @test isapprox(dimensionless_shear(ζ, parameters), 1 - ζ * slope; rtol = 1e-7)
            end
        end

        @testset "with the heat flux of the protocol" begin
            # The friction velocity u★ = √Cᴰ |U| gives the wind profile of similarity theory,
            # κ |U| / u★ = ∫ φ(z / L) d(log z) from z₀ to z₁ with L = -u★³ θ₀ / (κ g w′θ′), which
            # utilities.jl integrates numerically: at the 5 m of the production runs, at the 4 m
            # over the crest of the 1000 m ridge, and at the 50 m of the small models
            for z₁ in (5.0, 4.0, 50.0), U in (0.1, 0.5, 1.0, 3.0, 10.0)
                @test isapprox(heated(U, z₁), reference_drag_coefficient(U, z₁); rtol = 1e-9)
            end

            # More drag than under the logarithmic law, and the more so the weaker the wind: at
            # 5 m, 2 % more in a wind of 10 m/s and 2.5 times as much at 1 m/s
            ratios = [heated(U, 5.0) / logarithmic(U, 5.0) for U in (10.0, 3.0, 1.0, 0.3)]
            @test issorted(ratios)
            @test 1.01 < ratios[1] < 1.03
            @test 2.4 < ratios[3] < 2.5

            # The iteration has converged
            converged = SimilarityDragCoefficient(; roughness_length = z₀, buoyancy_flux, iterations = 20)
            @test all(isapprox(heated(U, 5.0), converged(U, 5.0); rtol = 1e-12) for U in (0.1, 1.0, 10.0))

            # In calm air the coefficient is that of a wind of 0.1 m/s: it stays finite, and the
            # stress vanishes with the wind
            @test heated(0.0, 5.0) == heated(0.1, 5.0)
            @test isfinite(heated(0.0, 5.0))

            # Under a downward heat flux the relations of similarity theory have no solution in weak wind
            @test_throws ArgumentError SimilarityDragCoefficient(; roughness_length = z₀, buoyancy_flux = -buoyancy_flux)
        end

        @testset "what a GPU kernel needs" begin
            # Plain data, and results in the precision of the model
            for FT in (Float64, Float32)
                coefficient = SimilarityDragCoefficient(FT; roughness_length = z₀, buoyancy_flux)
                @test isbits(coefficient)
                @test @inferred(coefficient(FT(3), FT(5))) isa FT
                @test isapprox(coefficient(FT(3), FT(5)), heated(3.0, 5.0); rtol = 1e-5)
            end
        end

        @testset "wall model of $name" for name in (:flat_u10, :ridge1000_u00)
            # The roughness length of the protocol, the buoyancy flux g w′θ′ / θ₀ of its heat
            # flux, and the stability function of Högström (1996), which was fitted with
            # κ = 0.4: what the row for Breeze in the model table of the manuscript says (see
            # CLAUDE.md). A change here changes that row.
            model, case = small_model(name)
            coefficient = wall_drag_coefficient(model)

            @test coefficient isa SimilarityDragCoefficient{Float64, StabilityFunction{Float64}}
            @test coefficient.roughness_length == z₀
            @test coefficient.buoyancy_flux ≈ buoyancy_flux
            @test coefficient.von_karman_constant == κ
            @test coefficient.stability_function.γᴰ == 19.3
            @test model.momentum.ρv.boundary_conditions.bottom.condition.parameters === coefficient

            # The numbers that the reference solution of the tests uses
            @test model.thermodynamic_constants.gravitational_acceleration == gravitational_acceleration
            @test case.sounding(0) == surface_potential_temperature

            # What the output files say about the wall model, and about the logarithmic law
            # when the model is asked for it
            @test wall_model_description(coefficient) ==
                  "Monin-Obukhov similarity with a roughness length of 0.1 m, a surface buoyancy flux of 0.003924 m2 s-3 " *
                  "and the dimensionless shear (1 - 19.3 z/L)^(-1/4)"

            unstratified, _ = small_model(name; wall_stability_function = nothing)
            @test wall_drag_coefficient(unstratified).stability_function === nothing
            @test wall_model_description(wall_drag_coefficient(unstratified)) == "logarithmic law with a roughness length of 0.1 m"
        end

        @testset "stress over a ridge" begin
            model, case = small_model(:ridge1000_u00; noise_amplitude = 0)
            grid = model.grid
            Nx, Ny, Nz = size(grid)
            set!(model; u = (x, y, z) -> 5 + sin(2π * x / grid.Lx), v = (x, y, z) -> 3 + cos(2π * x / grid.Lx))

            fields = Oceananigans.fields(model)
            coefficient = wall_drag_coefficient(model)
            ρ = values_of(model.dynamics.dry_density)[:, :, 1]
            u = values_of(model.velocities.u)[:, :, 1]
            v = values_of(model.velocities.v)[:, :, 1]
            zᵘ = node_heights(grid, Face(), Center(), Face())
            zᵛ = node_heights(grid, Center(), Face(), Face())

            west(i) = mod1(i - 1, Nx)
            east(i) = mod1(i + 1, Nx)
            south(j) = mod1(j - 1, Ny)
            north(j) = mod1(j + 1, Ny)

            # τ = -ρ u★² U / |U| at the points of u and of v, with the u★ of similarity theory for
            # the wind speed |U| at the height z₁ of the lowest level above the terrain, which
            # is lower over the crest
            for i in (1, Nx ÷ 4, Nx ÷ 2 + 1, Nx), j in (1, Ny)
                ρᵘ = (ρ[west(i), j] + ρ[i, j]) / 2
                vᵘ = (v[west(i), j] + v[i, j] + v[west(i), north(j)] + v[i, north(j)]) / 4
                z₁ = (zᵘ[i, j, 2] - zᵘ[i, j, 1]) / 2
                speed = sqrt(u[i, j]^2 + vᵘ^2)
                @test x_momentum_flux(i, j, grid, model.clock, fields, coefficient) ≈ -ρᵘ * reference_friction_velocity(speed, z₁)^2 * u[i, j] / speed

                ρᵛ = (ρ[i, south(j)] + ρ[i, j]) / 2
                uᵛ = (u[i, south(j)] + u[east(i), south(j)] + u[i, j] + u[east(i), j]) / 4
                z₁ = (zᵛ[i, j, 2] - zᵛ[i, j, 1]) / 2
                speed = sqrt(uᵛ^2 + v[i, j]^2)
                @test y_momentum_flux(i, j, grid, model.clock, fields, coefficient) ≈ -ρᵛ * reference_friction_velocity(speed, z₁)^2 * v[i, j] / speed
            end

            z₁ = (zᵘ[:, 1, 2] .- zᵘ[:, 1, 1]) ./ 2
            @test z₁[Nx÷2+1] < z₁[1]
        end

        @testset "momentum budget of a flat case with wind" begin
            # Over one step, the drag is all that changes the total momentum along x: the wind
            # is geostrophic and nothing varies along x and y. With the heat flux of the
            # protocol the stress is that of similarity theory, without it that of the
            # logarithmic law, and so it is with heating when the model is asked for that law.
            z₁ = 50   # half of the lowest layer of the coarse grid
            logarithmic_law = (κ / log(z₁ / z₀))^2 * 10^2

            @test reference_friction_velocity(10, z₁; heat_flux = 0)^2 ≈ logarithmic_law
            @test 1.19 < reference_friction_velocity(10, z₁)^2 / logarithmic_law < 1.22

            settings = ((; kinematic_heat_flux = protocol_heat_flux) => reference_friction_velocity(10, z₁)^2,
                        (; kinematic_heat_flux = 0) => logarithmic_law,
                        (; wall_stability_function = nothing) => logarithmic_law)

            for (setting, stress) in settings
                model, case = small_model(:flat_u10; noise_amplitude = 0, setting...)
                grid = model.grid
                Nx, Ny, Nz = size(grid)
                ρ = model.dynamics.dry_density

                expected = -Δt * stress * sum(ρ[i, j, 1] * Azᶠᶜᶜ(i, j, 1, grid) for i in 1:Nx, j in 1:Ny)

                before = x_momentum(model)
                time_step!(model, Δt)

                # The wind of the lowest level drops by 1e-4 of itself during the step, and the stress with it
                @test isapprox(x_momentum(model) - before, expected; rtol = 5e-4)
            end
        end
    end

    #####
    ##### Initial condition (Sections 1.5 and 2)
    #####

    @testset "initial condition (Sections 1.5 and 2)" begin
        @testset "$name" for name in tables_case_names
            model, case = small_model(name)
            grid = model.grid
            u, v, w = model.velocities

            # Eq. (2): every cell has its own perturbation, drawn uniformly from ±0.25 K
            θ = values_of(model.formulation.potential_temperature)
            noise = θ .- initial_potential_temperature.(name, node_heights(grid, Center(), Center(), Center()))
            @test -protocol_noise_amplitude - 1e-9 <= minimum(noise) < -0.24
            @test 0.24 < maximum(noise) <= protocol_noise_amplitude + 1e-9
            @test abs(sum(noise) / length(noise)) < 0.01
            @test allunique(noise)

            # The wind profile at the true height of every point of u, and no other wind
            @test largest(values_of(u) .- initial_wind.(name, node_heights(grid, Face(), Center(), Center()))) < 1e-12
            @test all(iszero, values_of(v))
            @test all(iszero, values_of(w)[:, :, 2:end])

            # The noise leaves the pressure in hydrostatic balance
            @test maximum_pressure_imbalance(model) < 1e-8
        end

        θ(model) = values_of(model.formulation.potential_temperature)
        @test θ(first(small_model(:ridge100_u00))) == θ(first(small_model(:ridge100_u00)))
        @test θ(first(small_model(:ridge100_u00; seed = 1))) != θ(first(small_model(:ridge100_u00)))

        # Without noise, the potential temperature is the profile itself
        quiet = first(small_model(:ridge1000_u00; noise_amplitude = 0))
        @test largest(θ(quiet) .- initial_potential_temperature.(:ridge1000_u00, node_heights(quiet.grid, Center(), Center(), Center()))) < 1e-10
    end

    #####
    ##### Terrain-following dynamics
    #####

    @testset "vertical wind at the surface of a ridge" begin
        # The wind follows the terrain: at the surface w = u ∂h/∂x. This holds for the Cartesian
        # vertical wind, which is what the output has to contain. The component across the
        # levels is zero there.
        model, case = small_model(:ridge100_u10; noise_amplitude = 0)
        grid = model.grid
        Nx, Ny, Nz = size(grid)
        Δx = grid.Lx / Nx

        terrain = [znode(i, 1, 1, grid, Center(), Center(), Face()) for i in 1:Nx]
        slope_at_faces = [(terrain[i] - terrain[mod1(i - 1, Nx)]) / Δx for i in 1:Nx]
        slope = [(slope_at_faces[i] + slope_at_faces[mod1(i + 1, Nx)]) / 2 for i in 1:Nx]

        w = values_of(model.velocities.w)[:, :, 1]
        @test largest(w) > 0.3   # 10 m/s over a slope of up to 0.03
        @test largest(w .- 10 .* slope) < 1e-3 * largest(w)
        @test all(iszero, values_of(model.dynamics.contravariant_vertical_velocity)[:, :, 1])
    end

    @testset "a resting atmosphere stays at rest" begin
        # The initial profiles are in balance on the sloping levels: without heating and without
        # noise nothing moves. A pressure gradient that is not balanced along the levels would
        # show up here as a wind.
        @testset "$name" for name in (:ridge100_u00, :ridge1000_u00)
            model, case = small_model(name; noise_amplitude = 0, kinematic_heat_flux = 0)

            for n in 1:20
                time_step!(model, Δt)
            end

            u, v, w = model.velocities
            @test largest(values_of(u)) < 1e-10
            @test largest(values_of(v)) < 1e-10
            @test largest(values_of(w)) < 1e-10
            @test maximum_pressure_imbalance(model) < 1e-6
        end
    end

    #####
    ##### The model as a whole
    #####

    @testset "numerics" begin
        # What the row for Breeze in the model table of the manuscript says (see CLAUDE.md):
        # compressible, terrain-following, fifth-order WENO and no explicit closure. A change
        # here changes that row. Its wall model is tested with the surface fluxes above.
        model, case = small_model(:ridge100_u00)
        @test model.dynamics isa CompressibleDynamics
        @test model.grid.z isa TerrainFollowingVerticalDiscretization
        @test model.advection.momentum isa WENO{3}
        @test model.closure === nothing

        # Section 1.6 and Section 2: a step of 0.2 s for 3 h
        simulation = tables_simulation(model)
        @test simulation.Δt == 0.2
        @test simulation.stop_time == 3 * 3600
    end

    @testset "$name takes time steps" for name in tables_case_names
        model, case = small_model(name)
        initial = values_of(model.formulation.potential_temperature)

        for n in 1:3
            time_step!(model, Δt)
        end

        @test model.clock.iteration == 3 && model.clock.time ≈ 3Δt
        @test all(isfinite, values_of(model.formulation.potential_temperature))
        @test all(all(isfinite, values_of(velocity)) for velocity in model.velocities)

        # The heating has warmed the lowest level: 0.12 K m/s into layers of 80 to 100 m for 0.6 s
        warming = values_of(model.formulation.potential_temperature)[:, :, 1] .- initial[:, :, 1]
        @test 5e-4 < sum(warming) / length(warming) < 1.2e-3
    end
end

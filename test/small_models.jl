# Small models of the TABLES cases for the tests, built with the code of the repository.

include(joinpath(repository, "tables.jl"))
include(joinpath(repository, "protocol_output.jl"))

using Logging
using Oceananigans.Operators: Vᶜᶜᶜ, Vᶠᶜᶜ, Azᶜᶜᶜ, Azᶠᶜᶜ
using Oceananigans.TimeSteppers: time_step!

"Call `action` with only its warnings and its errors shown: a simulation reports every step of its start."
quietly(action) = with_logger(action, ConsoleLogger(stderr, Logging.Warn))

"Heights of the cell faces of a coarse vertical grid: 100 m up to 3 km and 44 levels in all."
coarse_faces() = vertical_faces(spacing = 100, maximum_spacing = 400)

"""
    small_grid(case; Nx = 64, Ny = 4, Δx = 160, z_faces = coarse_faces())

Return a small grid of `case` on a CPU. With the default 64 columns of 160 m along x the ridge
keeps the 10240 m of the protocol, and with the layers of 100 m of `coarse_faces` a level rises
by at most half a layer from one column to the next over the 1000 m ridge. In the production
runs, with 20 m and 10 m, that is 0.6 to 0.8 of a layer.
"""
small_grid(case; Nx = 64, Ny = 4, Δx = 160, z_faces = coarse_faces()) =
    tables_grid(CPU(), Float64, case; Nx, Ny, Δx, z_faces)

"""
    small_model(name; noise_amplitude, seed, Nx, Ny, Δx, z_faces, kwargs...)

Return a model of the TABLES case `name` on a `small_grid`, with its initial condition, and the
case. `noise_amplitude` and `seed` are passed to `set_tables_initial_condition!` when they are
given, and `kwargs` to `tables_model`. Everything else is as the code of the repository sets it,
so that the tests see its defaults.
"""
function small_model(name; noise_amplitude = nothing, seed = nothing,
                     Nx = 64, Ny = 4, Δx = 160, z_faces = coarse_faces(), kwargs...)
    case = tables_case(name)
    grid = small_grid(case; Nx, Ny, Δx, z_faces)
    model = tables_model(grid, case; kwargs...)

    given = (; noise_amplitude, seed)
    set_tables_initial_condition!(model, case; (name => value for (name, value) in pairs(given) if !isnothing(value))...)

    return model, case
end

"Heights of the nodes of `grid` at the location `(ℓx, ℓy, ℓz)`, as an array `(x, y, z)`."
function node_heights(grid, ℓx, ℓy, ℓz)
    Nx, Ny, Nz = size(grid)
    levels = ℓz isa Face ? Nz + 1 : Nz
    return [znode(i, j, k, grid, ℓx, ℓy, ℓz) for i in 1:Nx, j in 1:Ny, k in 1:levels]
end

"The values of `field` without halos, as an array."
values_of(field) = Array(interior(field))

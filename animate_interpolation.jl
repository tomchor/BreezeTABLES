# Animate the x-z slices of a TABLES case on model levels next to the same slices on the common grid.
#
#     julia --project animate_interpolation.jl output_directory case_name
#
# Reads `case_name_slices.jld2`, the instantaneous x-z slices that run_case.jl writes on model levels,
# and `case_name_slices_interpolated.nc`, the same slices after interpolate_output.py has brought them
# to the common grid with the organizers' routine. Writes `case_name_interpolation.mp4` and
# `case_name_interpolation_final.png` to `output_directory`.
#
# The rows show two fields in which an error of the interpolation is easy to see. Potential
# temperature increases with height, so a wrong height displaces the isentropes. The vertical velocity
# is on cell faces in the model and changes sign over a few cells, so it shows an error in the move to
# cell centers and in the position along x. Solid lines are isentropes.
#
# Left column: the output on model levels, with nothing interpolated. Every point of the panel has
# the value of the nearest node of its column, and the isentropes are contoured on the
# terrain-following grid itself.
#
# Middle column: the output on the common grid, which ends at 3 km. It has no values (white) between
# the surface and the lowest cell center of each column.
#
# Right column: the middle column minus a reference, which is an interpolation of the model levels
# that is computed here and does not use the organizers' routine (`at_levels`). The two follow the
# same conventions, so they should differ by round-off. The colours saturate at one thousandth of
# the range of the field, and so does a point where only one of the two has a value.

using Breeze # defines the terrain-following grid stored in the output files
using Oceananigans
using NCDatasets
using CairoMakie
using Printf
using Statistics

include(joinpath(@__DIR__, "protocol_output.jl")) # for `level_heights`

output_directory = ARGS[1]
case_name = ARGS[2]

# The production runs name their files `tables-<case>_...`, and run_case.jl names them `<case>_...`
prefixed = any(startswith("tables-$(case_name)_"), readdir(output_directory))
file_prefix = joinpath(output_directory, prefixed ? "tables-" * case_name : case_name)

#####
##### Output on model levels
#####

θ = FieldTimeSeries(file_prefix * "_slices.jld2", "θ")
w = FieldTimeSeries(file_prefix * "_slices.jld2", "w")

grid = θ.grid
times = θ.times
Nz = size(grid, 3)

x = xnodes(grid, Center())
center_heights = level_heights(grid, Center(), Center())
face_heights = level_heights(grid, Center(), Face())
surface = face_heights[:, 1]

model_levels(series, n) = Array(interior(series[n], :, 1, :))

#####
##### Output on the common grid
#####

# `.var` reads the values as they are in the file, with NaN where the common grid has no value
levels, θ_common, w_common = NCDataset(file_prefix * "_slices_interpolated.nc") do dataset
    dataset["time"].var[:] == times || error("The slices on the common grid are not at the times of the model levels.")
    dataset["x"].var[:] == x .- x[1] || error("The slices on the common grid are not at the x of the model levels.")
    dataset["z"].var[:], dataset["t"].var[:, :, :], dataset["w"].var[:, :, :]
end

#####
##### The two ways from model levels to heights
#####

"""
    nearest_nodes(data, heights, levels)

Return the value of `data` at the node of each column that is nearest to each of `levels`, where
`data[i, k]` is at `heights[i, k]`. Nothing is interpolated. This includes the levels below the
surface, which the terrain hides when it is drawn on top.
"""
function nearest_nodes(data, heights, levels)
    Nx, Nz = size(data)
    nearest = zeros(Float32, Nx, length(levels))

    for i in 1:Nx, (n, z) in enumerate(levels)
        k = clamp(searchsortedlast(view(heights, i, :), z), 1, Nz - 1)
        nearest[i, n] = z - heights[i, k] ≤ heights[i, k+1] - z ? data[i, k] : data[i, k+1]
    end

    return nearest
end

"""
    at_levels(data, heights, levels)

Interpolate each column of `data`, given at `heights[i, k]`, linearly to `levels`. Levels below
the lowest node of a column or above the highest one are `NaN`, as in the organizers' routine.
"""
function at_levels(data, heights, levels)
    Nx, Nz = size(data)
    interpolated = fill(NaN, Nx, length(levels))

    for i in 1:Nx, (n, z) in enumerate(levels)
        k = searchsortedlast(view(heights, i, :), z)
        (k == 0 || k == Nz) && continue

        weight = (z - heights[i, k]) / (heights[i, k+1] - heights[i, k])
        interpolated[i, n] = (1 - weight) * data[i, k] + weight * data[i, k+1]
    end

    return interpolated
end

# The vertical velocity at cell centers, which is where interpolate_output.py interpolates it from
at_cell_centers(w) = (w[:, 1:end-1] .+ w[:, 2:end]) ./ 2

"Return `common - reference`, with `Inf` where only one of the two has a value."
function difference(common, reference)
    Δ = common .- reference
    Δ[isnan.(common) .!= isnan.(reference)] .= Inf
    return Δ
end

largest(Δ) = maximum(abs, filter(!isnan, Δ))

#####
##### Figure
#####

km = 1e-3

n = Observable(1)

# The left column is drawn every 5 m, which is finer than the model levels
top = levels[end] + (levels[2] - levels[1]) / 2
drawn_heights = range(2.5, top, step = 5)

θ_model = @lift model_levels(θ, $n)
θ_drawn = @lift nearest_nodes(model_levels(θ, $n), center_heights, drawn_heights)
w_drawn = @lift nearest_nodes(model_levels(w, $n), face_heights, drawn_heights)

θ_interpolated = @lift θ_common[:, :, $n]
w_interpolated = @lift w_common[:, :, $n]

θ_reference(n) = at_levels(model_levels(θ, n), center_heights, levels)
w_reference(n) = at_levels(at_cell_centers(model_levels(w, n)), center_heights, levels)

θ_difference = @lift difference(θ_common[:, :, $n], θ_reference($n))
w_difference = @lift difference(w_common[:, :, $n], w_reference($n))

# The colour limits are those of the common grid at all times
θ_limits = (floor(minimum(filter(isfinite, θ_common))), ceil(maximum(filter(isfinite, θ_common))))
w_limit = max(0.1, round(quantile(abs.(filter(isfinite, w_common)), 0.999), sigdigits = 1))
isentropes = 280:0.5:330

# The nodes of the terrain-following grid, for the isentropes of the left column
x_nodes = repeat(x, 1, Nz)

title = @lift @sprintf("TABLES %s, t = %s: x-z slice on model levels and on the common grid",
                       case_name, prettytime(times[$n]))

rows = ((1, "Potential temperature", "θ", "K", θ_drawn, θ_interpolated, θ_difference, :thermal, θ_limits),
        (2, "Vertical velocity", "w", "m s⁻¹", w_drawn, w_interpolated, w_difference, :balance, (-w_limit, w_limit)))

fig = Figure(fontsize = 15)
Label(fig[0, 1:5], title, fontsize = 17, tellwidth = false)

for (row, name, symbol, units, drawn, interpolated, Δ, colormap, colorrange) in rows
    Δ_limit = (colorrange[2] - colorrange[1]) / 1000

    titles = ("$name on model levels",
              "$name on the common grid",
              @lift(@sprintf("Common grid minus reference: at most %.1e %s", largest($Δ), units)))

    panels = map((1, 2, 4), titles) do column, panel_title
        ax = Axis(fig[row, column]; title = panel_title, xlabel = "x (km)", ylabel = "z (km)",
                  width = 400, height = 220, limits = ((0, grid.Lx * km), (0, top * km)))
        row == 1 && hidexdecorations!(ax, grid = false)
        column == 1 || hideydecorations!(ax, grid = false)
        ax
    end

    hm = heatmap!(panels[1], x .* km, drawn_heights .* km, drawn; colormap, colorrange)
    heatmap!(panels[2], x .* km, levels .* km, interpolated; colormap, colorrange, nan_color = :transparent)
    Δ_hm = heatmap!(panels[3], x .* km, levels .* km, Δ; colormap = :balance, colorrange = (-Δ_limit, Δ_limit),
                    nan_color = :transparent)

    contour!(panels[1], x_nodes .* km, center_heights .* km, θ_model;
             levels = isentropes, color = (:black, 0.55), linewidth = 0.6)
    contour!(panels[2], x .* km, levels .* km, θ_interpolated;
             levels = isentropes, color = (:black, 0.55), linewidth = 0.6)

    for ax in panels
        band!(ax, x .* km, zero(surface), surface .* km; color = :gray35)
    end

    Colorbar(fig[row, 3], hm; label = "$symbol ($units)")
    Colorbar(fig[row, 5], Δ_hm; label = "difference ($units)")
end

resize_to_layout!(fig)

#####
##### Animation
#####

# The largest difference at any time, for the log
largest_θ_difference = Ref(0.0)
largest_w_difference = Ref(0.0)

movie_file = file_prefix * "_interpolation.mp4"
record(fig, movie_file, eachindex(times); framerate = 15) do frame
    n[] = frame
    largest_θ_difference[] = max(largest_θ_difference[], largest(θ_difference[]))
    largest_w_difference[] = max(largest_w_difference[], largest(w_difference[]))
end

n[] = length(times)
image_file = file_prefix * "_interpolation_final.png"
save(image_file, fig)

@info @sprintf("Largest difference between the common grid and the reference at any time: %.1e K in potential temperature, %.1e m/s in vertical velocity",
               largest_θ_difference[], largest_w_difference[])
@info "Wrote $movie_file and $image_file"

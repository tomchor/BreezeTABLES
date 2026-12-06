# Write the time series of a TABLES case as NetCDF files, for the interpolation to the common grid.
#
#     julia --project time_series_to_netcdf.jl output_directory case_name
#
# run_case.jl saves the instantaneous x-z slices and the averages along y with JLD2, which the
# organizers' interpolation routine cannot read. This script reads `case_name_slices.jld2` and
# `case_name_sections.jld2` from `output_directory` and writes `case_name_slices.nc` and
# `case_name_sections.nc` there, with every field of each file at all its times.
# interpolate_output.py then brings these files to the common grid.
#
# The files have the layout of the snapshot that `write_snapshot` writes (protocol_output.jl). The
# fields are on model levels and at their own locations on the staggered grid, with the dimensions
# `xf` and `zf` for the cell faces. `height`, `height_u` and `height_w` give the heights of their
# points above z = 0. Potential temperature is `t`, as in the protocol.
#
# The x-y slices are left out: a slice on one model level cannot be interpolated in the vertical.

using Breeze # defines the terrain-following grid stored in the output files
using Oceananigans
using Oceananigans: instantiated_location
using NCDatasets

include(joinpath(@__DIR__, "protocol_output.jl")) # for `level_heights` and `surface_heights`

output_directory = ARGS[1]
case_name = ARGS[2]

# The production runs name their files `tables-<case>_...`, and run_case.jl names them `<case>_...`
prefixed = any(startswith("tables-$(case_name)_"), readdir(output_directory))
file_prefix = joinpath(output_directory, prefixed ? "tables-" * case_name : case_name)

contents = (slices = "instantaneous slices in the x-z plane",
            sections = "averages along y")

const field_attributes = Dict(
    "u" => ("wind component along x", "m s-1"),
    "v" => ("wind component along y", "m s-1"),
    "w" => ("vertical wind component", "m s-1"),
    "t" => ("potential temperature", "K"),
    "ww" => ("square of the vertical wind component", "m2 s-2"),
    "wt" => ("product of the vertical wind component and the potential temperature", "K m s-1"))

# Names of the heights at each location in x and z, which are those of the snapshot
const heights = Dict((Center(), Center()) => ("height", "height of the cell centers"),
                     (Face(), Center()) => ("height_u", "height of the cell faces in x"),
                     (Center(), Face()) => ("height_w", "height of the cell faces in z"))

dimension_name(center, ::Center) = center
dimension_name(center, ::Face) = center * "f"

"""
    write_time_series(path, series; title)

Write the fields of `series`, a `FieldDataset` of fields in the x-z plane, to the NetCDF file `path`
with the dimensions `(x, z, time)`, or `xf` and `zf` for the fields on cell faces.
"""
function write_time_series(path, series; title)
    all_series = collect(values(series.fields))
    grid = first(all_series).grid
    times = first(all_series).times
    Nx, Ny, Nz = size(grid)

    isfile(path) && rm(path)

    NCDataset(path, "c") do dataset
        dataset.attrib["title"] = title
        dataset.attrib["model"] = "Breeze.jl $(pkgversion(Breeze)) with Oceananigans.jl $(pkgversion(Oceananigans))"
        dataset.attrib["vertical_grid"] = "model levels; `height` gives the height of every level above z = 0"

        defDim(dataset, "x", Nx);  defDim(dataset, "xf", Nx)
        defDim(dataset, "z", Nz);  defDim(dataset, "zf", Nz + 1)
        defDim(dataset, "time", length(times))

        meters = Dict("units" => "m")
        defVar(dataset, "x",  Array(xnodes(grid, Center())), ("x",);  attrib = meters)
        defVar(dataset, "xf", Array(xnodes(grid, Face())),   ("xf",); attrib = meters)
        defVar(dataset, "z",  collect(1:Nz),     ("z",);  attrib = Dict("long_name" => "model level"))
        defVar(dataset, "zf", collect(1:Nz + 1), ("zf",); attrib = Dict("long_name" => "model level interface"))
        defVar(dataset, "time", collect(times), ("time",); attrib = Dict("long_name" => "time since the start of the simulation", "units" => "s"))
        defVar(dataset, "surface_height", surface_heights(grid, Center()), ("x",); attrib = Dict("long_name" => "terrain height", "units" => "m"))

        for (name, field_series) in series.fields
            field_series.times == times || error("The fields of $(series.filepath) were not saved at the same times.")

            ℓx, ℓy, ℓz = instantiated_location(field_series[1])
            dimensions = (dimension_name("x", ℓx), dimension_name("z", ℓz))

            height_name, height_long_name = heights[(ℓx, ℓz)]
            if !haskey(dataset, height_name)
                defVar(dataset, height_name, level_heights(grid, ℓx, ℓz), dimensions;
                       attrib = Dict("long_name" => height_long_name, "units" => "m"))
            end

            netcdf_name = replace(name, "θ" => "t")
            long_name, units = field_attributes[netcdf_name]
            attributes = Dict{String, Any}("long_name" => long_name, "units" => units)

            # A slice is at one index along y, where the cell centers and the cell faces are half a cell apart
            if !isnothing(ℓy)
                attributes["y"] = ynodes(grid, ℓy)[only(field_series.indices[2])]
            end

            variable = defVar(dataset, netcdf_name, eltype(grid), (dimensions..., "time"); attrib = attributes)

            for n in eachindex(times)
                variable[:, :, n] = interior(field_series[n], :, 1, :)
            end
        end
    end

    return path
end

for (kind, content) in pairs(contents)
    series = FieldDataset(file_prefix * "_$kind.jld2")
    path = write_time_series(file_prefix * "_$kind.nc", series; title = "TABLES case $case_name: $content")
    @info "Wrote $path with $(join(keys(series.fields), ", ")) at $(length(first(values(series.fields)).times)) times"
end

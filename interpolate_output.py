"""
Interpolate the output of a TABLES case from model levels to the common grid of the protocol.

    python interpolate_output.py output_directory case_name [file ...]

Section 5 of the protocol asks for the output on a common Cartesian grid: heights every 10 m from 5 m
to 3000 m, and horizontal coordinates that start at zero. This script brings the files of a case there:

    statistics   averages over y and over the last 30 minutes, written by run_case.jl
    snapshot     u, v, w, t and p at the final time, written by run_case.jl
    slices       instantaneous x-z slices at every output time, written by time_series_to_netcdf.jl
    sections     averages along y at every output time, written by time_series_to_netcdf.jl

For each of them it reads `case_name_<file>.nc` from `output_directory` and writes
`case_name_<file>_interpolated.nc` there. File names after the case select which ones. The x-y slices
are not interpolated, because they hold a single model level.

The interpolation is done by `intdata` of the organizers' routine, which is in
Rauchoecker_QJRMS_TABLES/interpolation_routine/interpolation_tables.py. It sets the conventions:

  - The interpolation is linear in the vertical and is done column by column, from the heights of
    the cell centers above z = 0, which is the foot of the ridge. Nothing is interpolated in the
    horizontal.
  - Levels outside the cell centers of a column are NaN. These are the levels below the terrain
    and those between the surface and the lowest cell center.
  - The dimensions are (z, x), and (y, z, x) for the snapshot.

The heights of the common grid and the horizontal coordinates are set here, as the main part of
interpolation_tables.py sets them. What this script adds around the routine:

  - It moves u, v and w from the cell faces to the cell centers first, which the comments of the
    routine recommend, so that all fields are interpolated from the same heights.
  - It gives the routine the slices and the sections one time at a time, with the dimensions
    (time, z, x) in the files.
  - It checks every result (see `check`) and copies the attributes of the fields.

Needs numpy, scipy, xarray and netCDF4, which `module load conda; conda activate npl` provides on
Casper and Derecho.
"""

import contextlib
import io
import os
import sys

import numpy as np
import xarray as xr

repository = os.path.dirname(os.path.abspath(__file__))

# Keeps Python from leaving compiled copies of the organizers' files in their folder
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repository, "Rauchoecker_QJRMS_TABLES", "interpolation_routine"))

# The organizers' file is a script. Importing it only sets the names of their own files, which it prints.
with contextlib.redirect_stdout(io.StringIO()):
    from interpolation_tables import intdata

files = ("statistics", "snapshot", "slices", "sections")

# Heights of the common grid: `znew` of interpolation_tables.py. The small offset keeps the lowest
# level, which is nominally at the lowest cell center, inside the range of the cell centers.
levels = np.arange(5. + 1e-6, 3000., 10.)

# Staggered dimensions, with the dimension of the cell centers and whether the domain is periodic there
staggered = (("xf", "x", True), ("yf", "y", True), ("zf", "z", False))

vertical_grid = ("common grid of the protocol: heights above z = 0, from a linear interpolation along each "
                 "column with the organizers' routine (interpolation_tables.py); NaN below the lowest cell "
                 "center of a column")


def mean_of_neighbors(values, axis, periodic):
    """
    Return the mean of each element of `values` and the next one along `axis`.

    For a field on cell faces this is its value at cell centers: faces `i` and `i + 1` bound cell
    `i`. In a periodic direction the face after the last one is the first one. Otherwise there is
    one face more than cells.
    """
    means = 0.5 * (values + np.roll(values, -1, axis=axis))
    return means if periodic else np.delete(means, -1, axis=axis)


def at_cell_centers(source):
    """
    Return the fields of `source`, a file on model levels, in the form that the routine reads.

    All fields are at cell centers, with the vertical dimension `level`. `height` is the height of
    the cell centers, which the routine interpolates from. In a snapshot it gets the dimension y,
    where the routine looks it up. The horizontal coordinates are distances from the first cell
    center (Section 5 of the protocol).
    """
    centered = xr.Dataset(attrs=source.attrs)

    for name, field in source.data_vars.items():
        if name in ("height_u", "height_w"):
            continue  # the heights of the cell faces, where no field is left

        values = field.values
        dimensions = list(field.dims)

        for faces, centers, periodic in staggered:
            if faces in dimensions:
                axis = dimensions.index(faces)
                values = mean_of_neighbors(values, axis, periodic)
                dimensions[axis] = centers

        dimensions = ["level" if dimension == "z" else dimension for dimension in dimensions]
        centered[name] = (dimensions, values, field.attrs)

    # The snapshot does not have the terrain height, which is the height of the lowest cell faces
    if "surface_height" not in source and "height_w" in source:
        attributes = {"long_name": "terrain height", "units": "m"}
        centered["surface_height"] = ("x", source["height_w"].isel(zf=0).values, attributes)

    # The routine finds the fields to interpolate by the coordinate of their vertical dimension
    centered["level"] = ("level", source["z"].values, source["z"].attrs)

    for name in ("x", "y"):
        if name in source.coords:
            centered[name] = source[name] - source[name].min()
            centered[name].attrs = {"long_name": "distance from the first cell center", "units": "m"}

    if "time" in source.coords:
        centered["time"] = source["time"]

    if "y" in centered.dims:
        centered["height"] = centered["height"].expand_dims(y=centered.sizes["y"]).transpose("level", "y", "x")

    return centered


def check(target, centered):
    """
    Check two properties of `target`, which is `centered` on the common grid.

    The interpolated height is the height of each level. This is the test that a field that is
    linear in height is reproduced. And every field is defined at the levels that lie between the
    lowest and the highest cell center of its column, and nowhere else, so that the points below
    the terrain are masked and no other point is.
    """
    error = float(np.abs(target["height"] - target["z"]).max())
    if not error < 1e-6:
        raise ValueError(f"the interpolated height differs from the height of the levels by up to {error} m")

    lowest = centered["height"].isel(level=0, drop=True)
    highest = centered["height"].isel(level=-1, drop=True)
    inside = (target["z"] >= lowest) & (target["z"] <= highest)

    for name, field in target.data_vars.items():
        if "z" in field.dims and not (np.isfinite(field) == inside).all():
            raise ValueError(f"{name} is not defined exactly at the levels between the cell centers of each column")


def to_common_grid(centered):
    """Interpolate the fields of `centered`, which are at one time, to the common grid."""
    # The routine takes the order of the dimensions of its result from the order of these coordinates
    coordinates = {"z": (["z"], levels), "x": (["x"], centered["x"].data)}
    if "y" in centered.dims:
        coordinates = {"y": (["y"], centered["y"].data), **coordinates}

    target = xr.Dataset(coords=coordinates)

    # The routine prints the coordinates of every field
    with contextlib.redirect_stdout(io.StringIO()):
        target = intdata(centered, target, zcoord="level", zinterp="height")

    check(target, centered)

    # The interpolated height is the height of the levels and has no use other than the check
    return target.drop_vars("height")


def interpolate(centered):
    """Interpolate the fields of `centered` to the common grid, one time after the other if they have several."""
    if "time" not in centered.dims:
        return to_common_grid(centered)

    times = centered["time"]
    fields = [name for name, field in centered.data_vars.items() if "time" in field.dims]
    shape = (len(times), len(levels), centered.sizes["x"])
    values = {name: np.empty(shape) for name in fields}

    for n in range(len(times)):
        # Without `drop`, the time stays as a coordinate without dimension, which the routine does not expect
        target = to_common_grid(centered.isel(time=n, drop=True))
        for name in fields:
            values[name][n] = target[name].values

    target = target.drop_vars(fields).assign_coords(time=times)
    for name in fields:
        target[name] = (("time", "z", "x"), values[name])

    return target


def interpolate_file(source_path, target_path):
    """Interpolate the fields of the file `source_path`, which are on model levels, and write them to `target_path`."""
    # `decode_times` would only matter for the time, which stays a number of seconds
    with xr.open_dataset(source_path, decode_times=False) as source:
        centered = at_cell_centers(source)

    # Frees the fields on cell faces, which take gigabytes in a snapshot
    del source

    target = interpolate(centered)

    target.attrs = {**centered.attrs, "vertical_grid": vertical_grid}
    target["z"].attrs = {"long_name": "height above z = 0", "units": "m"}

    for name in target.variables:
        if name in centered.variables:
            target[name].attrs = centered[name].attrs

    # The routine computes in double precision. A field is written in the precision that it has on model
    # levels. Only the interpolated fields have missing values, so the rest gets no fill value.
    encoding = {name: {} for name in target.variables}

    for name, variable in target.variables.items():
        if name in target.data_vars:
            encoding[name]["dtype"] = centered[name].dtype
        if name == "z" or "z" not in variable.dims:
            encoding[name]["_FillValue"] = None

    target.to_netcdf(target_path, encoding=encoding)

    return target


def main(directory, case, selected):
    unknown = [file for file in selected if file not in files]
    if unknown:
        raise SystemExit(f"Unknown files: {', '.join(unknown)}. The files are {', '.join(files)}.")

    # The production runs name their files `tables-<case>_...`, and run_case.jl names them `<case>_...`
    prefixed = any(name.startswith(f"tables-{case}_") for name in os.listdir(directory))
    prefix = os.path.join(directory, f"tables-{case}" if prefixed else case)

    for file in selected:
        source_path = f"{prefix}_{file}.nc"
        target_path = f"{prefix}_{file}_interpolated.nc"

        if not os.path.exists(source_path):
            print(f"No {source_path}: skipped", flush=True)
            continue

        target = interpolate_file(source_path, target_path)

        fields = [name for name, field in target.data_vars.items() if "z" in field.dims]
        below = float(np.isnan(target[fields[0]]).mean())
        print(f"Wrote {target_path} with {len(fields)} fields on {dict(target.sizes)}, "
              f"{100 * below:.1f} % of the points below the lowest cell center", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)

    main(sys.argv[1], sys.argv[2], sys.argv[3:] or files)

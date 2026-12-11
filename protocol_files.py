"""
Write the files of a TABLES case that Section 5 of the protocol asks for.

    python protocol_files.py output_directory case_name surname [destination]

Section 5 asks for three NetCDF files per case on the common grid, with heights every 10 m from
5 m to 3000 m, named `tables_<case>_<content>_<model>_<surname>.nc`:

    statistics   averages over y and over the last 30 minutes, with the dimensions (z, x)
    snapshots    u, v, w, t and p at the final time, (y, z, x)
    spectra      spectra along y of the snapshots, (kappa, z, x)

The model is `breeze`, and `surname` is the surname of the person who sends the files. The script
reads `tables-case_name_statistics_interpolated.nc` and `tables-case_name_snapshot_interpolated.nc`,
which interpolate_output.py writes in `output_directory`, and writes the three files to
`destination`, which is `output_directory` unless given. A file that is not there is skipped,
together with the files made from it.

  - The statistics and the snapshots are those of the interpolated files at the 300 levels of the
    protocol, from 5 m to 2995 m. interpolate_output.py continues the common grid to the top of
    the domain, and that part is left out. The names, the units, the precision and the order of
    the dimensions, which is that of the organizers' routine, stay as they are.
  - The spectra are computed here from the snapshots, at the heights of the common grid. Over a
    ridge, a model level is not at one height, and interpolating the spectra of model levels
    would not give the spectra at the heights of the common grid. They follow the convention of
    spectra.jl: the one-sided spectral density E(κ) at the angular wavenumbers κ = 2π n / Ly,
    with n = 1, …, Ny / 2, whose sum times Δκ = 2π / Ly is the variance along y. A line along y
    that is missing in the snapshots has a missing spectrum: below the terrain, and between the
    surface and the lowest cell center.
  - What a model without an explicit closure cannot give is not in the files: the subfilter-scale
    terms and the dissipation rates. The attribute `missing_variables` of the statistics says so.

Needs numpy, xarray and netCDF4, which `module load conda; conda activate npl` provides on Casper
and Derecho.
"""

import os
import re
import sys

import numpy as np
import xarray as xr

from postprocessing import file_prefix

model = "breeze"

# Heights of the common grid of the protocol: `znew` of the organizers' interpolation_tables.py.
# interpolate_output.py continues them, with the same small offset, to the top of the domain.
levels = np.arange(5. + 1e-6, 3000., 10.)

vertical_grid = ("common grid of the protocol, every 10 m from 5 m to 2995 m: heights above z = 0, from a "
                 "linear interpolation along each column with the organizers' routine (interpolation_tables.py); "
                 "NaN below the lowest cell center of a column")

# The fields of the snapshots, with the units of their spectral densities
spectra_units = {"u": "m3 s-2", "v": "m3 s-2", "w": "m3 s-2", "t": "K2 m", "p": "Pa2 m"}


def protocol_path(destination, case, content, surname):
    """Return the path of the file `content` of `case` in `destination`, under the name of Section 5 of the protocol."""
    return os.path.join(destination, f"tables_{case}_{content}_{model}_{surname}.nc")


def at_protocol_levels(dataset):
    """Return `dataset`, a file of interpolate_output.py, at the levels of the protocol, which are its lowest 300."""
    common = dataset["z"].values

    if common.size < levels.size or np.abs(common[:levels.size] - levels).max() > 1e-9:
        raise ValueError("the lowest levels of the file are not those of the protocol")

    return dataset.isel(z=slice(0, levels.size))


def write(dataset, path):
    """
    Write `dataset` to `path`, every variable in the precision that it has. As in the files of
    interpolate_output.py, only the variables along the levels can have missing values, and only
    they get a fill value.
    """
    encoding = {}

    for name, variable in dataset.variables.items():
        encoding[name] = {"dtype": variable.dtype}
        if name == "z" or "z" not in variable.dims:
            encoding[name]["_FillValue"] = None

    dataset.to_netcdf(path, encoding=encoding)


def spectral_density(lines, Δκ):
    """
    Return the one-sided spectral density along the first axis of `lines`, which is periodic.

    Element n - 1 of the result is at the wavenumber n Δκ, for n = 1, …, Ny // 2. Its sum over n,
    times Δκ, is the variance of each line. A line with a missing value has a missing spectrum.
    """
    Ny = lines.shape[0]

    # The mean along y, at n = 0, is left out. Removing it first spares the other wavenumbers the
    # rounding errors of a large mean, which the pressure has.
    transform = np.fft.rfft(lines - lines.mean(axis=0), axis=0)[1:Ny // 2 + 1]

    # Each wavenumber stands for the pair ±n, except the highest one of an even number of points
    pairs = np.full(Ny // 2, 2.)
    if Ny % 2 == 0:
        pairs[-1] = 1.

    return pairs.reshape(-1, *([1] * (lines.ndim - 1))) * np.abs(transform) ** 2 / (Ny ** 2 * Δκ)


def check_spectra(name, density, lines, Δκ):
    """
    Check the spectra `density` of the lines along y `lines` of the field `name`. A line has all of
    its values or none, and only the lines without values have no spectrum. The sum of a spectrum
    times Δκ is the variance of its line. Return the largest difference between the two, relative
    to the largest variance.
    """
    missing = ~np.isfinite(lines)
    missing_lines = missing.all(axis=0)

    if (missing.any(axis=0) != missing_lines).any():
        raise ValueError(f"{name} has lines along y with only some of their values missing")

    if (np.isnan(density).any(axis=0) != missing_lines).any():
        raise ValueError(f"the spectra of {name} are not missing exactly for the missing lines")

    variance = lines.var(axis=0)
    difference = np.nanmax(np.abs(density.sum(axis=0) * Δκ - variance))
    largest_variance = np.nanmax(variance)
    relative = difference / largest_variance if largest_variance > 0 else difference

    if not relative < 1e-9:
        raise ValueError(f"the integrals of the spectra of {name} differ from the variances along y by {relative:.1e}")

    return relative


def spectra_of(snapshots):
    """Return the spectra along y of the fields of `snapshots`, which are at the levels of the protocol."""
    y = snapshots["y"].values
    Ny = y.size
    Δy = y[1] - y[0]

    if not np.allclose(np.diff(y), Δy, rtol=1e-12, atol=0):
        raise ValueError("the points of the snapshots are not evenly spaced along y")

    Δκ = 2 * np.pi / (Ny * Δy)
    kappa = Δκ * np.arange(1, Ny // 2 + 1)

    spectra = xr.Dataset(coords={"kappa": ("kappa", kappa, {"long_name": "angular wavenumber along y, 2π over the wavelength",
                                                            "units": "rad m-1"}),
                                 "z": snapshots["z"], "x": snapshots["x"]})

    for name, units in spectra_units.items():
        field = snapshots[name]

        if field.dims != ("y", "z", "x"):
            raise ValueError(f"the dimensions of {name} are {field.dims}, not (y, z, x)")

        lines = field.values.astype(np.float64)
        density = spectral_density(lines, Δκ)
        relative = check_spectra(name, density, lines, Δκ)

        print(f"{name}: the integrals of the spectra equal the variances along y to {relative:.1e} of the largest variance", flush=True)

        attributes = {"long_name": f"spectral density along y of the {field.attrs['long_name']}", "units": units}
        spectra[name] = (("kappa", "z", "x"), density.astype(np.float32), attributes)

    spectra["surface_height"] = snapshots["surface_height"]

    spectra.attrs = {**snapshots.attrs,
                     "spectra": "one-sided spectral density along y of the snapshots; its sum over kappa, "
                                "times the spacing of kappa, is the variance along y"}

    return spectra


def report(path, dataset, field):
    """Print what the file `path` holds, with the share of the points where `field` is missing."""
    fields = [name for name, variable in dataset.data_vars.items() if "z" in variable.dims]
    missing = float(np.isnan(dataset[field]).mean())
    print(f"Wrote {path} with {len(fields)} fields on {dict(dataset.sizes)}, {100 * missing:.1f} % of the points missing",
          flush=True)


def main(directory, case, surname, destination=None):
    # The parts of the names of the protocol are separated by underscores
    if not re.fullmatch(r"[A-Za-z0-9-]+", surname):
        raise SystemExit(f"{surname!r} cannot be the surname in the names of the protocol: use letters, digits and hyphens.")

    destination = directory if destination is None else destination
    os.makedirs(destination, exist_ok=True)
    prefix = file_prefix(directory, case)

    source = f"{prefix}_statistics_interpolated.nc"
    if os.path.exists(source):
        with xr.open_dataset(source) as interpolated:
            statistics = at_protocol_levels(interpolated)
            statistics.attrs = {**interpolated.attrs, "vertical_grid": vertical_grid}

            path = protocol_path(destination, case, "statistics", surname)
            write(statistics, path)
            report(path, statistics, "t_mean")
    else:
        print(f"No {source}: skipped", flush=True)

    source = f"{prefix}_snapshot_interpolated.nc"
    if os.path.exists(source):
        with xr.open_dataset(source) as interpolated:
            snapshots = at_protocol_levels(interpolated)
            snapshots.attrs = {**interpolated.attrs, "vertical_grid": vertical_grid}

            path = protocol_path(destination, case, "snapshots", surname)
            write(snapshots, path)
            report(path, snapshots, "t")

            spectra = spectra_of(snapshots)
            path = protocol_path(destination, case, "spectra", surname)
            write(spectra, path)
            report(path, spectra, "t")
    else:
        print(f"No {source}: skipped, and so are the spectra", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)

    main(*sys.argv[1:])

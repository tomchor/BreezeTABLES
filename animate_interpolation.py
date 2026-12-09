"""
Animate the x-z slices of a TABLES case on model levels next to the same slices on the common grid.

    python animate_interpolation.py output_directory case_name [animations_directory]

Reads from `output_directory` `tables-case_name_slices.nc`, the instantaneous x-z slices that
run_case.jl writes on model levels, and `tables-case_name_slices_interpolated.nc`, the same slices
after interpolate_output.py has brought them to the common grid with the organizers' routine.

Writes `tables-run_interpolation.mp4` and `tables-run_interpolation_final.png` to
`animations_directory`, where `run` is the name of the output directory. Without a third argument,
that is animations/ next to this script.

The rows show two fields in which an error of the interpolation is easy to see. Potential
temperature increases with height, so a wrong height displaces the isentropes. The vertical velocity
is on cell faces in the model and changes sign over a few cells, so it shows an error in the move to
cell centers and in the position along x. Solid lines are isentropes.

Left column: the output on model levels, with nothing interpolated. Every point of the panel has
the value of the nearest node of its column, and the isentropes are contoured on the
terrain-following grid itself.

Middle column: the output on the common grid. It has no values (white) between the surface and the
lowest cell center of each column.

Right column: the middle column minus a reference, which is an interpolation of the model levels
that is computed here and does not use the organizers' routine (`at_levels`). The two follow the
same conventions, so they should differ by the round-off of the single precision of the files. The
colours saturate at one thousandth of the range of the field, and so does a point where only one of
the two has a value.

Needs numpy, xarray, netCDF4, matplotlib and ffmpeg, which `module load conda; conda activate npl`
provides on Casper and Derecho.
"""

import sys

import matplotlib

matplotlib.use("Agg")  # draws without a display

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from postprocessing import animation_prefix, file_prefix, one_significant_digit, record, time_label

km = 1e-3
isentropes = np.arange(280., 330.25, 0.5)  # K
terrain_color = "0.35"


def nearest_nodes(heights, drawn_heights):
    """
    Return the index of the node of each column that is nearest to each of `drawn_heights`, where
    `heights[k, i]` is the height of node `k` of column `i`.

    `np.take_along_axis(data, nearest_nodes(heights, drawn_heights), axis=0)` is then `data[k, i]`
    at the drawn heights with nothing interpolated. This includes the heights below the surface,
    which the terrain hides when it is drawn on top.
    """
    Nz, Nx = heights.shape
    nearest = np.empty((drawn_heights.size, Nx), dtype=int)

    for i in range(Nx):
        k = np.clip(np.searchsorted(heights[:, i], drawn_heights, side="right") - 1, 0, Nz - 2)
        nearest[:, i] = np.where(drawn_heights - heights[k, i] <= heights[k + 1, i] - drawn_heights, k, k + 1)

    return nearest


def at_levels(data, heights, levels):
    """
    Interpolate each column of `data`, given at `heights[k, i]`, linearly to `levels`. Levels below
    the lowest node of a column or above the highest one are NaN, as in the organizers' routine.
    """
    interpolated = np.empty((levels.size, data.shape[1]))

    for i in range(data.shape[1]):
        interpolated[:, i] = np.interp(levels, heights[:, i], data[:, i], left=np.nan, right=np.nan)

    return interpolated


def at_cell_centers(w):
    """Return the vertical velocity at cell centers, which is where interpolate_output.py interpolates it from."""
    return (w[:-1] + w[1:]) / 2


def difference(common, reference):
    """Return `common - reference`, with infinity where only one of the two has a value."""
    Δ = common - reference
    Δ[np.isnan(common) != np.isnan(reference)] = np.inf
    return Δ


def largest(Δ):
    return np.nanmax(np.abs(Δ))


def add_axes(figure, left, bottom, width, height):
    """Add axes to `figure` at a position in pixels."""
    figure_width, figure_height = figure.get_size_inches() * figure.dpi
    return figure.add_axes([left / figure_width, bottom / figure_height, width / figure_width, height / figure_height])


def main(directory, case, animations_directory=None):
    prefix = file_prefix(directory, case)

    #####
    ##### Output on model levels and on the common grid
    #####

    # An x-z slice has one cell center and one cell face along y
    model_levels = xr.open_dataset(f"{prefix}_slices.nc", decode_times=False).isel(y=0, yf=0)
    common = xr.open_dataset(f"{prefix}_slices_interpolated.nc", decode_times=False)

    times = model_levels["time"].values
    x = model_levels["x"].values

    if not np.array_equal(common["time"].values, times):
        raise SystemExit("The slices on the common grid are not at the times of the model levels.")
    if not np.array_equal(common["x"].values, x - x[0]):
        raise SystemExit("The slices on the common grid are not at the x of the model levels.")

    center_heights = model_levels["height"].values
    face_heights = model_levels["height_w"].values
    surface = model_levels["surface_height"].values
    t_model = model_levels["t"].values
    w_model = model_levels["w"].values

    levels = common["z"].values
    t_common = common["t"].values
    w_common = common["w"].values

    #####
    ##### Figure
    #####

    Δx = x[1] - x[0]
    Lx = x.size * Δx
    x_faces = x[0] - Δx / 2 + Δx * np.arange(x.size + 1)
    top = levels[-1] + (levels[1] - levels[0]) / 2

    # The left column is drawn every 5 m, which is finer than the model levels
    drawn_heights = np.arange(2.5, top, 5.)
    nearest_centers = nearest_nodes(center_heights, drawn_heights)
    nearest_faces = nearest_nodes(face_heights, drawn_heights)

    # The colour limits are those of the common grid at all times
    t_limits = (np.floor(np.nanmin(t_common)), np.ceil(np.nanmax(t_common)))
    w_limit = max(0.1, one_significant_digit(np.nanquantile(np.abs(w_common), 0.999)))

    # The nodes of the terrain-following grid, for the isentropes of the left column
    x_nodes = np.broadcast_to(x, center_heights.shape)

    rows = (("Potential temperature", "θ", "K", "inferno", t_limits,
             lambda n: np.take_along_axis(t_model[n], nearest_centers, axis=0),
             lambda n: t_common[n],
             lambda n: at_levels(t_model[n], center_heights, levels)),
            ("Vertical velocity", "w", "m s⁻¹", "RdBu_r", (-w_limit, w_limit),
             lambda n: np.take_along_axis(w_model[n], nearest_faces, axis=0),
             lambda n: w_common[n],
             lambda n: at_levels(at_cell_centers(w_model[n]), center_heights, levels)))

    width, height = 400, 250
    left, between_panels, bar_space, bar_width, after_bar, right = 65, 20, 12, 14, 105, 130
    bottom, between_rows, above = 55, 45, 85

    column_left = (left, left + width + between_panels)
    column_left += (column_left[1] + width + bar_space + bar_width + after_bar,)
    figure_width = column_left[2] + width + bar_space + bar_width + right
    figure_height = bottom + 2 * height + between_rows + above

    # The mp4 needs even numbers of pixels
    figure_width += figure_width % 2
    figure_height += figure_height % 2

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11})
    figure = plt.figure(figsize=(figure_width / 100, figure_height / 100), dpi=100)
    title = figure.text(0.5, 1 - 28 / figure_height, "", ha="center", va="center", fontsize=12.5)

    extent_drawn = (0, Lx * km, 0, top * km)
    extent_common = (0, Lx * km, (levels[0] - (levels[1] - levels[0]) / 2) * km, top * km)
    drawn = []

    for row, (name, symbol, units, colors, limits, on_model_levels, on_common_grid, reference) in enumerate(rows):
        row_bottom = bottom + (1 - row) * (height + between_rows)
        difference_limit = (limits[1] - limits[0]) / 1000
        panels = [add_axes(figure, column, row_bottom, width, height) for column in column_left]

        panels[0].set_title(f"{name} on model levels")
        panels[1].set_title(f"{name} on the common grid")

        # Every cell has the colour of its value
        image = dict(origin="lower", aspect="auto", interpolation="nearest")
        field = dict(cmap=colors, vmin=limits[0], vmax=limits[1], **image)
        images = (panels[0].imshow(on_model_levels(0), extent=extent_drawn, **field),
                  panels[1].imshow(on_common_grid(0), extent=extent_common, **field),
                  panels[2].imshow(on_common_grid(0), extent=extent_common, cmap="RdBu_r",
                                   vmin=-difference_limit, vmax=difference_limit, **image))

        for column, ax in enumerate(panels):
            ax.stairs(surface * km, x_faces * km, fill=True, color=terrain_color, zorder=3)
            ax.set(xlim=(0, Lx * km), ylim=(0, top * km))
            ax.tick_params(labelbottom=row == 1, labelleft=column == 0)

            if row == 1:
                ax.set_xlabel("x (km)")
            if column == 0:
                ax.set_ylabel("z (km)")

        bar = add_axes(figure, column_left[1] + width + bar_space, row_bottom, bar_width, height)
        figure.colorbar(images[0], cax=bar, label=f"{symbol} ({units})")

        bar = add_axes(figure, column_left[2] + width + bar_space, row_bottom, bar_width, height)
        figure.colorbar(images[2], cax=bar, label=f"difference ({units})")

        drawn.append({"panels": panels, "images": images, "units": units, "isentropes": [], "largest": 0.,
                      "difference_limit": difference_limit,
                      "frames": (on_model_levels, on_common_grid, reference)})

    def draw(n):
        title.set_text(f"TABLES {case}, t = {time_label(times[n])}: x-z slice on model levels and on the common grid")

        for row in drawn:
            panels, images = row["panels"], row["images"]
            on_model_levels, on_common_grid, reference = row["frames"]

            Δ = difference(on_common_grid(n), reference(n))
            row["largest"] = max(row["largest"], largest(Δ))

            # The differences are drawn up to the limits of their colours. Matplotlib draws an infinite
            # value as a missing one, which would hide a point where only one of the two has a value.
            limit = row["difference_limit"]

            images[0].set_data(on_model_levels(n))
            images[1].set_data(on_common_grid(n))
            images[2].set_data(np.clip(Δ, -limit, limit))
            panels[2].set_title(f"Common grid minus reference: at most {largest(Δ):.1e} {row['units']}")

            for isentropes_drawn in row["isentropes"]:
                isentropes_drawn.remove()

            lines = dict(levels=isentropes, colors="black", alpha=0.55, linewidths=0.5)
            row["isentropes"] = [panels[0].contour(x_nodes * km, center_heights * km, t_model[n], **lines),
                                 panels[1].contour(x * km, levels * km, t_common[n], **lines)]

    #####
    ##### Animation
    #####

    animation = animation_prefix(directory, animations_directory)

    movie_file = f"{animation}_interpolation.mp4"
    record(figure, movie_file, range(len(times)), draw)

    draw(len(times) - 1)
    image_file = f"{animation}_interpolation_final.png"
    figure.savefig(image_file, dpi=200)

    print("Largest difference between the common grid and the reference at any time: "
          f"{drawn[0]['largest']:.1e} K in potential temperature, {drawn[1]['largest']:.1e} m/s in vertical velocity")
    print(f"Wrote {movie_file} and {image_file}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)

    main(*sys.argv[1:])

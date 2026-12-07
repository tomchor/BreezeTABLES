"""
Animate the slices and the sections of a TABLES case.

    python animate.py output_directory case_name [animations_directory]

Reads from `output_directory` the files that interpolate_output.py writes on the common grid,
`tables-case_name_slices_interpolated.nc` (instantaneous x-z slices) and
`tables-case_name_sections_interpolated.nc` (averages along y), and two files that run_case.jl
writes on model levels: `tables-case_name_xy_slices.nc` (instantaneous x-y slices) and
`tables-case_name_slices.nc`, for the position of the x-z slice and the spacing of the levels. The
files must have been saved at the same times, which is the default of run_case.jl.

Writes `tables-run.mp4` and `tables-run_final.png` to `animations_directory`, where `run` is the
name of the output directory. Without a third argument, that is animations/ next to this script.

Left panel: vertical velocity in the x-y slice, which is on a model level. Top right panel: vertical
velocity in the x-z slice. Bottom right panel: wind across the ridge, averaged along the ridge.
Solid lines are isentropes. Dashed lines show where each slice cuts the other.

Nothing is interpolated here: every cell of the x-z panels has the colour of its value. Gray is the
terrain, drawn up to the lowest level of the common grid that has a value in each column, which is
less than 10 m above the lowest cell center.

Needs numpy, xarray, netCDF4, matplotlib and ffmpeg, which `module load conda; conda activate npl`
provides on Casper and Derecho.
"""

import sys

import matplotlib

matplotlib.use("Agg")  # draws without a display

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
import xarray as xr

from postprocessing import animation_prefix, file_prefix, one_significant_digit, record, time_label

km = 1e-3
damping_base = 3000.  # m, where the damping layer starts
isentropes = np.arange(280., 330.25, 0.5)  # K
terrain_color = "0.35"
dashes = dict(color="black", linestyle="--", linewidth=1)


def panel_size(length, height, available_length, available_height):
    """Return the size of the largest panel with the proportions of a `length` × `height` domain that fits in the available size."""
    scale = min(available_length / length, available_height / height)
    return round(length * scale), round(height * scale)


def add_axes(figure, left, bottom, width, height):
    """Add axes to `figure` at a position in pixels."""
    figure_width, figure_height = figure.get_size_inches() * figure.dpi
    return figure.add_axes([left / figure_width, bottom / figure_height, width / figure_width, height / figure_height])


def color_limit(frames, undamped):
    """Return a limit of the colours for `frames[time, z, x]`: nearly the largest magnitude below the damping layer."""
    return max(0.1, one_significant_digit(np.nanquantile(np.abs(frames[:, undamped, :]), 0.999)))


def main(directory, case, animations_directory=None):
    prefix = file_prefix(directory, case)

    slices = xr.open_dataset(f"{prefix}_slices_interpolated.nc", decode_times=False)
    sections = xr.open_dataset(f"{prefix}_sections_interpolated.nc", decode_times=False)
    xy_slices = xr.open_dataset(f"{prefix}_xy_slices.nc", decode_times=False).isel(z=0, zf=0)
    model_levels = xr.open_dataset(f"{prefix}_slices.nc", decode_times=False)

    times = slices["time"].values
    if not np.array_equal(times, xy_slices["time"].values):
        raise SystemExit("The x-z and the x-y slices were not saved at the same times.")
    if not np.array_equal(times, sections["time"].values):
        raise SystemExit("The slices and the sections were not saved at the same times.")

    # Cell centers in the coordinates of the model. The common grid has x from the first of them.
    x = xy_slices["x"].values
    y = xy_slices["y"].values
    Δx = x[1] - x[0]
    Lx, Ly = x.size * Δx, y.size * (y[1] - y[0])

    if not np.allclose(slices["x"].values, x - x[0]):
        raise SystemExit("The slices on the common grid are not at the x of the x-y slices.")

    levels = slices["z"].values
    level_spacing = levels[1] - levels[0]
    Lz = levels[-1] + level_spacing / 2

    w_xz = slices["w"].values
    t_xz = slices["t"].values
    u_mean = sections["u"].values
    t_mean = sections["t"].values
    w_xy = xy_slices["w"].values

    # Where each slice lies in the other
    y_slice = float(model_levels["y"][0])
    xy_heights = xy_slices["height_w"].values

    # Gray below the lowest level that has a value in each column, which is the same at all times
    terrain = np.where(np.cumsum(np.isfinite(w_xz[0]), axis=0) == 0, 1., np.nan)

    # The colour limits are those of the flow below the damping layer
    undamped = levels < damping_base
    w_limit = color_limit(w_xz, undamped)
    u_limit = color_limit(u_mean, undamped)

    #####
    ##### Figure
    #####

    # Every panel shows the whole domain and keeps the proportions of the data. With the
    # 10.24 km × 20.48 km × 5 km of the protocol, the sizes give a figure of about 1200 × 800 pixels.
    xy_width, xy_height = panel_size(Lx, Ly, 400, 640)
    xz_width, xz_height = panel_size(Lx, Lz, 1040 - xy_width, 300)

    left, between_columns, bar_space, bar_width, right = 70, 100, 15, 16, 90
    bottom, between_rows, top = 60, 60, 90
    rows_height = 2 * xz_height + between_rows
    panels_height = max(xy_height, rows_height)

    figure_width = left + xy_width + between_columns + xz_width + bar_space + bar_width + right
    figure_height = bottom + panels_height + top

    # The mp4 needs even numbers of pixels
    figure_width += figure_width % 2
    figure_height += figure_height % 2

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11})
    figure = plt.figure(figsize=(figure_width / 100, figure_height / 100), dpi=100)
    title = figure.text(0.5, 1 - 28 / figure_height, "", ha="center", va="center", fontsize=12.5)

    Δz = float(model_levels["zf"][1] - model_levels["zf"][0])  # reference spacing of the lowest level
    title_text = f"TABLES {case} with {Δx:.0f} m × {Δz:.0f} m cells, t = "

    colors = plt.get_cmap("RdBu_r")

    ax_xy = add_axes(figure, left, bottom + (panels_height - xy_height) / 2, xy_width, xy_height)

    if xy_heights.max() - xy_heights.min() < 1:
        ax_xy.set_title(f"Vertical velocity at z = {xy_heights[0]:.0f} m")
    else:
        lowest_height, highest_height = xy_heights.min(), xy_heights.max()
        ax_xy.set_title(f"Vertical velocity on the model level\nat z = {lowest_height:.0f} to {highest_height:.0f} m")

    # The colours are those of the x-z slice
    image_xy = ax_xy.imshow(w_xy[0], origin="lower", aspect="auto", extent=(0, Lx * km, 0, Ly * km),
                            cmap=colors, vmin=-w_limit, vmax=w_limit)
    ax_xy.axhline(y_slice * km, **dashes)
    ax_xy.set(xlabel="x (km)", ylabel="y (km)")

    rows = (("Vertical velocity in an x-z slice", w_xz, t_xz, w_limit, "w (m s⁻¹)"),
            ("Wind across the ridge, averaged along the ridge", u_mean, t_mean, u_limit, "u (m s⁻¹)"))

    x_left = left + xy_width + between_columns
    extent = (0, Lx * km, (levels[0] - level_spacing / 2) * km, Lz * km)
    drawn = []

    for row, (row_title, frames, isentrope_frames, limit, label) in enumerate(rows):
        y_bottom = bottom + (panels_height - rows_height) / 2 + (1 - row) * (xz_height + between_rows)
        ax = add_axes(figure, x_left, y_bottom, xz_width, xz_height)
        ax.set_title(row_title)

        # Every cell has the colour of its value. The terrain is drawn over the isentropes.
        cells = dict(origin="lower", aspect="auto", extent=extent, interpolation="nearest")
        image = ax.imshow(frames[0], cmap=colors, vmin=-limit, vmax=limit, **cells)
        ax.imshow(terrain, cmap=ListedColormap([terrain_color]), zorder=3, **cells)
        ax.set(xlim=(0, Lx * km), ylim=(0, Lz * km), ylabel="z (km)")

        if row == 0:
            ax.plot(x * km, xy_heights * km, zorder=4, **dashes)
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("x (km)")

        bar = add_axes(figure, x_left + xz_width + bar_space, y_bottom, bar_width, xz_height)
        figure.colorbar(image, cax=bar, label=label)

        drawn.append({"axes": ax, "image": image, "frames": frames,
                      "isentrope_frames": isentrope_frames, "isentropes": None})

    def draw(n):
        title.set_text(title_text + time_label(times[n]))
        image_xy.set_data(w_xy[n])

        for panel in drawn:
            panel["image"].set_data(panel["frames"][n])

            if panel["isentropes"] is not None:
                panel["isentropes"].remove()

            panel["isentropes"] = panel["axes"].contour(x * km, levels * km, panel["isentrope_frames"][n],
                                                        levels=isentropes, colors="black", alpha=0.55, linewidths=0.5)

    #####
    ##### Animation
    #####

    animation = animation_prefix(directory, animations_directory)

    movie_file = f"{animation}.mp4"
    record(figure, movie_file, range(len(times)), draw)

    draw(len(times) - 1)
    image_file = f"{animation}_final.png"
    figure.savefig(image_file, dpi=200)

    print(f"Wrote {movie_file} and {image_file}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)

    main(*sys.argv[1:])

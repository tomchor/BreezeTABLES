"""Functions shared by the scripts that post-process the output of a TABLES case."""

import os


def file_prefix(directory, case):
    """Return the path that the name of every file of `case` in `directory` starts with, as run_case.jl sets it."""
    return os.path.join(directory, f"tables-{case}")


def animation_prefix(directory, animations_directory=None):
    """
    Return the path that the names of the animations of the run in `directory` start with.

    An animation is named after its run, so that two runs of a case do not overwrite each other's.
    Without `animations_directory`, the animations go to animations/ next to this file.
    """
    if animations_directory is None:
        animations_directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animations")

    os.makedirs(animations_directory, exist_ok=True)

    return os.path.join(animations_directory, "tables-" + os.path.basename(os.path.realpath(directory)))


def time_label(seconds):
    """Return a time as hours, minutes and seconds, like `2:05:00`."""
    seconds = round(float(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def one_significant_digit(value):
    """Return `value` rounded to one significant digit."""
    return float(f"{value:.0e}")


def record(figure, path, frames, update, frames_per_second=15):
    """Write `figure` to the mp4 file `path`, with one image for each of `frames` after `update(frame)` has drawn it."""
    from matplotlib.animation import FFMpegWriter

    writer = FFMpegWriter(fps=frames_per_second)

    with writer.saving(figure, path, dpi=figure.dpi):
        for frame in frames:
            update(frame)
            writer.grab_frame()

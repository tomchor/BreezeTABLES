"""Functions shared by the scripts that post-process the output of a TABLES case."""

import os


def file_prefix(directory, case):
    """
    Return the path that the names of the output files of `case` in `directory` start with.

    The production runs name their files `tables-<case>_...`, and run_case.jl names them `<case>_...`.
    """
    prefixed = any(name.startswith(f"tables-{case}_") for name in os.listdir(directory))
    return os.path.join(directory, f"tables-{case}" if prefixed else case)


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

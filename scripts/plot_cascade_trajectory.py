#!/usr/bin/env python3
"""Plot energetic-atom time exposures and animations from LAMMPS custom dumps.

Requires NumPy and Matplotlib; MP4 additionally needs ffmpeg, GIF needs Pillow.
LAMMPS metal units (angstrom, ps, eV) are assumed. See README_cascade_trajectory.md.
"""

import argparse
import gzip
import math
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np


Frame = namedtuple("Frame", "step time positions energies bounds")


def open_text(path):
    path = Path(path)
    return (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz"
            else path.open(encoding="utf-8"))


def read_log(path):
    """Read exact Step/Time pairs from MD thermo tables, stopping at minimization.

    Repeated boundary steps between successive run commands are kept once.
    No constant-dt assumption or interpolation is applied to adaptive timesteps.
    """
    times = {}
    columns = None
    has_minimization = False
    with open_text(path) as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "units" and len(fields) > 1 and fields[1] != "metal":
                raise ValueError("only LAMMPS metal units are supported")
            if (fields[0] == "minimize" or
                    (line.startswith("Setting up ") and "minimization" in line)):
                has_minimization = True
                break
            if fields[0] == "Step" and "Time" in fields:
                columns = fields
                continue
            if line.startswith("Loop time"):
                columns = None
                continue
            if columns is None:
                continue
            try:
                step = int(fields[columns.index("Step")])
                time = float(fields[columns.index("Time")])
            except (ValueError, IndexError):
                # fix halt messages can appear immediately before a final row.
                continue
            if not math.isfinite(time):
                raise ValueError("non-finite MD time in log")
            if step in times and not math.isclose(times[step], time, abs_tol=1e-9):
                raise ValueError("log reuses step {} with different MD times".format(step))
            times.setdefault(step, time)
    if not times:
        raise ValueError("log has no MD thermo table with Step and Time columns")
    return times, max(times) if has_minimization else None


def iter_dump(path, threshold_ev, ke_column="c_myKE", stop_step=None):
    """Stream frames, retaining only positions/energies strictly above threshold.

    Input is plain text or gzip, with orthogonal BOX BOUNDS and x/y/z columns.
    Atom order and membership may change freely; frames are independent clouds.
    Optional ITEM: TIME and ITEM: UNITS headers are accepted.
    """
    with open_text(path) as handle:
        def required_line():
            line = handle.readline()
            if not line:
                raise ValueError("truncated LAMMPS dump")
            return line.strip()

        pending_time = None
        previous_step = None
        for line in handle:
            header = line.strip()
            if not header:
                continue
            if header == "ITEM: UNITS":
                if required_line() != "metal":
                    raise ValueError("only LAMMPS metal units are supported")
                continue
            if header == "ITEM: TIME":
                pending_time = float(required_line())
                continue
            if header != "ITEM: TIMESTEP":
                raise ValueError("expected ITEM: TIMESTEP, got " + header)
            step = int(required_line())
            if stop_step is not None and step > stop_step:
                return
            if previous_step is not None and step <= previous_step:
                raise ValueError("dump timesteps must be strictly increasing")
            previous_step = step
            if required_line() != "ITEM: NUMBER OF ATOMS":
                raise ValueError("expected ITEM: NUMBER OF ATOMS")
            count = int(required_line())
            if count < 0:
                raise ValueError("negative atom count")
            box_header = required_line()
            if not box_header.startswith("ITEM: BOX BOUNDS"):
                raise ValueError("expected ITEM: BOX BOUNDS")
            if any(token in box_header.split() for token in ("xy", "xz", "yz", "abc")):
                raise ValueError("triclinic boxes are not supported")
            bounds = np.asarray([[float(v) for v in required_line().split()]
                                 for _ in range(3)])
            if (bounds.shape != (3, 2) or not np.isfinite(bounds).all() or
                    np.any(bounds[:, 0] >= bounds[:, 1])):
                raise ValueError("invalid orthogonal box bounds")
            atom_header = required_line()
            if not atom_header.startswith("ITEM: ATOMS "):
                raise ValueError("expected ITEM: ATOMS")
            columns = atom_header.split()[2:]
            try:
                indices = [columns.index(c) for c in ("x", "y", "z", ke_column)]
            except ValueError as exc:
                raise ValueError("ATOMS must contain x y z and " + ke_column) from exc
            # One raw frame at a time, rather than decompressing the whole file.
            rows = [required_line() for _ in range(count)]
            values = np.fromstring("\n".join(rows), sep=" ")
            if values.size != count * len(columns):
                raise ValueError("invalid atom data at step {}".format(step))
            values = values.reshape((count, len(columns)))[:, indices]
            if not np.isfinite(values).all() or np.any(values[:, 3] < 0):
                raise ValueError("non-finite coordinates or invalid kinetic energy")
            hot = values[values[:, 3] > threshold_ev]
            yield Frame(step, pending_time, hot[:, :3], hot[:, 3], bounds)
            pending_time = None


def load_frames(args):
    log_path = args.log
    if log_path is None and args.timestep_ps is None:
        for name in ("log.lammps", "log.lammps.gz"):
            candidate = args.dump.parent / name
            if candidate.is_file():
                log_path = candidate
                break
    times, md_end = read_log(log_path) if log_path else ({}, None)
    if log_path:
        print("MD times: {}".format(log_path), file=sys.stderr)
    if args.md_end_step is not None:
        md_end = min(md_end, args.md_end_step) if md_end is not None else args.md_end_step
    if md_end is None:
        print("Note: no minimization boundary found; use --md-end-step if needed.",
              file=sys.stderr)
    frames = []
    selected_count = 0
    previous_time = None
    for frame in iter_dump(args.dump, args.threshold_ev, args.ke_column, md_end):
        if log_path:
            if frame.step not in times:
                raise ValueError("step {} is missing from log Step/Time output; "
                                 "use a log with matching thermo frequency".format(frame.step))
            time = times[frame.step]
        elif args.timestep_ps is not None:
            time = frame.step * args.timestep_ps
        elif frame.time is not None:
            time = frame.time
        else:
            raise ValueError("no physical times: provide neighboring log.lammps, "
                             "--log, ITEM: TIME, or --timestep-ps for constant-dt data")
        if not math.isfinite(time) or (previous_time is not None and time <= previous_time):
            raise ValueError("MD frame times must be finite and strictly increasing")
        previous_time = time
        if time < args.time_min_ps:
            continue
        if args.time_max_ps is not None and time > args.time_max_ps:
            break
        if selected_count % args.frame_stride == 0:
            frames.append(frame._replace(time=time))
        selected_count += 1
    if not frames:
        raise ValueError("no MD frames in the selected time window")
    if not any(len(frame.energies) for frame in frames):
        raise ValueError("no saved atoms exceed the kinetic-energy threshold in selected frames")
    print("Loaded {} frames, {:.6g}–{:.6g} ps; {} observations with KE > {:g} eV".format(
        len(frames), frames[0].time, frames[-1].time,
        sum(len(f.energies) for f in frames), args.threshold_ev), file=sys.stderr)
    return frames


def read_pka_position(path, pka_id):
    """Read the PKA's Cartesian position from the first initial-state dump frame.

    Only id/x/y/z are required. The supplied file must use the trajectory's
    coordinate system; a defect-analysis reference lattice may use another box.
    """
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("ITEM: ATOMS "):
                columns = line.split()[2:]
                break
        else:
            raise ValueError("PKA initial dump has no ATOMS header")
        try:
            id_index = columns.index("id")
            xyz_indices = [columns.index(axis) for axis in ("x", "y", "z")]
        except ValueError as exc:
            raise ValueError("PKA initial dump must contain id x y z") from exc
        for line in handle:
            if line.startswith("ITEM:"):
                break
            if not line.strip():
                continue
            fields = line.split()
            try:
                if int(fields[id_index]) != pka_id:
                    continue
                position = tuple(float(fields[index]) for index in xyz_indices)
            except (ValueError, IndexError) as exc:
                raise ValueError("invalid atom row in PKA initial dump") from exc
            if not all(math.isfinite(value) for value in position):
                raise ValueError("PKA position must be finite")
            return position
    raise ValueError("PKA atom {} is absent from the first initial-state frame".format(pka_id))


def resolve_pka_position(args):
    if args.pka_initial_dump is not None:
        args.pka_position = read_pka_position(args.pka_initial_dump, args.pka_id)
        print("PKA {} initial position (Å): {} from {}".format(
            args.pka_id, args.pka_position, args.pka_initial_dump), file=sys.stderr)
    return args.pka_position


def plot_limits(frames, full_box, pka_position=None):
    arrays = [f.bounds if full_box else f.positions for f in frames
              if full_box or len(f.positions)]
    if full_box:
        lower = np.min([b[:, 0] for b in arrays], axis=0)
        upper = np.max([b[:, 1] for b in arrays], axis=0)
    else:
        lower = np.min([p.min(axis=0) for p in arrays], axis=0)
        upper = np.max([p.max(axis=0) for p in arrays], axis=0)
    if pka_position is not None:
        lower = np.minimum(lower, pka_position)
        upper = np.maximum(upper, pka_position)
    center = (lower + upper) / 2
    half_width = max(float(np.max(upper - lower)) * 0.55, 1.0)
    return center - half_width, center + half_width


def make_axes(args, limits, subtitle):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    for axis, label in zip(
            (ax.xaxis, ax.yaxis, ax.zaxis), ("x (Å)", "y (Å)", "z (Å)")):
        axis.set_label_text(label)
        axis.set_pane_color((0.97, 0.97, 0.97, 1.0))
    ax.set_xlim(limits[0][0], limits[1][0])
    ax.set_ylim(limits[0][1], limits[1][1])
    ax.set_zlim(limits[0][2], limits[1][2])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=args.elev, azim=args.azim)
    if args.pka_position is not None:
        x, y, z = args.pka_position
        # A Line3D marker projects with the camera but stays visible above the
        # scatter collections, even in dense clouds or empty energetic frames.
        ax.plot([x], [y], [z], linestyle="None", marker="*", markersize=12,
                color="#d62728", markeredgecolor="white", markeredgewidth=0.8,
                zorder=20, label="PKA origin")
        ax.legend(loc="upper right", framealpha=0.9)
    ax.set_title("{}\n{}".format(args.title, subtitle), pad=20)
    fig.subplots_adjust(left=0.02, right=0.87, bottom=0.12, top=0.90)
    return fig, ax


def time_exposure_data(frames, args):
    """Return all qualifying saved positions, their times in fs, and one scale."""
    from matplotlib.colors import Normalize

    positions = np.concatenate([f.positions for f in frames])
    times = np.concatenate([np.full(len(f.energies), f.time * 1000) for f in frames])
    low = args.time_min_ps * 1000
    high = (args.time_max_ps if args.time_max_ps is not None else frames[-1].time) * 1000
    norm = Normalize(vmin=low, vmax=high if high > low else low + 1e-6)
    return positions, times, norm


def render_static(frames, args, limits, path):
    import matplotlib.pyplot as plt

    fig, ax = make_axes(args, limits, "Time exposure · $E_\\mathrm{kin} > %g$ eV" % args.threshold_ev)
    positions, times, norm = time_exposure_data(frames, args)
    points = ax.scatter(*positions.T, c=times, cmap=args.time_cmap, norm=norm,
                        s=args.point_size, alpha=args.alpha, linewidths=0,
                        depthshade=False, rasterized=True)
    fig.colorbar(points, ax=ax, shrink=0.68, pad=0.08, label="MD time (fs)")
    fig.savefig(str(path), dpi=args.dpi)
    plt.close(fig)


def animation_timeline(frames, args):
    """Return movie-clock times and indices into saved frames.

    Physical playback samples an evenly spaced MD clock. Each movie frame
    uses the latest saved snapshot at or before that clock time (zero-order
    hold), without interpolating atoms whose membership can change. A final
    snapshot can be held through an explicitly requested time limit.
    """
    saved_times = np.asarray([frame.time for frame in frames])
    if args.playback == "frames":
        return saved_times, np.arange(len(frames))
    start = saved_times[0]
    end = args.time_max_ps if args.time_max_ps is not None else saved_times[-1]
    interval = args.ps_per_second / args.fps
    # Include a tick exactly on the end, allowing for floating-point rounding.
    intervals = np.nextafter((end - start) / interval, np.inf)
    count = int(math.floor(intervals)) + 1
    clock_times = np.minimum(start + np.arange(count) * interval, end)
    if args.cumulative and clock_times[-1] < saved_times[-1]:
        # Cover the last input snapshot without revealing future points or
        # shortening the last interval and breaking proportional playback.
        clock_times = np.append(clock_times, start + count * interval)
    indices = np.searchsorted(saved_times, clock_times, side="right") - 1
    return clock_times, indices


def render_animation(frames, args, limits, path):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.colors import LogNorm

    clock_times, source_indices = animation_timeline(frames, args)
    movie_count = len(clock_times)
    if args.playback == "physical":
        print("Physical playback: {} movie frames at {:g} fps; {:g} ps per video second "
              "({:g} ps per movie frame)".format(
                  movie_count, args.fps, args.ps_per_second, args.ps_per_second / args.fps),
              file=sys.stderr)
    if args.ffmpeg:
        mpl.rcParams["animation.ffmpeg_path"] = str(args.ffmpeg)
    if path.suffix == ".mp4":
        if not animation.writers.is_available("ffmpeg"):
            raise ValueError("MP4 requires ffmpeg on PATH or --ffmpeg /path/to/ffmpeg; "
                             "alternatively use --animation-format gif")
        writer = animation.FFMpegWriter(fps=args.fps, codec="libx264",
                                        extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    else:
        writer = animation.PillowWriter(fps=args.fps)
    if args.cumulative:
        positions, times, norm = time_exposure_data(frames, args)
        # Prefix lengths include every retained input snapshot, even those
        # skipped by physical-time movie sampling. Held snapshots add no copies.
        point_ends = np.cumsum([len(frame.positions) for frame in frames])
        cmap = args.time_cmap
        colorbar_label = "MD time (fs)"
        extend = "neither"
        subtitle = "Cumulative · $E_\\mathrm{kin} > %g$ eV" % args.threshold_ev
    else:
        maximum = max(float(f.energies.max()) for f in frames if len(f.energies))
        minimum = min(float(f.energies.min()) for f in frames if len(f.energies))
        vmin = args.energy_min_ev if args.energy_min_ev is not None else args.threshold_ev
        vmax = args.energy_max_ev if args.energy_max_ev is not None else maximum
        if vmin <= 0 or vmax <= vmin:
            raise ValueError("logarithmic energy scale requires 0 < energy minimum < maximum; "
                             "set --energy-min-ev/--energy-max-ev")
        norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
        cmap = args.energy_cmap
        colorbar_label = "Kinetic energy (eV)"
        extend = {(False, False): "neither", (True, False): "min",
                  (False, True): "max", (True, True): "both"}[(vmin > minimum, vmax < maximum)]
        subtitle = "$E_\\mathrm{kin} > %g$ eV" % args.threshold_ev
    fig, ax = make_axes(args, limits, subtitle)
    scatter = None
    scale = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    scale.set_array([])
    fig.colorbar(scale, ax=ax, shrink=0.68, pad=0.08,
                 label=colorbar_label, extend=extend)
    # Fixed decimal precision, padding and monospaced digits keep the label
    # width constant even as time crosses powers of ten.
    time_width = len("{:.1f}".format(float(np.max(clock_times)) * 1000))
    status = fig.text(0.5, 0.095, "", ha="center", fontsize=11, fontfamily="monospace")
    try:
        with writer.saving(fig, str(path), args.dpi):
            for index, (clock_time, source_index) in enumerate(zip(clock_times, source_indices)):
                frame = frames[source_index]
                if args.rotate:
                    fraction = index / max(movie_count - 1, 1)
                    ax.view_init(elev=args.elev,
                                 azim=args.azim + args.rotation_deg * fraction)
                if scatter is not None:
                    scatter.remove()
                if args.cumulative:
                    end = point_ends[source_index]
                    frame_positions, frame_colors = positions[:end], times[:end]
                else:
                    frame_positions, frame_colors = frame.positions, frame.energies
                scatter = ax.scatter(*frame_positions.T, c=frame_colors,
                                     cmap=cmap, norm=norm, s=args.point_size,
                                     alpha=args.alpha, linewidths=0, depthshade=False)
                status.set_text("t = {:{width}.1f} fs".format(clock_time * 1000, width=time_width))
                writer.grab_frame()
                if index % 100 == 0 or index == movie_count - 1:
                    print("Rendered frame {}/{}".format(index + 1, movie_count), file=sys.stderr)
    finally:
        plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path, help="displaced_atoms.txt[.gz]")
    parser.add_argument("--output-prefix", type=Path, default=Path("cascade"),
                        help="output path prefix (default: cascade)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--static-only", action="store_true")
    mode.add_argument("--animation-only", action="store_true")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--log", type=Path, help="LAMMPS log (default: beside dump)")
    timing.add_argument("--timestep-ps", type=float,
                        help="explicit constant dt; never use for adaptive-dt trajectories")
    parser.add_argument("--md-end-step", type=int, help="last physical MD step, inclusive")
    parser.add_argument("--threshold-ev", type=float, default=10.0, help="strict KE cutoff (default: 10)")
    parser.add_argument("--ke-column", default="c_myKE")
    pka = parser.add_mutually_exclusive_group()
    pka.add_argument("--pka-position", type=float, nargs=3, metavar=("X", "Y", "Z"),
                     help="original PKA position in trajectory coordinates (Å)")
    pka.add_argument("--pka-initial-dump", type=Path,
                     help="initial-state LAMMPS dump containing the PKA atom")
    parser.add_argument("--pka-id", type=int, help="atom ID to read from --pka-initial-dump")
    parser.add_argument("--time-min-ps", type=float, default=0.0)
    parser.add_argument("--time-max-ps", type=float)
    parser.add_argument("--frame-stride", type=int, default=1, help="keep every Nth frame for both plots")
    parser.add_argument("--cumulative", action="store_true",
                        help="retain all earlier qualifying positions, colored by MD time like the static PNG")
    parser.add_argument("--animation-format", choices=("mp4", "gif"), default="mp4")
    parser.add_argument("--ffmpeg", type=Path, help="ffmpeg executable, if absent from PATH")
    parser.add_argument("--fps", type=float, default=30.0, help="movie frames per playback second")
    parser.add_argument("--playback", choices=("frames", "physical"), default="frames",
                        help="one movie frame per snapshot, or uniformly advancing MD time")
    parser.add_argument("--ps-per-second", type=float, default=0.1,
                        help="MD ps per video second with --playback physical (default: 0.1)")
    parser.add_argument("--energy-min-ev", type=float, help="color scale minimum (default: threshold)")
    parser.add_argument("--energy-max-ev", type=float, help="color scale maximum (default: global maximum)")
    parser.add_argument("--time-cmap", default="viridis")
    parser.add_argument("--energy-cmap", default="inferno")
    parser.add_argument("--point-size", type=float, default=3.0, help="Matplotlib marker area in points squared")
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    parser.add_argument("--rotate", action="store_true",
                        help="orbit camera around the fixed plot center during animation")
    parser.add_argument("--rotation-deg", type=float, default=180.0,
                        help="total azimuth sweep with --rotate (default: 180; negative reverses direction)")
    parser.add_argument("--full-box", action="store_true", help="show full MD box instead of energetic-atom extent")
    parser.add_argument("--title", default="Collision cascade")
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args(argv)
    for name in ("threshold_ev", "time_min_ps", "time_max_ps", "timestep_ps", "fps",
                 "energy_min_ev", "energy_max_ev", "point_size", "alpha", "elev", "azim",
                 "rotation_deg", "ps_per_second"):
        value = getattr(args, name)
        if value is not None and not math.isfinite(value):
            parser.error("--{} must be finite".format(name.replace("_", "-")))
    if args.threshold_ev < 0 or args.time_min_ps < 0:
        parser.error("threshold and start time must be nonnegative")
    if args.time_max_ps is not None and args.time_max_ps <= args.time_min_ps:
        parser.error("--time-max-ps must exceed --time-min-ps")
    if (args.frame_stride < 1 or args.dpi < 1 or args.fps <= 0 or
            args.point_size <= 0 or not 0 < args.alpha <= 1):
        parser.error("stride, dpi, fps and point size must be positive; alpha must be in (0, 1]")
    if args.timestep_ps is not None and args.timestep_ps <= 0:
        parser.error("--timestep-ps must be positive")
    if args.ps_per_second <= 0:
        parser.error("--ps-per-second must be positive")
    if args.pka_position is not None and not all(math.isfinite(v) for v in args.pka_position):
        parser.error("--pka-position coordinates must be finite")
    if (args.pka_initial_dump is None) != (args.pka_id is None):
        parser.error("--pka-initial-dump and --pka-id must be supplied together")
    if args.pka_id is not None and args.pka_id < 1:
        parser.error("--pka-id must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    try:
        resolve_pka_position(args)
        frames = load_frames(args)
        limits = plot_limits(frames, args.full_box, args.pka_position)
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        if not args.animation_only:
            path = Path(str(args.output_prefix) + "_time.png")
            render_static(frames, args, limits, path)
            print("Wrote {}".format(path))
        if not args.static_only:
            suffix = "_cumulative." if args.cumulative else "_energy."
            path = Path(str(args.output_prefix) + suffix + args.animation_format)
            render_animation(frames, args, limits, path)
            print("Wrote {}".format(path))
    except (OSError, ValueError, RuntimeError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

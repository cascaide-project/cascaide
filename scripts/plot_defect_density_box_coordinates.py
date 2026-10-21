#!/usr/bin/env python3
"""Plot cascade-defect density in the original Cartesian MD-box coordinates."""

import argparse
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


PROJECTIONS = {
    "xz": (0, 2, "x", "z"),
    "yz": (1, 2, "y", "z"),
    "xy": (0, 1, "x", "y"),
}


def _open_text(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_lammps_dump(path):
    """Return positions and orthogonal box bounds from a one-frame dump."""
    positions = []
    bounds = None
    indices = None
    with _open_text(path) as handle:
        lines = iter(handle)
        for line in lines:
            if line.startswith("ITEM: BOX BOUNDS"):
                if bounds is not None:
                    raise ValueError("multiple frames are not supported")
                header = line.split()[3:]
                if any(token in {"xy", "xz", "yz"} for token in header):
                    raise ValueError("triclinic boxes are not supported")
                rows = []
                try:
                    for _ in range(3):
                        values = next(lines).split()
                        rows.append((float(values[0]), float(values[1])))
                except (StopIteration, IndexError, ValueError) as exc:
                    raise ValueError("invalid BOX BOUNDS block") from exc
                if any(not (math.isfinite(lo) and math.isfinite(hi) and lo < hi)
                       for lo, hi in rows):
                    raise ValueError("invalid BOX BOUNDS block")
                bounds = tuple(rows)
            elif line.startswith("ITEM: ATOMS"):
                if indices is not None:
                    raise ValueError("multiple frames are not supported")
                columns = line.split()[2:]
                try:
                    indices = tuple(columns.index(axis) for axis in ("x", "y", "z"))
                except ValueError as exc:
                    raise ValueError("ATOMS header must contain x, y, and z") from exc
            elif line.startswith("ITEM:") or indices is None:
                continue
            elif line.strip():
                values = line.split()
                try:
                    position = tuple(float(values[index]) for index in indices)
                except (IndexError, ValueError) as exc:
                    raise ValueError(f"invalid atom row: {line.rstrip()}") from exc
                if not all(math.isfinite(value) for value in position):
                    raise ValueError(f"invalid atom row: {line.rstrip()}")
                positions.append(position)
    if bounds is None:
        raise ValueError("missing ITEM: BOX BOUNDS header")
    if indices is None:
        raise ValueError("missing ITEM: ATOMS header")
    return positions, bounds


def _output_path(dataset_dir, state_data, kind):
    keys = {"vacancy": ("vacancy_dump", "vacancies", "vac"),
            "sia": ("sia_dump", "sias", "sia")}[kind]
    outputs = state_data.get("output_files", {})
    if isinstance(outputs, list):
        suffixes = (("_vac.dump", "_vac.dump.gz") if kind == "vacancy"
                    else ("_sia.dump", "_sia.dump.gz"))
        matches = [value for value in outputs
                   if any(str(value).endswith(suffix) for suffix in suffixes)]
        if len(matches) != 1:
            raise ValueError(f"expected one {kind} dump in output_files")
        path = Path(matches[0])
        return path if path.is_absolute() else dataset_dir / path
    for key in keys:
        if outputs.get(key):
            path = Path(outputs[key])
            return path if path.is_absolute() else dataset_dir / path
    raise ValueError(f"{kind} dump is not recorded in output_files")


def _xyz(mapping):
    try:
        values = tuple(float(mapping[axis]) for axis in ("x", "y", "z"))
    except (KeyError, TypeError, ValueError):
        return None
    return values if all(math.isfinite(value) for value in values) else None


def _same_bounds(left, right, tolerance=1e-8):
    return all(math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
               for pair_a, pair_b in zip(left, right)
               for a, b in zip(pair_a, pair_b))


def discover_dataset_dirs(inputs):
    found = {}
    for item in inputs:
        item = Path(item).resolve()
        if item.is_file() and item.name == "metadata.json":
            found[item.parent] = None
        elif item.is_dir() and (item / "metadata.json").is_file():
            found[item] = None
        elif item.is_dir():
            for metadata in sorted(item.glob("*/metadata.json")):
                found[metadata.parent] = None
        else:
            raise ValueError(f"not a metadata file or dataset path: {item}")
    if not found:
        raise ValueError("no metadata.json files found")
    return list(found)


def add_cascade(group, positions, bounds, pka_position, bin_width):
    """Add one non-empty cascade with total histogram weight one."""
    if not positions:
        raise ValueError("defect cloud is empty")
    if group["bounds"] is None:
        group["bounds"] = bounds
    elif not _same_bounds(group["bounds"], bounds):
        raise ValueError("box bounds vary within a dataset")

    point_weight = 1.0 / len(positions)
    for projection, (first, second, _, _) in PROJECTIONS.items():
        for position in positions:
            index = (math.floor(position[first] / bin_width),
                     math.floor(position[second] / bin_width))
            group["bins"][projection][index] += point_weight
    group["n_nonempty"] += 1
    group["n_defects"] += len(positions)
    if pka_position is not None:
        group["pka_positions"].add(pka_position)


def analyze_dataset(dataset_dir, state, bin_width):
    with (dataset_dir / "metadata.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    name = metadata.get("dataset_name") or dataset_dir.name
    group = {
        "name": name,
        "bounds": None,
        "bins": {projection: defaultdict(float) for projection in PROJECTIONS},
        "pka_positions": set(),
        "n_total": 0,
        "n_nonempty": 0,
        "n_empty": 0,
        "n_skipped": 0,
        "n_defects": 0,
        "energies_keV": [],
        "skip_reasons": defaultdict(int),
    }
    for cascade in metadata.get("cascades", []):
        group["n_total"] += 1
        try:
            state_data = cascade.get("states", {}).get(state, {})
            if state_data.get("success") is not True:
                raise ValueError(f"{state} state is not marked successful")
            vacancy_positions, vacancy_bounds = read_lammps_dump(
                _output_path(dataset_dir, state_data, "vacancy"))
            sia_positions, sia_bounds = read_lammps_dump(
                _output_path(dataset_dir, state_data, "sia"))
            if not _same_bounds(vacancy_bounds, sia_bounds):
                raise ValueError("vacancy and SIA dumps have different box bounds")
            positions = vacancy_positions + sia_positions
            if not positions:
                group["n_empty"] += 1
                continue
            energy = float(cascade.get("pka_energy_eV")) / 1000.0
            if math.isfinite(energy):
                group["energies_keV"].append(energy)
            add_cascade(
                group, positions, vacancy_bounds,
                _xyz(cascade.get("pka_position_angstrom")), bin_width)
        except (OSError, TypeError, ValueError) as exc:
            group["n_skipped"] += 1
            group["skip_reasons"][str(exc)] += 1
    if group["energies_keV"]:
        group["median_energy_keV"] = statistics.median(group["energies_keV"])
    else:
        group["median_energy_keV"] = math.inf
    return group


def _density_array(group, projection, bin_width, np):
    first, second, _, _ = PROJECTIONS[projection]
    bounds = group["bounds"]
    bins = group["bins"][projection]
    first_min = min(math.floor(bounds[first][0] / bin_width),
                    min(index[0] for index in bins))
    first_max = max(math.ceil(bounds[first][1] / bin_width) - 1,
                    max(index[0] for index in bins))
    second_min = min(math.floor(bounds[second][0] / bin_width),
                     min(index[1] for index in bins))
    second_max = max(math.ceil(bounds[second][1] / bin_width) - 1,
                     max(index[1] for index in bins))
    values = np.zeros((second_max - second_min + 1,
                       first_max - first_min + 1))
    for (index_first, index_second), value in bins.items():
        values[index_second - second_min, index_first - first_min] = (
            value / group["n_nonempty"])
    extent = (first_min * bin_width, (first_max + 1) * bin_width,
              second_min * bin_width, (second_max + 1) * bin_width)
    return values, extent, first_min, second_min


def _mass_thresholds(values, np):
    ordered = np.sort(values[values > 0])[::-1]
    if not ordered.size:
        return []
    cumulative = np.cumsum(ordered)
    return [
        (fraction, ordered[min(
            np.searchsorted(cumulative, fraction * cumulative[-1]),
            ordered.size - 1)])
        for fraction in (0.50, 0.90, 0.99)
    ]


def create_projection_plot(groups, projection, output_dir, bin_width,
                           dpi, extension, contours, plt):
    import numpy as np
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    panels = []
    positive = []
    for group in groups:
        values, extent, first_min, second_min = _density_array(
            group, projection, bin_width, np)
        panels.append((group, values, extent, first_min, second_min))
        positive.extend(values[values > 0])
    maximum = max(positive)
    minimum = max(min(positive), maximum * 1e-4)
    norm = LogNorm(vmin=minimum, vmax=maximum)
    colormap = plt.get_cmap("magma").copy()
    colormap.set_bad(colormap(0))

    n_columns = min(3, len(panels))
    n_rows = math.ceil(len(panels) / n_columns)
    figure, axes = plt.subplots(
        n_rows, n_columns,
        figsize=(max(8, 4.8 * n_columns), max(6, 4.1 * n_rows)),
        squeeze=False, constrained_layout=True)
    first_axis, second_axis, first_label, second_label = PROJECTIONS[projection]
    images = []
    contour_styles = {0.50: "solid", 0.90: "dashed", 0.99: "dotted"}

    for panel_index, (axis, panel) in enumerate(zip(axes.flat, panels)):
        group, values, extent, first_min, second_min = panel
        image = axis.imshow(
            values, origin="lower", extent=extent, aspect="equal",
            cmap=colormap, norm=norm, interpolation="nearest")
        images.append(image)
        if contours:
            first_centers = (np.arange(values.shape[1]) + first_min + 0.5) * bin_width
            second_centers = (np.arange(values.shape[0]) + second_min + 0.5) * bin_width
            for fraction, threshold in _mass_thresholds(values, np):
                if values.min() < threshold < values.max():
                    axis.contour(
                        first_centers, second_centers, values,
                        levels=[threshold], colors="white",
                        linestyles=contour_styles[fraction], linewidths=0.8,
                        alpha=0.9)

        box = group["bounds"]
        axis.add_patch(Rectangle(
            (box[first_axis][0], box[second_axis][0]),
            box[first_axis][1] - box[first_axis][0],
            box[second_axis][1] - box[second_axis][0],
            fill=False, edgecolor="white", linewidth=1.4, zorder=5))
        if group["pka_positions"]:
            pka = np.asarray(sorted(group["pka_positions"]))
            axis.scatter(
                pka[:, first_axis], pka[:, second_axis], s=10,
                facecolors="none", edgecolors="cyan", linewidths=0.45,
                alpha=0.7, zorder=6)
            axis.scatter(
                [np.mean(pka[:, first_axis])], [np.mean(pka[:, second_axis])],
                marker="+", s=55, color="cyan", linewidths=1.2, zorder=7)

        first_span = box[first_axis][1] - box[first_axis][0]
        second_span = box[second_axis][1] - box[second_axis][0]
        axis.set_xlim(box[first_axis][0] - 0.02 * first_span,
                      box[first_axis][1] + 0.02 * first_span)
        axis.set_ylim(box[second_axis][0] - 0.02 * second_span,
                      box[second_axis][1] + 0.02 * second_span)
        axis.set_title(
            f"{group['name']} (n={group['n_nonempty']:,})", fontsize=10)
        row_index, column_index = divmod(panel_index, n_columns)
        if row_index == n_rows - 1:
            axis.set_xlabel(f"{first_label} (Angstrom)")
        if column_index == 0:
            axis.set_ylabel(f"{second_label} (Angstrom)")
        axis.grid(False)

    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)

    legend = [
        Patch(facecolor="none", edgecolor="white", label="MD box"),
        Line2D([0], [0], marker="o", color="cyan", markerfacecolor="none",
               linestyle="none", markersize=5, label="PKA sites"),
        Line2D([0], [0], marker="+", color="cyan", linestyle="none",
               markersize=7, label="Mean PKA site"),
    ]
    if contours:
        legend.extend(
            Line2D([0], [0], color="white", linestyle=contour_styles[fraction],
                   linewidth=1.1, label=f"{int(fraction * 100)}% mass")
            for fraction in (0.50, 0.90, 0.99))
    axes.flat[0].legend(
        handles=legend, loc="upper left", frameon=True, facecolor="0.15",
        edgecolor="0.7", labelcolor="white", fontsize=7)
    figure.suptitle(
        f"Defect density in original MD-box coordinates: {first_label}-{second_label}",
        fontsize=12)
    figure.colorbar(
        images[0], ax=[axis for axis in axes.flat if axis.get_visible()],
        shrink=0.78, pad=0.02,
        label="Mean within-cascade defect fraction per bin")
    figure.savefig(
        output_dir / f"defect_density_box_{projection}.{extension}", dpi=dpi)
    plt.close(figure)


def create_plots(groups, output_dir, bin_width, dpi, extension, contours=True):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required") from exc
    for projection in PROJECTIONS:
        create_projection_plot(
            groups, projection, output_dir, bin_width, dpi, extension,
            contours, plt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="dataset directories, metadata files, or their parent")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--state", choices=("minimized", "unminimized"),
                        default="minimized")
    parser.add_argument("--density-bin-width", type=float, default=5.0,
                        help="Cartesian density-bin width in Angstrom (default: 5)")
    parser.add_argument("--plot-format", choices=("png", "pdf", "svg"),
                        default="png")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--no-contours", action="store_true",
                        help="omit the 50/90/99%% density-mass contours")
    parser.add_argument("--strict", action="store_true",
                        help="return nonzero if any cascade is skipped")
    args = parser.parse_args(argv)

    try:
        if not math.isfinite(args.density_bin_width) or args.density_bin_width <= 0:
            raise ValueError("--density-bin-width must be positive")
        if args.dpi <= 0:
            raise ValueError("--dpi must be positive")
        dataset_dirs = discover_dataset_dirs(args.inputs)
        groups = [analyze_dataset(path, args.state, args.density_bin_width)
                  for path in dataset_dirs]
        groups = [group for group in groups if group["n_nonempty"]]
        groups.sort(key=lambda group: (group["median_energy_keV"], group["name"]))
        if not groups:
            raise ValueError("no non-empty successful cascades found")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        create_plots(
            groups, args.output_dir, args.density_bin_width, args.dpi,
            args.plot_format, not args.no_contours)
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"error: {exc}")
        return 2

    n_total = sum(group["n_total"] for group in groups)
    n_nonempty = sum(group["n_nonempty"] for group in groups)
    n_empty = sum(group["n_empty"] for group in groups)
    n_skipped = sum(group["n_skipped"] for group in groups)
    print(f"Analyzed {n_total:,} cascades from {len(groups)} datasets: "
          f"{n_nonempty:,} non-empty, {n_empty:,} empty, {n_skipped:,} skipped")
    for group in groups:
        if group["n_skipped"]:
            reasons = "; ".join(
                f"{count} x {reason}"
                for reason, count in sorted(group["skip_reasons"].items()))
            print(f"warning: {group['name']}: {reasons}")
    print(f"Wrote three projection plots to {args.output_dir}")
    return 1 if args.strict and n_skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())

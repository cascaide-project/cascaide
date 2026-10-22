#!/usr/bin/env python3
"""Summarize cascade-defect extents relative to the applied PKA direction."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

CASCADE_FIELDS = [
    "dataset_name", "cascade_id", "source_path", "state", "status", "reason",
    "pka_energy_eV", "pka_energy_keV", "n_vacancies", "n_sias", "n_defects",
    "forward_extent_angstrom", "backward_extent_angstrom",
    "transverse_extent_angstrom", "asymmetry_A", "elongation_E",
]
SUMMARY_FIELDS = [
    "dataset_name", "n_cascades", "n_valid", "n_skipped",
    "median_energy_keV", "median_asymmetry_A", "median_elongation_E",
    "p95_forward_extent_angstrom", "p95_backward_extent_angstrom",
    "p95_transverse_extent_angstrom",
]


def read_lammps_positions(path):
    """Read x/y/z positions from a single-frame LAMMPS dump."""
    positions, indices = [], None
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ITEM: ATOMS"):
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
                    positions.append(tuple(float(values[i]) for i in indices))
                except (IndexError, ValueError) as exc:
                    raise ValueError(f"invalid atom row: {line.rstrip()}") from exc
    if indices is None:
        raise ValueError("missing ITEM: ATOMS header")
    return positions


def project_defect_positions(positions, pka_position, pka_direction):
    """Project positions into longitudinal, signed transverse, and radial coordinates."""
    norm = math.sqrt(sum(float(value) ** 2 for value in pka_direction))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("PKA direction must be a finite, nonzero vector")
    direction = tuple(float(value) / norm for value in pka_direction)
    transverse_axis = (-direction[1], direction[0], 0.0)
    transverse_norm = math.sqrt(sum(value * value for value in transverse_axis))
    if transverse_norm < 1e-12:
        transverse_axis = (direction[2], 0.0, -direction[0])
        transverse_norm = math.sqrt(sum(value * value for value in transverse_axis))
    transverse_axis = tuple(value / transverse_norm for value in transverse_axis)
    projected = []
    for position in positions:
        displacement = tuple(float(position[i]) - float(pka_position[i]) for i in range(3))
        longitudinal = sum(displacement[i] * direction[i] for i in range(3))
        signed_transverse = sum(
            displacement[i] * transverse_axis[i] for i in range(3)
        )
        transverse_radius = math.sqrt(max(
            0.0, sum(value * value for value in displacement) - longitudinal * longitudinal
        ))
        projected.append((longitudinal, signed_transverse, transverse_radius))
    return projected


def calculate_extents_from_projected(projected):
    """Calculate F, B, T, A, and E from projected defect coordinates."""
    if not projected:
        raise ValueError("defect cloud is empty")
    forward = max(0.0, max(point[0] for point in projected))
    backward = max(0.0, -min(point[0] for point in projected))
    transverse_extent = max(point[2] for point in projected)
    longitudinal = forward + backward
    return {
        "forward_extent_angstrom": forward,
        "backward_extent_angstrom": backward,
        "transverse_extent_angstrom": transverse_extent,
        "asymmetry_A": (forward - backward) / longitudinal if longitudinal else math.nan,
        "elongation_E": longitudinal / (2 * transverse_extent) if transverse_extent else math.inf,
    }


def calculate_extents(positions, pka_position, pka_direction):
    """Calculate forward F, backward B, transverse T, asymmetry A, and elongation E."""
    return calculate_extents_from_projected(
        project_defect_positions(positions, pka_position, pka_direction)
    )


def add_density_cascade(density_data, dataset_name, projected, bin_width):
    """Add one cascade to a sparse, equal-cascade-weighted density histogram."""
    if bin_width <= 0:
        raise ValueError("density bin width must be positive")
    if not projected:
        raise ValueError("defect cloud is empty")
    group = density_data.setdefault(
        dataset_name, {"n_cascades": 0, "bins": defaultdict(float)}
    )
    group["n_cascades"] += 1
    point_weight = 1.0 / len(projected)
    for longitudinal, signed_transverse, _ in projected:
        index = (math.floor(longitudinal / bin_width),
                 math.floor(signed_transverse / bin_width))
        group["bins"][index] += point_weight


def _xyz(mapping, name):
    try:
        values = tuple(float(mapping[axis]) for axis in ("x", "y", "z"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} is unavailable or invalid") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{name} is unavailable or invalid")
    return values


def _output_path(dataset_dir, state_data, kind):
    keys = {"vacancy": ("vacancy_dump", "vacancies", "vac"),
            "sia": ("sia_dump", "sias", "sia")}[kind]
    outputs = state_data.get("output_files", {})
    if isinstance(outputs, list):
        suffix = "_vac.dump" if kind == "vacancy" else "_sia.dump"
        matches = [value for value in outputs if str(value).endswith(suffix)]
        if len(matches) == 1:
            path = Path(matches[0])
            return path if path.is_absolute() else dataset_dir / path
        raise ValueError(f"expected one {kind} dump in output_files")
    for key in keys:
        if outputs.get(key):
            path = Path(outputs[key])
            return path if path.is_absolute() else dataset_dir / path
    raise ValueError(f"{kind} dump is not recorded in output_files")


def analyze_cascade(dataset_dir, dataset_name, cascade, state,
                    density_data=None, density_bin_width=5.0):
    row = {field: "" for field in CASCADE_FIELDS}
    row.update(dataset_name=dataset_name, cascade_id=cascade.get("cascade_id", ""),
               source_path=cascade.get("source_path", ""), state=state, status="skipped")
    try:
        energy = float(cascade.get("pka_energy_eV"))
        if not math.isfinite(energy):
            raise ValueError
        row.update(pka_energy_eV=energy, pka_energy_keV=energy / 1000)
    except (TypeError, ValueError):
        row["reason"] = "PKA energy is unavailable or invalid"
        return row
    try:
        position = _xyz(cascade.get("pka_position_angstrom", {}), "PKA position")
        direction = _xyz(cascade.get("pka_direction_vector", {}), "PKA direction")
        state_data = cascade.get("states", {}).get(state, {})
        if state_data.get("success") is not True:
            raise ValueError(f"{state} state is not marked successful")
        vacancies = read_lammps_positions(_output_path(dataset_dir, state_data, "vacancy"))
        sias = read_lammps_positions(_output_path(dataset_dir, state_data, "sia"))
        projected = project_defect_positions(vacancies + sias, position, direction)
        row.update(calculate_extents_from_projected(projected))
        row.update(status="valid", reason="", n_vacancies=len(vacancies),
                   n_sias=len(sias), n_defects=len(vacancies) + len(sias))
        if density_data is not None:
            add_density_cascade(
                density_data, dataset_name, projected, density_bin_width
            )
    except (OSError, TypeError, ValueError) as exc:
        row["reason"] = str(exc)
    return row


def discover_dataset_dirs(inputs):
    found = {}
    for item in inputs:
        item = Path(item).resolve()
        if item.is_file() and item.name == "metadata.json":
            found[item.parent] = None
        elif (item / "metadata.json").is_file():
            found[item] = None
        elif item.is_dir():
            for metadata in sorted(item.glob("*/metadata.json")):
                found[metadata.parent] = None
        else:
            raise ValueError(f"not a metadata file or dataset path: {item}")
    if not found:
        raise ValueError("no metadata.json files found")
    return list(found)


def analyze_datasets(dataset_dirs, state, density_data=None, density_bin_width=5.0):
    rows = []
    for dataset_dir in dataset_dirs:
        with (dataset_dir / "metadata.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        name = metadata.get("dataset_name") or dataset_dir.name
        rows.extend(analyze_cascade(
                        dataset_dir, name, cascade, state,
                        density_data, density_bin_width)
                    for cascade in metadata.get("cascades", []))
    return rows


def percentile(values, probability):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return math.nan
    index = (len(ordered) - 1) * probability
    lower, upper = math.floor(index), math.ceil(index)
    return (ordered[lower] if lower == upper else
            ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower))


def summarize_by_dataset(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset_name"]].append(row)
    summaries = []
    for name, group in grouped.items():
        valid = [row for row in group if row["status"] == "valid"]
        finite_e = [row for row in valid if math.isfinite(float(row["elongation_E"]))]
        summaries.append({
            "dataset_name": name, "n_cascades": len(group), "n_valid": len(valid),
            "n_skipped": len(group) - len(valid),
            "median_energy_keV": statistics.median(row["pka_energy_keV"] for row in valid) if valid else math.nan,
            "median_asymmetry_A": statistics.median(row["asymmetry_A"] for row in valid) if valid else math.nan,
            "median_elongation_E": statistics.median(row["elongation_E"] for row in finite_e) if finite_e else math.nan,
            "p95_forward_extent_angstrom": percentile([row["forward_extent_angstrom"] for row in valid], .95),
            "p95_backward_extent_angstrom": percentile([row["backward_extent_angstrom"] for row in valid], .95),
            "p95_transverse_extent_angstrom": percentile([row["transverse_extent_angstrom"] for row in valid], .95),
        })
    return sorted(summaries, key=lambda row: (
        not math.isfinite(row["median_energy_keV"]),
        row["median_energy_keV"] if math.isfinite(row["median_energy_keV"]) else 0,
        row["dataset_name"],
    ))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_markdown(summaries):
    headings = ["Dataset", "N", "Valid", "Skipped", "Median energy (keV)",
                "Median A", "Median E", "p95 F (Ang.)", "p95 B (Ang.)", "p95 T (Ang.)"]
    lines = ["# Cascade shape summary", "",
             "Each cascade has equal weight; defect atoms are not pooled across cascades.", "",
             "| " + " | ".join(headings) + " |",
             "| " + " | ".join(["---"] * len(headings)) + " |"]
    for row in summaries:
        values = [row[key] for key in SUMMARY_FIELDS]
        lines.append("| " + " | ".join(
            f"{value:.4g}" if isinstance(value, float) and math.isfinite(value)
            else "NA" if isinstance(value, float) else str(value) for value in values
        ) + " |")
    return "\n".join(lines) + "\n"


def create_density_plot(rows, density_data, output_dir, dpi, extension,
                        bin_width, limit_quantile, plt):
    """Plot equal-cascade-weighted density in longitudinal/transverse coordinates."""
    import numpy as np
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    grouped_rows = defaultdict(list)
    for row in rows:
        if row["status"] == "valid" and row["dataset_name"] in density_data:
            grouped_rows[row["dataset_name"]].append(row)
    groups = sorted(grouped_rows.items(), key=lambda item: statistics.median(
        row["pka_energy_keV"] for row in item[1]))
    if not groups:
        return

    panels, positive_values = [], []
    for name, group_rows in groups:
        x_min = -percentile(
            [row["backward_extent_angstrom"] for row in group_rows],
            limit_quantile)
        x_max = percentile(
            [row["forward_extent_angstrom"] for row in group_rows],
            limit_quantile)
        y_max = percentile(
            [row["transverse_extent_angstrom"] for row in group_rows],
            limit_quantile)
        x_index_min = math.floor(x_min / bin_width)
        x_index_max = math.ceil(x_max / bin_width)
        y_index_min = math.floor(-y_max / bin_width)
        y_index_max = math.ceil(y_max / bin_width)
        values = np.zeros((
            y_index_max - y_index_min + 1,
            x_index_max - x_index_min + 1,
        ))
        density_group = density_data[name]
        for (x_index, y_index), value in density_group["bins"].items():
            if (x_index_min <= x_index <= x_index_max
                    and y_index_min <= y_index <= y_index_max):
                values[y_index - y_index_min, x_index - x_index_min] = (
                    value / density_group["n_cascades"]
                )
        positive_values.extend(values[values > 0])
        panels.append((
            name, density_group["n_cascades"], values,
            x_index_min, x_index_max, y_index_min, y_index_max,
        ))

    maximum = max(positive_values)
    minimum = max(min(positive_values), maximum * 1e-4)
    norm = LogNorm(vmin=minimum, vmax=maximum)
    colormap = plt.get_cmap("magma").copy()
    colormap.set_bad(colormap(0))
    n_columns = min(3, len(panels))
    n_rows = math.ceil(len(panels) / n_columns)
    figure, axes = plt.subplots(
        n_rows, n_columns,
        figsize=(max(7.5, 4.5 * n_columns + 1.0),
                 max(5.5, 3.5 * n_rows + 1.2)),
        squeeze=False)
    images = []
    contour_fractions = (0.50, 0.90, 0.99)
    contour_styles = {0.50: "solid", 0.90: "dashed", 0.99: "dotted"}

    for panel_index, (axis, panel) in enumerate(zip(axes.flat, panels)):
        (name, n_cascades, values, x_index_min, x_index_max,
         y_index_min, y_index_max) = panel
        extent = (
            x_index_min * bin_width, (x_index_max + 1) * bin_width,
            y_index_min * bin_width, (y_index_max + 1) * bin_width,
        )
        image = axis.imshow(
            values, origin="lower", extent=extent, aspect="equal",
            cmap=colormap, norm=norm, interpolation="nearest")
        images.append(image)

        nonzero = np.sort(values[values > 0])[::-1]
        cumulative = np.cumsum(nonzero)
        thresholds = []
        if cumulative.size and cumulative[-1] > 0:
            for fraction in contour_fractions:
                index = np.searchsorted(cumulative, fraction * cumulative[-1])
                threshold = nonzero[min(index, nonzero.size - 1)]
                thresholds.append((fraction, threshold))
        x_centers = (
            np.arange(x_index_min, x_index_max + 1) + 0.5
        ) * bin_width
        y_centers = (
            np.arange(y_index_min, y_index_max + 1) + 0.5
        ) * bin_width
        for fraction, threshold in thresholds:
            if values.min() < threshold < values.max():
                axis.contour(
                    x_centers, y_centers, values, levels=[threshold],
                    colors="white", linestyles=contour_styles[fraction],
                    linewidths=0.8, alpha=0.9)
        axis.axvline(0, color="cyan", linestyle="--", linewidth=0.8)
        axis.axhline(0, color="cyan", linestyle="--", linewidth=0.8)
        axis.set_title(f"{name} (n={n_cascades})")
        row_index, column_index = divmod(panel_index, n_columns)
        if row_index == n_rows - 1:
            axis.set_xlabel("Longitudinal s (Angstrom)")
        if column_index == 0:
            axis.set_ylabel("Signed transverse t (Angstrom)")
        axis.grid(False)

    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    legend_handles = [
        Line2D([0], [0], color="white", linestyle=contour_styles[fraction],
               linewidth=1.1, label=f"{int(fraction * 100)}% mass")
        for fraction in contour_fractions
    ]
    axes.flat[0].legend(
        handles=legend_handles, loc="upper left", frameon=True,
        facecolor="0.15", edgecolor="0.7", labelcolor="white", fontsize=7)
    figure.suptitle(
        "PKA-aligned defect distribution in (s, t)",
        fontsize=11, y=0.975)
    figure.text(
        0.5, 0.952,
        f"t is along z x u (x fallback); equal cascade weight; "
        f"{bin_width:g} Angstrom bins; {limit_quantile:g} F/B/T limits",
        ha="center", va="top", fontsize=9)
    figure.subplots_adjust(
        left=0.07, right=0.88, bottom=0.08, top=0.88,
        hspace=0.30, wspace=0.23)
    colorbar_axis = figure.add_axes([0.91, 0.20, 0.015, 0.60])
    figure.colorbar(
        images[0], cax=colorbar_axis,
        label="Mean within-cascade defect fraction per bin")
    figure.savefig(
        output_dir / f"defect_density_longitudinal_transverse.{extension}",
        dpi=dpi)
    plt.close(figure)


def create_plots(rows, density_data, output_dir, dpi, extension,
                 density_bin_width, density_limit_quantile):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required unless --no-plots is used") from exc
    grouped = defaultdict(list)
    for row in rows:
        if row["status"] == "valid" and math.isfinite(float(row["elongation_E"])):
            grouped[row["dataset_name"]].append(row)
    groups = sorted(grouped.items(), key=lambda item: statistics.median(
        row["pka_energy_keV"] for row in item[1]))

    def scatter(filename, xkey, ykey, xlabel, ylabel, reference):
        figure, axis = plt.subplots(figsize=(7.2, 5.2))
        for name, group in groups:
            axis.scatter([row[xkey] for row in group], [row[ykey] for row in group],
                         s=15, alpha=.55, label=name)
        axis.axhline(reference, color="0.35", linestyle="--", linewidth=1)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=.2)
        if groups:
            axis.legend(title="Dataset", fontsize="small", frameon=False)
        figure.tight_layout()
        figure.savefig(output_dir / f"{filename}.{extension}", dpi=dpi)
        plt.close(figure)

    scatter("asymmetry_vs_energy", "pka_energy_keV", "asymmetry_A",
            "PKA energy (keV)", "Asymmetry A", 0)
    scatter("elongation_vs_energy", "pka_energy_keV", "elongation_E",
            "PKA energy (keV)", "Elongation E", 1)
    scatter("asymmetry_vs_elongation", "elongation_E", "asymmetry_A",
            "Elongation E", "Asymmetry A", 0)
    create_density_plot(
        rows, density_data, output_dir, dpi, extension,
        density_bin_width, density_limit_quantile, plt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--state", choices=("minimized", "unminimized"), default="minimized")
    parser.add_argument("--plot-format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--density-bin-width", type=float, default=5.0,
        help="longitudinal/transverse density-bin width in Angstrom (default: 5)")
    parser.add_argument(
        "--density-limit-quantile", type=float, default=0.99,
        help="per-band F/B/T quantile used for density-panel limits (default: 0.99)")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="return nonzero if any cascade is skipped")
    args = parser.parse_args(argv)
    try:
        if args.density_bin_width <= 0:
            raise ValueError("--density-bin-width must be positive")
        if not 0 < args.density_limit_quantile <= 1:
            raise ValueError("--density-limit-quantile must be in (0, 1]")
        dataset_dirs = discover_dataset_dirs(args.inputs)
        density_data = {}
        rows = analyze_datasets(
            dataset_dirs, args.state,
            None if args.no_plots else density_data,
            args.density_bin_width)
        summaries = summarize_by_dataset(rows)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_dir / "cascade_shape_metrics.csv", rows, CASCADE_FIELDS)
        write_csv(args.output_dir / "energy_band_summary.csv", summaries, SUMMARY_FIELDS)
        (args.output_dir / "energy_band_summary.md").write_text(
            render_markdown(summaries), encoding="utf-8")
        if not args.no_plots:
            create_plots(
                rows, density_data, args.output_dir, args.dpi, args.plot_format,
                args.density_bin_width, args.density_limit_quantile)
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"error: {exc}")
        return 2
    skipped = sum(row["status"] != "valid" for row in rows)
    print(f"Analyzed {len(rows)} cascades from {len(dataset_dirs)} datasets: "
          f"{len(rows) - skipped} valid, {skipped} skipped")
    print(f"Wrote results to {args.output_dir}")
    return 1 if args.strict and skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())

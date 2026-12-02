"""Compare Hermitian digital nets with unscrambled PyTorch Sobol on matched prefixes.

All histograms, anchored boxes and both quadratures use every point of the indicated prefix.
The centered discrepancy is the exact finite-sample SciPy CD up to --cd-limit
(19,683 by default in full mode). Larger prefixes retain a blank CD field. Grid bins are left-closed
and right-open, assigned by integer arithmetic on each generator's lattice.
"""

import argparse
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.stats import qmc
import torch


CASES = ((2, 4, 5), (3, 25, 6))
GRID_SIZES = (8, 9)
RESULT_DIR = Path.cwd() / "comparison_results"


def prefix_sizes(r, quick):
    if r == 2:
        return [2**k for k in range(4, 11)]
    # Powers of three reproduce the archive. 1024, 2048 and 2^19 are binary controls.
    archive = {3**k for k in range(2, 13)}
    return sorted(n for n in archive | {1024, 2048, 2**19} if not quick or n <= 2048)


def lattice_numerators(points, denominator):
    scaled = points * denominator
    digits = np.rint(scaled).astype(np.int64)
    if np.max(np.abs(scaled - digits)) > 1e-6 or np.min(digits) < 0 or np.max(digits) >= denominator:
        raise ArithmeticError("coordinates do not lie on the announced rational lattice in [0,1)")
    return digits


class Histograms:
    def __init__(self, dimensions):
        self.pairs = list(combinations(range(dimensions), 2))
        self.counts = {
            b: (np.zeros((dimensions, b), dtype=np.int64),
                np.zeros((len(self.pairs), b*b), dtype=np.int64)) for b in GRID_SIZES
        }

    def add(self, digits, denominator):
        for b, (one, two) in self.counts.items():
            bins = np.ascontiguousarray((digits * b // denominator).T)
            for i, index in enumerate(bins):
                one[i] += np.bincount(index, minlength=b)
            for k, (i, j) in enumerate(self.pairs):
                two[k] += np.bincount(b*bins[i] + bins[j], minlength=b*b)

    def rows(self, n):
        for b, (one, two) in self.counts.items():
            for d, counts in ((1, one), (2, two)):
                assert np.all(counts.sum(axis=1) == n)
                expected = n / b**d
                delta = counts - expected
                yield {
                    "bins_per_axis": b, "projection_dimension": d, "projections": len(counts),
                    "expected_count_per_cell": expected, "min_count": counts.min(),
                    "max_count": counts.max(), "empty_cells": int(np.count_nonzero(counts == 0)),
                    "cells_evaluated": counts.size, "max_abs_count_error": np.abs(delta).max(),
                    "rms_count_error": np.sqrt(np.mean(delta**2)),
                    "max_abs_cell_mass_error": np.abs(delta).max() / n,
                }


class StarBoxes:
    """Full-dimensional star-discrepancy lower bound from 27 fixed anchored boxes."""

    def __init__(self, dimensions, denominator):
        sides = [[k] * dimensions for k in (51, 61, 71, 79, 83, 87, 89, 90, 93, 95, 96, 97, 98, 99, 100)]
        for offset in range(4):
            for base, spread in ((67, 17), (82, 17), (90, 11)):
                sides.append([base + (7*i + offset*3) % spread for i in range(dimensions)])
        numerators = np.array(sides, dtype=np.int64)
        assert len(np.unique(numerators, axis=0)) == len(sides)
        self.cutoffs = (numerators * denominator + 100) // 101
        self.volumes = np.prod(numerators / 101, axis=1)
        self.hits = np.zeros(len(sides), dtype=np.int64)

    def add(self, digits):
        maximum = np.max(digits, axis=1)
        for k, upper in enumerate(self.cutoffs):
            if k < 15:
                self.hits[k] += np.count_nonzero(maximum < upper[0])
            else:
                self.hits[k] += np.count_nonzero(np.all(digits < upper, axis=1))

    def result(self, n):
        errors = np.abs(self.hits / n - self.volumes)
        worst = np.argmax(errors)
        return {
            "star_box_lower_bound": errors[worst], "star_boxes_tested": len(errors),
            "worst_box_index": worst, "worst_box_count": self.hits[worst],
            "worst_box_volume": self.volumes[worst],
        }


def row_fingerprints(digits):
    # Distinct hashes prove distinct rows, even though the hash itself is not injective.
    value = np.full(len(digits), 14695981039346656037, dtype=np.uint64)
    for axis in digits.T:
        value ^= axis.astype(np.uint64)
        value *= np.uint64(1099511628211)
        value ^= value >> np.uint64(32)
    return value


def evaluate(r, s, m, method, sizes, chunk, cd_limit):
    q, total = r*r, r**(2*m)
    t0 = perf_counter()
    if method == "nx":
        from niederreiter_xing import hermitian_net
        generator = hermitian_net(r, s, m, backend="torch")
        denominator = total

        def draw(start, count):
            return generator.points(start=start, count=count, dtype="float64")
    else:
        generator = torch.quasirandom.SobolEngine(dimension=s, scramble=False)
        denominator = 2**generator.MAXBIT

        def draw(start, count):
            return generator.draw(count, dtype=torch.float64)

    init_wall = perf_counter() - t0
    hist = Histograms(s)
    boxes = StarBoxes(s, denominator)
    hashes = np.empty(sizes[-1], dtype=np.uint64)
    cd_points = np.empty((min(cd_limit, sizes[-1]), s), dtype=np.float64)
    small_set = set()
    checksum = sha256()
    smooth_sum, triangle_sum, origins, read, draw_wall = 0.0, 0, 0, 0, 0.0
    metrics, occupancy = [], []
    for n in sizes:
        while read < n:
            count = min(n - read, chunk)
            start = perf_counter()
            points = draw(read, count).detach().cpu().contiguous().numpy()
            draw_wall += perf_counter() - start
            assert points.shape == (count, s) and points.dtype == np.float64
            digits = lattice_numerators(points, denominator)
            if read < len(cd_points):
                keep = min(count, len(cd_points) - read)
                cd_points[read:read+keep] = points[:keep]
            hashes[read:read+count] = row_fingerprints(digits)
            origins += int(np.count_nonzero(~digits.any(axis=1)))
            if r == 2:
                # Common exact denominator for the two 4D point sets.
                factor = 2**30 // denominator
                small_set.update(map(tuple, digits * factor))
            checksum.update(np.asarray(digits, dtype="<i8").tobytes())
            hist.add(digits, denominator)
            boxes.add(digits)
            smooth_sum += np.sum(np.exp(points.mean(axis=1)), dtype=np.float64)
            triangle_sum += np.count_nonzero(digits[:, 0] + digits[:, 1] < denominator)
            read += count
        base = {"q": q, "s": s, "m": m, "generator": method, "n": n}
        exact = (s*np.expm1(1.0/s))**s
        smooth, triangle = smooth_sum / n, triangle_sum / n
        cd = qmc.discrepancy(cd_points[:n], method="CD", workers=1) if n <= cd_limit else None
        metrics.append({
            **base, "centered_discrepancy": cd, "cd_n": n if cd is not None else None,
            "cd_status": "exact" if cd is not None else "above-limit", "cd_limit": cd_limit,
            **boxes.result(n),
            "exp_mean_integral": smooth, "exp_mean_exact": exact, "exp_mean_abs_error": abs(smooth-exact),
            "triangle_integral": triangle, "triangle_exact": 0.5, "triangle_abs_error": abs(triangle-0.5),
        })
        occupancy.extend({**base, **row} for row in hist.rows(n))
    distinct = len(np.unique(hashes))
    assert distinct == read, "duplicate rows or coincident 64-bit fingerprints"
    assert origins == 1
    metadata = {
        "q": q, "s": s, "m": m, "generator": method, "n": read,
        "lattice_denominator": denominator, "distinct_rows": distinct, "origins": origins,
        "numerators_sha256": checksum.hexdigest(), "construction_wall_s": init_wall,
        "draw_wall_s": draw_wall, "draw_chunk": chunk, "torch_threads": torch.get_num_threads(),
        "nx_modulus": str(generator.field.modulus) if method == "nx" else None,
        "digit_convention": "polynomial basis" if method == "nx" else "binary, unscrambled",
        "torch_version": torch.__version__, "numpy_version": np.__version__, "scipy_version": scipy.__version__,
    }
    return metrics, occupancy, metadata, small_set


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def same_grid_control(r, s, m, chunk=4096):
    """Measure floor(q**m * Sobol) on the NX lattice and compare the two sets exactly."""
    from niederreiter_xing import hermitian_net

    q, n = r*r, r**(2*m)
    nx = hermitian_net(r, s, m, backend="torch")
    sobol = torch.quasirandom.SobolEngine(dimension=s, scramble=False)
    denominator = 2**sobol.MAXBIT

    def draw_quantized(count):
        source = lattice_numerators(sobol.draw(count, dtype=torch.float64).numpy(), denominator)
        return source, source * n // denominator

    old_hashes, new_hashes = np.empty(n, dtype=np.uint64), np.empty(n, dtype=np.uint64)
    cd_points = np.empty((n, s), dtype=np.float64) if r == 2 else None
    origins, unchanged, triangle_sum, smooth_sum = 0, 0, 0, 0.0
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        source, gridded = draw_quantized(stop - start)
        old_hashes[start:stop] = row_fingerprints(nx.numerators(start, stop-start).cpu().numpy())
        new_hashes[start:stop] = row_fingerprints(gridded)
        origins += int(np.count_nonzero(~gridded.any(axis=1)))
        unchanged += int(np.count_nonzero(np.all(gridded * denominator == source * n, axis=1)))
        triangle_sum += np.count_nonzero(gridded[:, 0] + gridded[:, 1] < n)
        points = gridded / n
        smooth_sum += np.sum(np.exp(points.mean(axis=1)), dtype=np.float64)
        if cd_points is not None:
            cd_points[start:stop] = points
    assert len(np.unique(old_hashes)) == n and len(np.unique(new_hashes)) == n

    # Distinct hashes exclude a match. Compare all candidate matches on exact numerators.
    _, nx_idx, sobol_idx = np.intersect1d(old_hashes, new_hashes, assume_unique=True, return_indices=True)
    shared, cursor = 0, 0
    sobol.reset()
    for j in np.argsort(sobol_idx):
        ix = int(sobol_idx[j])
        if ix > cursor:
            sobol.fast_forward(ix - cursor)
        gridrow = draw_quantized(1)[1]
        nxrow = nx.numerators(int(nx_idx[j]), 1).cpu().numpy()
        shared += int(np.array_equal(gridrow, nxrow))
        cursor = ix + 1
    assert origins == 1 and 1 <= shared < n
    smooth, triangle = smooth_sum / n, triangle_sum / n
    exact = (s*np.expm1(1.0/s))**s
    cd = qmc.discrepancy(cd_points, method="CD", workers=1) if cd_points is not None else None
    return {
        "q": q, "s": s, "m": m, "generator": "sobol-same-grid", "n": n,
        "source_denominator": denominator, "grid_denominator": n, "distinct_rows": n,
        "origins": origins, "unchanged_sobol_rows": unchanged, "distinct_points_common_with_nx": shared,
        "centered_discrepancy": cd, "cd_n": n if cd is not None else None,
        "cd_status": "exact" if cd is not None else "not-computed",
        "exp_mean_integral": smooth, "exp_mean_exact": exact, "exp_mean_abs_error": abs(smooth-exact),
        "triangle_integral": triangle, "triangle_exact": 0.5, "triangle_abs_error": abs(triangle-0.5),
    }


def _monte_carlo_plot(s, sizes, cd_sizes):
    """Reproduce the archive's uniform NumPy RandomState(42) reference."""
    rng = np.random.RandomState(42)
    denominator = 2**53
    boxes = StarBoxes(s, denominator)
    head = np.empty((max(cd_sizes), s))
    rows, read = [], 0
    for n in sizes:
        while read < n:
            count = min(n - read, 4096)
            points = rng.random_sample((count, s))
            if read < len(head):
                keep = min(count, len(head) - read)
                head[read:read+keep] = points[:keep]
            boxes.add(lattice_numerators(points, denominator))
            read += count
        cd = qmc.discrepancy(head[:n], method="CD", workers=1) if n in cd_sizes else None
        rows.append({"n": n, "centered_discrepancy": cd, **boxes.result(n)})
    return rows


def plot_comparison(r, *, output=None):
    """Write a PNG for r=2 or 3 and return its Path. Recompute missing CSV input in memory."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    if r not in (2, 3):
        raise ValueError("the archive comparison uses Hermitian curves with r=2 or r=3")
    _, s, m = next(case for case in CASES if case[0] == r)
    sizes = prefix_sizes(r, False)
    cd_sizes = {n for n in sizes if n <= 19683}
    path = RESULT_DIR / "nx_sobol_metrics.csv"
    records = []
    if path.exists():
        with path.open(newline="") as stream:
            records = [row for row in csv.DictReader(stream) if int(row["q"]) == r*r]
    data = {}
    for method in ("nx", "sobol"):
        rows = sorted((row for row in records if row["generator"] == method), key=lambda row: int(row["n"]))
        present = {int(row["n"]) for row in rows if row["centered_discrepancy"]}
        if [int(row["n"]) for row in rows] != sizes or not cd_sizes.issubset(present):
            rows, _, _, _ = evaluate(r, s, m, method, sizes, 4096, max(cd_sizes))
        data[method] = rows
    data["mc"] = _monte_carlo_plot(s, sizes, cd_sizes)

    figure = Figure(figsize=(11.2, 4.9), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.085, right=0.98, bottom=0.14, top=0.73, wspace=0.24)
    styles = (
        ("nx", "Нидеррайтер — Син", "#006b65", "o", "-"),
        ("sobol", "Соболь (PyTorch)", "#ad4c00", "s", "-"),
        ("mc", "Монте-Карло (seed 42)", "#687582", "^", ":"),
    )
    panels = (
        ("centered_discrepancy", "Точное центрированное расхождение", "CD", cd_sizes),
        ("star_box_lower_bound", "Нижняя оценка звёздного расхождения", "Отклонение по 27 параллелепипедам", set(sizes)),
    )
    for ax, (metric, title, ylabel, eligible) in zip(axes, panels):
        for key, label, color, marker, line in styles:
            selected = [row for row in data[key] if int(row["n"]) in eligible]
            ax.loglog([int(row["n"]) for row in selected], [float(row[metric]) for row in selected],
                      color=color, label=label, linestyle=line, marker=marker, markersize=4, linewidth=1.6)
        ticks = [16, 64, 256, 1024] if r == 2 else [9, 81, 729, 6561, max(eligible)]
        if r == 3 and max(eligible) > 19683:
            ticks.insert(-1, 59049)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", which="major", color="#dce2e5", linewidth=0.7)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Число точек")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    total = format(sizes[-1], ",d").replace(",", " ")
    figure.suptitle(f"Сравнение в {s} измерениях · GF({r*r}) · N = {total}", x=0.055,
                    y=0.98, ha="left", fontsize=17, fontweight="semibold")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 0.91),
                  ncol=3, frameon=False, handlelength=2.2, fontsize=10)
    output = Path(output) if output is not None else RESULT_DIR / f"nx_sobol_{s}d.png"
    output.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(output, dpi=160)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="limit the 25D case to 2048 points")
    mode.add_argument("--full", action="store_true", help="run both complete nets (default)")
    mode.add_argument("--same-grid", action="store_true", help="compare full Sobol sets rounded down to the NX output grids")
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cd-limit", type=int, help="largest N for exact quadratic-time SciPy CD (default: 19683 full, 2048 quick; use 531441 for all points)")
    args = parser.parse_args()
    if args.chunk < 1 or args.threads < 1:
        parser.error("--chunk and --threads must be positive")
    cd_limit = args.cd_limit if args.cd_limit is not None else (2048 if args.quick else 19683)
    if cd_limit < 0:
        parser.error("--cd-limit must be nonnegative")
    torch.set_num_threads(args.threads)
    if args.same_grid:
        rows = [same_grid_control(r, s, m, args.chunk) for r, s, m in CASES]
        args.output_dir.mkdir(exist_ok=True, parents=True)
        output = args.output_dir / "nx_sobol_same_grid.csv"
        write_rows(output, rows)
        print(output)
        return
    metrics, occupancy, metadata = [], [], []
    for r, s, m in CASES:
        sets, pair = [], []
        sizes = prefix_sizes(r, args.quick)
        for method in ("nx", "sobol"):
            result, bins, record, small = evaluate(r, s, m, method, sizes, args.chunk, cd_limit)
            metrics.extend(result)
            occupancy.extend(bins)
            pair.append(record)
            sets.append(small)
            final = result[-1]
            measured_cd = next((row for row in reversed(result) if row["cd_n"] is not None), None)
            cd_label = "CD skipped" if measured_cd is None else f"CD({measured_cd['cd_n']})={measured_cd['centered_discrepancy']:.8g}"
            print(f"q={r*r}, {method}, N={record['distinct_rows']}: "
                  f"{cd_label}, "
                  f"full-prefix box lower bound={final['star_box_lower_bound']:.6g}, "
                  f"exp integral error={final['exp_mean_abs_error']:.6g}", flush=True)
        if r == 2:
            shared = len(sets[0] & sets[1])
        else:
            # 9^6 and 2^30 are coprime. Only zero belongs to both lattices in [0,1).
            assert np.gcd(pair[0]["lattice_denominator"], pair[1]["lattice_denominator"]) == 1
            shared = 1
        assert shared < sizes[-1]
        metadata.extend({**record, "distinct_points_common_to_both": shared} for record in pair)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    suffix = "_quick" if args.quick else ""
    for name, rows in (("metrics", metrics), ("occupancy", occupancy), ("generators", metadata)):
        write_rows(args.output_dir / f"nx_sobol_{name}{suffix}.csv", rows)


if __name__ == "__main__":
    main()

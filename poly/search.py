"""Sweep integer-polynomial fitting parameters and write benchmark results.

Run from the repository root::

    python3 poly/search.py

The default sweep covers input widths 8..10, coefficient widths 10..20,
degrees 10..15, and constraint batch sizes 64, 128, and 256. Each row in the
CSV is independent, so an interrupted sweep still leaves the completed
configurations available for inspection.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

if __package__:  # Supports direct script execution and ``python -m poly.search``.
    from .fit_poly import fit_integer_polynomial
    from .helper import iter_segments
    from .oracle import sample_function
else:
    from fit_poly import fit_integer_polynomial
    from helper import iter_segments
    from oracle import sample_function


DEFAULT_INPUT_BITS = range(8, 10)
DEFAULT_COEFFICIENT_BITS = range(10, 21)
DEFAULT_DEGREES = range(10, 16)
DEFAULT_CONSTRAINT_BATCH_SIZES = (32, 64, 128)


@dataclass
class FitMetrics:
    polynomial_count: int
    split_count: int
    total_fit_iterations: int
    average_fit_iterations: float
    initial_constraint_count: int
    counterexample_constraint_count: int
    total_active_constraint_count: int
    smallest_segment_samples: int
    largest_segment_samples: int
    minimum_shift: int
    maximum_shift: int
    largest_coefficient_bits: int


def make_samples(input_bits: int) -> list[tuple[int, int, int]]:
    """Generate quantized sine samples without plotting during the sweep."""
    return sample_function(math.sin, range(1 << input_bits))


def collect_metrics(polynomial: object) -> FitMetrics:
    segments = list(iter_segments(polynomial))
    sample_counts = [segment.end - segment.start + 1 for segment in segments]
    shifts = [segment.shift for segment in segments]
    coefficient_bits = [
        abs(coefficient).bit_length()
        for segment in segments
        for coefficient in segment.coefficients
    ]
    initial_count = sum(len(segment.initial_samples) for segment in segments)
    counterexample_count = sum(len(segment.violation_samples) for segment in segments)
    total_iterations = sum(segment.fit_iterations for segment in segments)
    return FitMetrics(
        polynomial_count=len(segments),
        split_count=len(segments) - 1,
        total_fit_iterations=total_iterations,
        average_fit_iterations=total_iterations / len(segments),
        initial_constraint_count=initial_count,
        counterexample_constraint_count=counterexample_count,
        total_active_constraint_count=initial_count + counterexample_count,
        smallest_segment_samples=min(sample_counts),
        largest_segment_samples=max(sample_counts),
        minimum_shift=min(shifts),
        maximum_shift=max(shifts),
        largest_coefficient_bits=max(coefficient_bits, default=0),
    )


def parse_values(raw: str, name: str) -> list[int]:
    """Parse comma-separated integers and inclusive integer ranges (e.g. 8-10)."""
    values: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if "-" in part:
            start_text, end_text = part.split("-", maxsplit=1)
            start, end = int(start_text), int(end_text)
            if start > end:
                raise ValueError(f"{name} range must be ascending: {part!r}")
            values.update(range(start, end + 1))
        else:
            values.add(int(part))
    if not values or min(values) < 0:
        raise ValueError(f"{name} must contain nonnegative integers")
    return sorted(values)


def run_sweep(
    input_bits_values: Iterable[int],
    coefficient_bits_values: Iterable[int],
    degrees: Iterable[int],
    constraint_batch_sizes: Iterable[int],
    output_path: Path,
    time_limit: float,
) -> None:
    """Run all configurations, appending one flushed CSV row per result."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "input_bits",
        "coefficient_bits",
        "degree",
        "constraint_batch_size",
        "sample_count",
        "time_limit_seconds",
        "wall_time_seconds",
        "cpu_time_seconds",
        "status",
        "error",
        *FitMetrics.__annotations__.keys(),
    ]
    combinations = [
        (input_bits, coefficient_bits, degree, constraint_batch_size)
        for input_bits in input_bits_values
        for coefficient_bits in coefficient_bits_values
        for degree in degrees
        for constraint_batch_size in constraint_batch_sizes
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for number, (
            input_bits,
            coefficient_bits,
            degree,
            constraint_batch_size,
        ) in enumerate(combinations, 1):
            samples = make_samples(input_bits)
            row = {
                "input_bits": input_bits,
                "coefficient_bits": coefficient_bits,
                "degree": degree,
                "constraint_batch_size": constraint_batch_size,
                "sample_count": len(samples),
                "time_limit_seconds": time_limit,
            }
            print(
                f"[{number}/{len(combinations)}] input_bits={input_bits}, "
                f"coefficient_bits={coefficient_bits}, degree={degree}, "
                f"constraint_batch_size={constraint_batch_size}",
                flush=True,
            )
            start_wall = time.perf_counter()
            start_cpu = time.process_time()
            try:
                # The fitter logs every intermediate candidate.  Discard that
                # diagnostic output so a full sweep remains readable and does
                # not spend measurable time writing thousands of lines.
                with open(os.devnull, "w", encoding="utf-8") as null_output:
                    with contextlib.redirect_stdout(null_output):
                        polynomial = fit_integer_polynomial(
                            samples,
                            degree,
                            coefficient_bits=coefficient_bits,
                            time_limit=time_limit,
                            constraint_batch_size=constraint_batch_size,
                        )
                row.update(asdict(collect_metrics(polynomial)))
                row["status"] = "success"
                row["error"] = ""
            except Exception as error:  # Preserve failed points and continue the sweep.
                row["status"] = "error"
                row["error"] = f"{type(error).__name__}: {error}"
            finally:
                row["wall_time_seconds"] = f"{time.perf_counter() - start_wall:.6f}"
                row["cpu_time_seconds"] = f"{time.process_time() - start_cpu:.6f}"
                writer.writerow(row)
                csv_file.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-bits",
        default=f"{DEFAULT_INPUT_BITS.start}-{DEFAULT_INPUT_BITS.stop - 1}",
    )
    parser.add_argument(
        "--coefficient-bits",
        default=(
            f"{DEFAULT_COEFFICIENT_BITS.start}-{DEFAULT_COEFFICIENT_BITS.stop - 1}"
        ),
    )
    parser.add_argument(
        "--degrees",
        default=f"{DEFAULT_DEGREES.start}-{DEFAULT_DEGREES.stop - 1}",
    )
    parser.add_argument("--time-limit", type=float, default=30.0,
                        help="SCIP time limit per fitted segment, in seconds")
    parser.add_argument(
        "--constraint-batch-sizes",
        default=",".join(map(str, DEFAULT_CONSTRAINT_BATCH_SIZES)),
        help="comma-separated integers and inclusive ranges (default: 64,128,256)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "search.csv",
    )
    args = parser.parse_args(argv)
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive")
    try:
        constraint_batch_sizes = parse_values(
            args.constraint_batch_sizes, "constraint batch sizes"
        )
        if min(constraint_batch_sizes) <= 0:
            raise ValueError("constraint batch sizes must be positive")
        run_sweep(
            parse_values(args.input_bits, "input bits"),
            parse_values(args.coefficient_bits, "coefficient bits"),
            parse_values(args.degrees, "degrees"),
            constraint_batch_sizes,
            args.output,
            args.time_limit,
        )
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())

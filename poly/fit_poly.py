"""SCIP polynomial fitting, counterexample refinement, and range splitting."""

from pyscipopt import Model, quicksum
from heapq import nlargest
from math import log1p
from random import Random
import time

if __package__:
    from .eval_poly import evaluate_integer_polynomial
    from .helper import (
        PiecewisePolynomial, PolynomialSegment, _signed_bounds,
        iter_segments, minimum_shift,
    )
else:
    from eval_poly import evaluate_integer_polynomial
    from helper import (
        PiecewisePolynomial, PolynomialSegment, _signed_bounds,
        iter_segments, minimum_shift,
    )


def _weighted_sample_indices(weights, batch_size, rng):
    """Sample without replacement using log(u) / weight as a stable random key."""
    if len(weights) <= batch_size:
        return set(range(len(weights)))
    return set(nlargest(
        batch_size, range(len(weights)),
        key=lambda index: log1p(-rng.random()) / weights[index],
    ))


def _fit_integer_polynomial_single(
    samples,
    degree,
    coefficient_bits=8,
    time_limit=30,
    *,
    feastol=1e-7,
    margin_factor=100,
    epsilon=1e-15,
    constraint_batch_size=128,
    refinement_budget=10,
    sumepsilon=1e-12,
    io_bits=64,
    intermediate_bits=128,
    timings=None,
):
    """
    Fit integer coefficients for a final-right-shift polynomial.

    Each sample is ``(x, lower, upper)``. SCIP searches integer multipliers
    ``m[j]``; the returned coefficient is ``c[j] = m[j] * steps[j]``.
    """
    samples = list(samples)
    intermediate_bounds = _signed_bounds(intermediate_bits, "intermediate_bits")
    io_bounds = _signed_bounds(io_bits, "io_bits")
    
    # Initial checks
    if not samples:
        raise ValueError("samples must not be empty")
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    for name, value in (("constraint_batch_size", constraint_batch_size),
                        ("refinement_budget", refinement_budget)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if io_bounds is not None:
        for x, lower, upper in samples:
            if not io_bounds[0] <= lower <= upper <= io_bounds[1]:
                raise ValueError(
                    f"Output interval [{lower}, {upper}] at x={x} must lie "
                    f"within signed {io_bits}-bit bounds {io_bounds}"
                )
    
    input_bits = max((abs(x).bit_length() for x, _, _ in samples), default=0)
    shift = minimum_shift(degree, input_bits, coefficient_bits)

    # Internal solver precision
    margin = margin_factor * feastol
    if feastol <= 0 or epsilon <= 0 or sumepsilon <= 0:
        raise ValueError("SCIP tolerances must be positive")
    if margin <= feastol:
        raise ValueError("margin_factor must make margin larger than feastol")

    if intermediate_bits is not None:
        integer_min, integer_max = intermediate_bounds
        if shift >= intermediate_bits:
            raise RuntimeError(f"Shift {shift} exceeds the native shift limit")
        for x, lower, upper in samples:
            if not integer_min <= x <= integer_max:
                raise RuntimeError(f"Input {x} exceeds signed {intermediate_bits} bits")
            if upper < (integer_min >> shift) or lower > (integer_max >> shift):
                raise RuntimeError(
                    f"Output interval [{lower}, {upper}] cannot be reached "
                    f"with a signed {intermediate_bits}-bit numerator and shift {shift}"
                )

    step_powers = [shift - j * input_bits - coefficient_bits
                   for j in range(degree + 1)]
    coefficient_steps = [1 << power for power in step_powers]
    constraint_scale = 2.0 ** coefficient_bits

    def make_solver():
        solver = Model("integer_polynomial")
        solver.hideOutput()
        solver.setRealParam("limits/time", time_limit)
        solver.setIntParam("parallel/maxnthreads", 1)
        # The shift-and-propagate heuristic can fail on explicitly free integer
        # variables by attempting to set one of their bounds to infinity.
        solver.setIntParam("heuristics/shiftandpropagate/freq", -1)
        solver.setRealParam("numerics/feastol", feastol)
        solver.setRealParam("numerics/epsilon", epsilon)
        solver.setRealParam("numerics/sumepsilon", sumepsilon)

        # Bound stored coefficients as well as the evaluation intermediates below.
        multipliers = [
            solver.addVar(
                f"m{j}", vtype="INTEGER",
                lb=None if intermediate_bits is None else -((-integer_min) // step),
                ub=None if intermediate_bits is None else integer_max // step,
            )
            for j, step in enumerate(coefficient_steps)
        ]

        return solver, multipliers

    # Print statements
    search_terms = [
        f"m_{j} * 2**({-j * input_bits}) * x**{j}"
        for j in range(degree + 1)
    ]
    print(f"Constraint polynomial (scaled by 2**{coefficient_bits}):")
    print(" + ".join(search_terms))
    print(
        "Sample interval bounds and margins are scaled by "
        f"2**{coefficient_bits}."
    )
    coefficient_map = [
        f"c_{j} = m_{j} * 2**{step_powers[j]}"
        for j in range(degree + 1)
    ]
    print("Integer coefficient mapping:")
    print(", ".join(coefficient_map))

    
    def add_sample_constraint(solver, multipliers, sample):
        x, lower, upper = sample
        # Scale the normalized polynomial by 2**coefficient_bits so the
        # largest row coefficients are near one instead of 2**-coefficient_bits.
        normalized = quicksum(
            multipliers[j] * (2.0 ** (-j * input_bits)) * x**j
            for j in range(degree + 1)
        )
        solver.addCons(normalized >= (lower + margin) * constraint_scale)
        solver.addCons(normalized <= (upper + 1 - margin) * constraint_scale)

        if intermediate_bits is not None:
            # H_j = m_j + (x / 2**input_bits) * H_(j+1) is the
            # actual Horner accumulator divided by coefficient_steps[j].
            # Use this scaling to avoid enormous coefficients in SCIP rows.
            # Both the product BEFORE adding c_j and the sum must fit.
            accumulator = multipliers[degree]
            t = x * (2.0 ** -input_bits)
            for j in reversed(range(degree)):
                product = t * accumulator
                accumulator = product + multipliers[j]
                lo = integer_min / coefficient_steps[j]
                hi = integer_max / coefficient_steps[j]
                solver.addCons(product >= lo)
                solver.addCons(product <= hi)
                solver.addCons(accumulator >= lo)
                solver.addCons(accumulator <= hi)

    # Replace the bounded sample each round. Weights retain violation history;
    # the fixed seed makes the sampling sequence reproducible for each segment.
    weights = [1] * len(samples)
    rng = Random(0)
    sampled_indices = set()
    for fit_iteration in range(1, refinement_budget + 1):
        active_indices = _weighted_sample_indices(weights, constraint_batch_size, rng)
        if fit_iteration == 1:
            initial_indices = set(active_indices)
        sampled_indices.update(active_indices)
        print(f"Fitting iteration: {fit_iteration}/{refinement_budget}; "
              f"sampled inputs: {len(active_indices)}")

        # No previous solution or solver search state carries into this round.
        solver, multipliers = make_solver()
        try:
            for index in sorted(active_indices):
                add_sample_constraint(solver, multipliers, samples[index])
            optimize_started = time.perf_counter()
            try:
                solver.optimize()
            except Exception as error:
                raise RuntimeError(f"SCIP failed while optimizing: {error}") from error
            finally:
                if timings is not None:
                    timings["solver_seconds"] = (
                        timings.get("solver_seconds", 0.0)
                        + time.perf_counter() - optimize_started
                    )
            status = solver.getStatus()
            solution = solver.getBestSol()
            if solution is None:
                # SCIP tolerances and the restricted grid prevent treating this
                # as an exact infeasibility proof for the original problem.
                message = (f"SCIP returned {status} without a candidate using "
                           f"{len(active_indices)} samples")
                if status == "infeasible":
                    raise RuntimeError(message + "; this is not an exact infeasibility proof.")
                print(message + "; retrying with a new sample.")
                continue

            # The API returns floats even for integer variables. Round the
            # multiplier first, then multiply by its integer step.
            coefficients = [
                round(solver.getSolVal(solution, var)) * step
                for var, step in zip(multipliers, coefficient_steps)
            ]
        finally:
            solver.freeProb()
        violations = []
        for index, (x, lower, upper) in enumerate(samples):
            try:
                actual = evaluate_integer_polynomial(
                    coefficients, x, shift, io_bits=None,
                    intermediate_bits=intermediate_bits
                )
            except OverflowError:
                violations.append(index)
                continue
            if not lower <= actual <= upper:
                violations.append(index)

        if not violations:
            break

        # Clarkson-style progress test: reweight only when the candidate violates
        # at most 1/(3*k) of the total weight, where k is the number of terms.
        violated_weight = sum(weights[index] for index in violations)
        reweight = 3 * (degree + 1) * violated_weight <= sum(weights)
        if reweight:
            for index in violations:
                weights[index] *= 2
        print(f"Violated inputs: {len(violations)}; weights doubled: {reweight}")
    else:
        raise RuntimeError(
            f"Refinement budget exhausted after {refinement_budget} solve attempts "
            f"with at most {constraint_batch_size} sampled inputs per attempt"
        )

    # Preserve all sampled inputs for diagnostics, even though solver models use
    # only the current batch. Later samples may include previously correct inputs.
    violation_indices = sampled_indices - initial_indices
    return (
        coefficients,
        shift,
        tuple(sorted(initial_indices)),
        tuple(sorted(violation_indices)),
        fit_iteration,
    )


def fit_integer_polynomial(
    samples,
    degree,
    coefficient_bits=8,
    time_limit=30,
    *,
    feastol=1e-7,
    margin_factor=100,
    epsilon=1e-15,
    constraint_batch_size=128,
    refinement_budget=10,
    sumepsilon=1e-12,
    plot_ax=None,
    io_bits=64,
    intermediate_bits=128,
    timings=None,
):
    """Fit polynomials with signed arithmetic bounds, splitting on failure.

    Bounds are enforced at supplied samples and checked with exact integers.
    io_bits bounds original inputs and final outputs; intermediate_bits bounds
    coefficients, local offsets, Horner products/sums and the shift operand.
    Pass both as None for arbitrary-precision behavior.
    Each segment's shift is derived from its local inputs and coefficient grid.
    Each solver model samples at most constraint_batch_size inputs. At most
    refinement_budget solve attempts (including the initial attempt) are made
    per segment before splitting. Sampling uses a fixed seed and violation weights.
    """
    samples = sorted(samples, key=lambda sample: sample[0])
    if not samples:
        raise ValueError("samples must not be empty")
    for name, value in (("constraint_batch_size", constraint_batch_size),
                        ("refinement_budget", refinement_budget)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    io_bounds = _signed_bounds(io_bits, "io_bits")
    _signed_bounds(intermediate_bits, "intermediate_bits")
    if io_bounds is not None:
        for x, lower, upper in samples:
            if not io_bounds[0] <= x <= io_bounds[1]:
                raise ValueError(f"Input {x} exceeds signed {io_bits} bits")
            if not io_bounds[0] <= lower <= upper <= io_bounds[1]:
                raise ValueError(
                    f"Output interval [{lower}, {upper}] at x={x} must lie "
                    f"within signed {io_bits}-bit bounds {io_bounds}"
                )

    def fit_range(rows, offset):
        local_samples = [(x - offset, lower, upper) for x, lower, upper in rows]
        try:
            coefficients, local_shift, initial_indices, violation_indices, fit_iterations = (
                _fit_integer_polynomial_single(
                    local_samples,
                    degree,
                    coefficient_bits=coefficient_bits,
                    time_limit=time_limit,
                    feastol=feastol,
                    margin_factor=margin_factor,
                    epsilon=epsilon,
                    constraint_batch_size=constraint_batch_size,
                    refinement_budget=refinement_budget,
                    sumepsilon=sumepsilon,
                    io_bits=io_bits,
                    intermediate_bits=intermediate_bits,
                    timings=timings,
                )
            )
            return PolynomialSegment(
                rows[0][0],
                rows[-1][0],
                tuple(coefficients),
                local_shift,
                tuple(rows[index][0] for index in initial_indices),
                tuple(rows[index][0] for index in violation_indices),
                fit_iterations,
            )
        except RuntimeError as error:
            if len(rows) < 2:
                raise RuntimeError(
                    f"Could not fit a polynomial for the single input "
                    f"x={rows[0][0]}: {error}"
                ) from error
            midpoint = len(rows) // 2
            left_rows = rows[:midpoint]
            right_rows = rows[midpoint:]
            threshold = (left_rows[-1][0] + right_rows[0][0]) // 2
            print(
                f"Fit failed on x in [{rows[0][0]}, {rows[-1][0]}]. "
                f"Splitting at x={threshold}. Reason: {error}"
            )
            left = fit_range(left_rows, left_rows[0][0])
            right = fit_range(right_rows, right_rows[0][0])
            return PiecewisePolynomial(threshold, left, right)

    result = fit_range(samples, samples[0][0])

    # Plotting stuff
    if plot_ax is not None:
        segments = list(iter_segments(result))
        samples_by_x = {x: (lower, upper) for x, lower, upper in samples}
        for segment in segments:
            xs = [x for x, _, _ in samples
                  if segment.start <= x <= segment.end]
            fitted_ys = [
                evaluate_integer_polynomial(
                    segment, x, io_bits=io_bits,
                    intermediate_bits=intermediate_bits,
                )
                for x in xs
            ]
            plot_ax.plot(
                xs,
                fitted_ys,
                linewidth=1.5,
                label=f"fit x in [{segment.start}, {segment.end}]",
            )
            for x in segment.initial_samples:
                plot_ax.plot(x, samples_by_x[x][0], "ro")
            for x in segment.violation_samples:
                plot_ax.plot(x, samples_by_x[x][0], "mo")
            if segment is not segments[-1]:
                plot_ax.axvline(
                    segment.end + 0.5,
                    color="gray",
                    linewidth=0.7,
                    alpha=0.5,
                )
            plot_ax.set_title(f"# Polynomials = {len(segments)}")
    
    return result

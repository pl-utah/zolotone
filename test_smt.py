import math
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pyscipopt import Model, quicksum

def minimum_shift(degree, input_bits, coefficient_bits):
    """Return the smallest shift that preserves the requested coefficient grid."""
    return coefficient_bits + degree * input_bits


@dataclass(frozen=True)
class PolynomialSegment:
    start: int
    end: int
    coefficients: tuple
    shift: int
    initial_samples: tuple
    violation_samples: tuple


@dataclass(frozen=True)
class PiecewisePolynomial:
    threshold: int
    left: object
    right: object


def _fit_integer_polynomial_single(
    samples,
    degree,
    shift=None,
    coefficient_bits=8,
    time_limit=30,
    *,
    feastol=1e-7,
    margin_factor=100,
    epsilon=1e-15,
    constraint_batch_size=128,
    sumepsilon=1e-12,
):
    """Fit integer coefficients for a final-right-shift polynomial.

    Each sample is ``(x, lower, upper)``. SCIP searches integer multipliers
    ``m[j]``; the returned coefficient is ``c[j] = m[j] * steps[j]``.
    """
    samples = list(samples)
    if not samples:
        raise ValueError("samples must not be empty")
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    if constraint_batch_size <= 0:
        raise ValueError("constraint_batch_size must be positive")

    input_bits = max((abs(x).bit_length() for x, _, _ in samples), default=0)
    if shift is None:
        shift = minimum_shift(degree, input_bits, coefficient_bits)
    required_shift = minimum_shift(degree, input_bits, coefficient_bits)
    if shift < required_shift:
        raise ValueError(
            f"shift must be at least {required_shift} for this coefficient grid"
        )
    margin = margin_factor * feastol
    if feastol <= 0 or epsilon <= 0 or sumepsilon <= 0:
        raise ValueError("SCIP tolerances must be positive")
    if margin <= feastol:
        raise ValueError("margin_factor must make margin larger than feastol")

    solver = Model("integer_polynomial")
    solver.hideOutput()
    solver.setRealParam("limits/time", time_limit)
    # The shift-and-propagate heuristic can fail on explicitly free integer
    # variables by attempting to set one of their bounds to infinity.
    solver.setIntParam("heuristics/shiftandpropagate/freq", -1)
    solver.setRealParam("numerics/feastol", feastol)
    solver.setRealParam("numerics/epsilon", epsilon)
    solver.setRealParam("numerics/sumepsilon", sumepsilon)

    step_powers = [shift - j * input_bits - coefficient_bits
                   for j in range(degree + 1)]
    coefficient_steps = [1 << power for power in step_powers]
    constraint_scale = 2.0 ** coefficient_bits

    # Multipliers are free signed integers; coefficient_steps set the grid.
    multipliers = [
        solver.addVar(f"m{j}", vtype="INTEGER", lb=None, ub=None)
        for j in range(degree + 1)
    ]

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

    def add_sample_constraint(sample):
        x, lower, upper = sample
        # Scale the normalized polynomial by 2**coefficient_bits so the
        # largest row coefficients are near one instead of 2**-coefficient_bits.
        normalized = quicksum(
            multipliers[j] * (2.0 ** (-j * input_bits)) * x**j
            for j in range(degree + 1)
        )
        solver.addCons(normalized >= (lower + margin) * constraint_scale)
        solver.addCons(normalized <= (upper + 1 - margin) * constraint_scale)

    # Seed the fit with evenly spaced samples, then add counterexamples in batches.
    initial_count = min(constraint_batch_size, len(samples))
    active_indices = {
        round(k * (len(samples) - 1) / (initial_count - 1))
        if initial_count > 1 else 0
        for k in range(initial_count)
    }
    initial_indices = set(active_indices)
    for index in sorted(active_indices):
        add_sample_constraint(samples[index])

    i = -1
    while True:
        i+=1
        print(i)

        try:
            solver.optimize()
        except Exception as error:
            raise RuntimeError(f"SCIP failed while optimizing: {error}") from error
        status = solver.getStatus()
        solution = solver.getBestSol()
        if solution is None:
            # Ordinary SCIP uses tolerances, and we restricted the search grid.
            # Do not report exact infeasibility for the original problem.
            raise RuntimeError(
                f"SCIP returned {status} without a candidate using "
                f"{len(active_indices)} samples; this is not an exact "
                "infeasibility proof."
            )

        # The API returns floats even for integer variables. Round the
        # multiplier first, then multiply by its integer step.
        coefficients = [
            round(solver.getSolVal(solution, var)) * step
            for var, step in zip(multipliers, coefficient_steps)
        ]
        previous_multipliers = [
            round(solver.getSolVal(solution, var))
            for var in multipliers
        ]
        integer_terms = [
            f"{coefficient} * x**{j}"
            for j, coefficient in enumerate(coefficients)
        ]
        print("Fitted integer polynomial:")
        print(f"({' + '.join(integer_terms)}) >> {shift}")

        violations = []
        for index, (x, lower, upper) in enumerate(samples):
            actual = evaluate_integer_polynomial(coefficients, x, shift)
            if not lower <= actual <= upper:
                violations.append(index)

        if not violations:
            break

        new_indices = [index for index in violations
                       if index not in active_indices]
        if not new_indices:
            first = violations[0]
            x, lower, upper = samples[first]
            actual = evaluate_integer_polynomial(coefficients, x, shift)
            raise RuntimeError(
                f"SCIP candidate violates an active sample at x={x}: "
                f"{actual} is outside [{lower}, {upper}]."
            )

        batch = new_indices[:constraint_batch_size]
        solver.freeTransform()
        for index in batch:
            add_sample_constraint(samples[index])
            active_indices.add(index)

        # Re-express the next candidate as the previous multipliers plus
        # unrestricted integer increments.
        increments = [
            solver.addVar(f"inc_{i}_{j}", vtype="INTEGER", lb=None, ub=None)
            for j in range(degree + 1)
        ]
        for multiplier, previous, increment in zip(
            multipliers, previous_multipliers, increments
        ):
            solver.addCons(multiplier == previous + increment)

    violation_indices = active_indices - initial_indices
    return coefficients, tuple(sorted(initial_indices)), tuple(sorted(violation_indices))


def fit_integer_polynomial(
    samples,
    degree,
    shift=None,
    coefficient_bits=8,
    time_limit=30,
    *,
    feastol=1e-7,
    margin_factor=100,
    epsilon=1e-15,
    constraint_batch_size=128,
    sumepsilon=1e-12,
    plot_ax=None,
):
    """Fit one polynomial, recursively splitting the input range on failure."""
    samples = sorted(samples, key=lambda sample: sample[0])
    if not samples:
        raise ValueError("samples must not be empty")

    def fit_range(rows, offset, requested_shift):
        local_samples = [(x - offset, lower, upper) for x, lower, upper in rows]
        local_shift = requested_shift
        if local_shift is None:
            input_bits = max(abs(x).bit_length() for x, _, _ in local_samples)
            local_shift = minimum_shift(degree, input_bits, coefficient_bits)
        try:
            coefficients, initial_indices, violation_indices = (
                _fit_integer_polynomial_single(
                    local_samples,
                    degree,
                    shift=local_shift,
                    coefficient_bits=coefficient_bits,
                    time_limit=time_limit,
                    feastol=feastol,
                    margin_factor=margin_factor,
                    epsilon=epsilon,
                    constraint_batch_size=constraint_batch_size,
                    sumepsilon=sumepsilon,
                )
            )
            return PolynomialSegment(
                rows[0][0],
                rows[-1][0],
                tuple(coefficients),
                local_shift,
                tuple(rows[index][0] for index in initial_indices),
                tuple(rows[index][0] for index in violation_indices),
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
                f"Splitting at x={threshold}."
            )
            left = fit_range(left_rows, left_rows[0][0], None)
            right = fit_range(right_rows, right_rows[0][0], None)
            return PiecewisePolynomial(threshold, left, right)

    result = fit_range(samples, 0, shift)
    if plot_ax is not None:
        segments = []

        def collect_segments(polynomial):
            if isinstance(polynomial, PiecewisePolynomial):
                collect_segments(polynomial.left)
                collect_segments(polynomial.right)
            else:
                segments.append(polynomial)

        collect_segments(result)
        figure = plot_ax.figure
        samples_by_x = {x: (lower, upper) for x, lower, upper in samples}
        for segment in segments:
            xs = [x for x, _, _ in samples
                  if segment.start <= x <= segment.end]
            fitted_ys = [
                evaluate_integer_polynomial(
                    segment.coefficients,
                    x - segment.start,
                    segment.shift,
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
        plot_ax.legend(fontsize="small")
    return result

def evaluate_integer_polynomial(coefficients, x, shift=0):
    if isinstance(coefficients, PiecewisePolynomial):
        branch = coefficients.left if x <= coefficients.threshold else coefficients.right
        return evaluate_integer_polynomial(branch, x)
    if isinstance(coefficients, PolynomialSegment):
        return evaluate_integer_polynomial(
            coefficients.coefficients,
            x - coefficients.start,
            coefficients.shift,
        )
    # Horner evaluation uses only arbitrary-precision integer operations.
    # Match the solver: shift once at the end, never between Horner steps.
    if type(shift) is not int or shift < 0:
        raise ValueError("shift must be a nonnegative integer")
    numerator = 0
    for coefficient in reversed(coefficients):
        numerator = numerator * x + coefficient
    return numerator >> shift

def get_samples(input_bits):
    samples = []
    fig, ax = plt.subplots()
    for i in range(1 << input_bits):
        # Input code i represents x = i / 2^8; output is a signed sine code.
        x = i / (1 << 8)
        y = int(round(math.sin(x) * 2 ** 8))
        samples.append((i, y, y))
    ax.plot([x for x, _, _ in samples], [y for _, y, _ in samples], "b.")
    fig.savefig("initial.png")

    return samples, fig

if __name__ == '__main__':
    input_bits = 12
    degree = 15
    coefficient_bits = 15

    samples, fig = get_samples(input_bits)
    ax = fig.axes[0]
    shift = minimum_shift(degree, input_bits, coefficient_bits)
    res = fit_integer_polynomial(
        samples,
        degree,
        coefficient_bits=coefficient_bits,
        plot_ax=ax,
    )
    print(res)
    fig.savefig("example.png")
    if res is not None:
        # Independently check all samples using the intended integer evaluator.
        assert all(
            lower <= evaluate_integer_polynomial(res, x, shift) <= upper
            for x, lower, upper in samples
        )
        print(f"Verified all {len(samples)} samples using integer arithmetic.")

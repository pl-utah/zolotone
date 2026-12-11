"""Fit sine on one [0, 2*pi) cycle for a UQ(10, 10) radian input.

The polynomial input is the raw angle code. Evaluation wraps an input code
modulo the encoded period before applying the polynomial.
"""

import math

import matplotlib.pyplot as plt

if __package__:
    from .eval_poly import evaluate_integer_polynomial
    from .fit_poly import fit_integer_polynomial
    from .oracle import sample_function
else:
    from eval_poly import evaluate_integer_polynomial
    from fit_poly import fit_integer_polynomial
    from oracle import sample_function


INPUT_INTEGER_BITS = 10
INPUT_FRACTION_BITS = 10
OUTPUT_FRACTION_BITS = 10
INPUT_SCALE = 1 << INPUT_FRACTION_BITS
OUTPUT_SCALE = 1 << OUTPUT_FRACTION_BITS
INPUT_CODE_COUNT = 1 << (INPUT_INTEGER_BITS + INPUT_FRACTION_BITS)
PERIOD_INPUT_CODES = round(2 * math.pi * INPUT_SCALE)


def wrap_input_code(input_code):
    """Wrap a UQ(10, 10) radian code into one encoded 2*pi period."""
    if not 0 <= input_code < INPUT_CODE_COUNT:
        raise ValueError("input_code is outside the UQ(10, 10) range")
    return input_code % PERIOD_INPUT_CODES


def make_sine_samples():
    """Return quantized sine targets for input codes in [0, 2*pi)."""
    return sample_function(
        math.sin, range(min(PERIOD_INPUT_CODES, INPUT_CODE_COUNT)),
        input_fraction_bits=INPUT_FRACTION_BITS,
        output_fraction_bits=OUTPUT_FRACTION_BITS,
    )


def evaluate_sine(input_code, coefficients):
    """Reduce an input code by the period, then evaluate the fitted polynomial."""
    return evaluate_integer_polynomial(
        coefficients, wrap_input_code(input_code)
    )


if __name__ == "__main__":
    degree = 9
    coefficient_bits = 20
    samples = make_sine_samples()

    fig, ax = plt.subplots()
    ax.plot(
        [x / INPUT_SCALE for x, _, _ in samples],
        [y / OUTPUT_SCALE for _, y, _ in samples],
        "b.",
        markersize=2,
        label="quantized sin(x)",
    )
    result = fit_integer_polynomial(
        samples,
        degree,
        coefficient_bits=coefficient_bits,
        constraint_batch_size=128,
        plot_ax=None,
        time_limit=30,
    )
    print(result)
    assert all(
        lower <= evaluate_sine(x, result) <= upper
        for x, lower, upper in samples
    )
    print(f"Verified {len(samples)} full-cycle samples.")
    ax.set_xlabel("x (radians)")
    ax.set_ylabel("sin(x)")
    ax.set_title("Sine fit over [0, 2*pi)")
    ax.legend()
    fig.savefig("example_sin.png")

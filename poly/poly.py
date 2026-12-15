"""Run the sine fitting example using the polynomial modules.

Supports both ``python poly/poly.py`` and ``python -m poly.poly``.
The common types and functions remain importable here for existing callers.
"""

import math

if __package__:
    from .eval_poly import evaluate_integer_polynomial
    from .fit_poly import fit_integer_polynomial
    from .helper import PiecewisePolynomial, PolynomialSegment, minimum_shift
    from .oracle import get_samples
else:
    from eval_poly import evaluate_integer_polynomial
    from fit_poly import fit_integer_polynomial
    from helper import PiecewisePolynomial, PolynomialSegment, minimum_shift
    from oracle import get_samples


if __name__ == '__main__':
    input_bits = 24
    input_fraction_bits = 24
    output_fraction_bits = 12
    function = lambda x: math.sin(x * math.pi / 2)
    degree = 5
    coefficient_bits = 20
    io_bits = 64
    intermediate_bits = 128

    import matplotlib.pyplot as plt

    samples = get_samples(
        input_bits, function,
        input_fraction_bits=input_fraction_bits,
        output_fraction_bits=output_fraction_bits,
    )
    fig, ax = plt.subplots()
    ax.plot([x for x, _, _ in samples], [y for _, y, _ in samples], "b.")
    fig.savefig("initial.png")
    res = fit_integer_polynomial(
        samples,
        degree,
        coefficient_bits=coefficient_bits,
        constraint_batch_size=256,
        plot_ax=ax,
        time_limit=5,
        io_bits=io_bits,
        intermediate_bits=intermediate_bits,
    )
    print(res)
    
    fig.savefig("example_i_o=64_iterm=128.png")
    if res is not None:
        # Independently check all samples using the intended integer evaluator.
        assert all(
            lower <= evaluate_integer_polynomial(
                res, x, io_bits=io_bits, intermediate_bits=intermediate_bits
            ) <= upper
            for x, lower, upper in samples
        )
        print(f"Verified all {len(samples)} samples with signed {io_bits}-bit I/O "
              f"and {intermediate_bits}-bit intermediates.")

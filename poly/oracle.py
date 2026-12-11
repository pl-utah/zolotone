"""Generate quantized reference samples using Python math functions.

These references use the supplied function's numerical precision; this is not
an arbitrary-precision oracle or a proof of correct rounding.
"""

def sample_function(function, input_codes, *, input_fraction_bits=8,
                    output_fraction_bits=8):
    """Return (input_code, lower, upper) rows with a single target output code."""
    input_scale = 1 << input_fraction_bits
    output_scale = 1 << output_fraction_bits
    samples = []
    for code in input_codes:
        value = round(function(code / input_scale) * output_scale)
        samples.append((code, value, value))
    return samples


def get_samples(input_bits, function, *, input_fraction_bits=8,
                output_fraction_bits=8):
    """Sample function(x) across all unsigned input codes, including zero.

    The function receives x = code / 2**input_fraction_bits. Its result is
    scaled by 2**output_fraction_bits and rounded to an integer output code.
    """
    return sample_function(
        function, range(1 << input_bits),
        input_fraction_bits=input_fraction_bits,
        output_fraction_bits=output_fraction_bits,
    )

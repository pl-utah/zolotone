if __package__:
    from .helper import PiecewisePolynomial, PolynomialSegment, _signed_bounds
else:
    from helper import PiecewisePolynomial, PolynomialSegment, _signed_bounds


def evaluate_integer_polynomial(
    coefficients, x, shift=0, *, io_bits=64, intermediate_bits=128
):
    def check(value, bounds, operation):
        if bounds is not None and not bounds[0] <= value <= bounds[1]:
            raise OverflowError(f"{operation} outside [{bounds[0]}, {bounds[1]}]: {value}")
    
    # Initial checks
    io_bounds = _signed_bounds(io_bits, "io_bits")
    intermediate_bounds = _signed_bounds(intermediate_bits, "intermediate_bits")
    check(x, io_bounds, "Input")
    
    # Choose polynomial, this later can be an exponent lookup
    while isinstance(coefficients, PiecewisePolynomial):
        coefficients = (coefficients.left if x <= coefficients.threshold
                        else coefficients.right)
    if isinstance(coefficients, PolynomialSegment):
        x -= coefficients.start
        shift = coefficients.shift
        coefficients = coefficients.coefficients

    if type(shift) is not int or shift < 0:
        raise ValueError("shift must be a nonnegative integer")
    if intermediate_bits is not None:
        if shift >= intermediate_bits:
            raise OverflowError(f"Shift {shift} exceeds the native shift limit")
    
    check(x, intermediate_bounds, "Local input")

    # Horner evaluation + overflow checks
    numerator = 0
    for coefficient in reversed(coefficients):
        product = numerator * x
        numerator = product + coefficient
        check(coefficient, intermediate_bounds, "Coefficient")
        check(product, intermediate_bounds, "Horner multiplication")
        check(numerator, intermediate_bounds, "Horner addition")
    output = numerator >> shift
    check(output, io_bounds, "Output")
    return output

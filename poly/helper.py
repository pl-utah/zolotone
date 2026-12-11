"""Shared polynomial types and integer-scaling helpers."""

from dataclasses import dataclass


def minimum_shift(degree, input_bits, coefficient_bits):
    """Return the smallest shift that preserves the requested coefficient grid."""
    return coefficient_bits + degree * input_bits


def _signed_bounds(bits, name):
    if bits is None:
        return None
    if type(bits) is not int or bits < 2:
        raise ValueError(f"{name} must be at least 2, or None")
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


@dataclass(frozen=True)
class PolynomialSegment:
    start: int
    end: int
    coefficients: tuple
    shift: int
    initial_samples: tuple
    violation_samples: tuple
    fit_iterations: int


@dataclass(frozen=True)
class PiecewisePolynomial:
    threshold: int
    left: object
    right: object


def iter_segments(polynomial):
    """Yield leaf segments in input order."""
    if isinstance(polynomial, PolynomialSegment):
        yield polynomial
    elif isinstance(polynomial, PiecewisePolynomial):
        yield from iter_segments(polynomial.left)
        yield from iter_segments(polynomial.right)
    else:
        raise TypeError(f"unknown polynomial result: {type(polynomial)!r}")

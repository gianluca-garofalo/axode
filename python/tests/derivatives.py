"""Checks for functions that return time derivatives."""

import numpy as np

import overdot


def check_derivatives(function, *, time=0.3, order=3, tolerance=1e-7):
    """Checks that ``function(t)`` returns the derivatives of its value.

    ``function`` gets the time as a number that knows ``order`` derivatives. The k-th derivative of
    its result has to be the rate of change of the one before, which is found with a small step.
    """
    step = 1e-5
    before, now, after = (
        function(overdot.time(t, order)) for t in (time - step, time, time + step)
    )
    assert now.order == order
    for k in range(1, order + 1):
        difference = overdot.derivative(after, k - 1) - overdot.derivative(before, k - 1)
        derivative = overdot.derivative(now, k)
        scale = max(1.0, np.max(np.abs(derivative)))
        np.testing.assert_allclose(derivative, difference / (2 * step), atol=tolerance * scale)

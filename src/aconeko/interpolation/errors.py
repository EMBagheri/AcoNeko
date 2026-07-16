"""
Errors of the interpolation.
"""

from __future__ import annotations


class InterpolationError(RuntimeError):
    """
    Interpolation error with a short code in front of the message.
    """

    def __init__(self, code: str, message: str):
        self.code = str(code)
        super().__init__(f"[{self.code}] {message}")


class RetryableQuadratureError(InterpolationError):
    """
    Projection error that the next quadrature order may resolve.
    """

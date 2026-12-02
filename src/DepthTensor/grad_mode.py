from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_grad_enabled = ContextVar("depthtensor_grad_enabled", default=True)

def is_grad_enabled() -> bool:
    """Return whether operations record gradients."""
    return _grad_enabled.get()

@contextmanager
def no_grad() -> Iterator[None]:
    """Run operations without recording gradients."""
    token = _grad_enabled.set(False)
    try:
        yield
    finally:
        _grad_enabled.reset(token)

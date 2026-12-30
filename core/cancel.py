"""Stop a long analysis from another thread: the work calls check() now and then."""
import threading
from contextlib import contextmanager

_this = threading.local()


class Cancelled(BaseException):
    """Not an Exception, so that code which turns errors into messages lets it through."""


@contextmanager
def allow(event):
    """Inside this block check() raises Cancelled as soon as event is set."""
    before, _this.event = getattr(_this, "event", None), event
    try:
        yield
    finally:
        _this.event = before


def check():
    event = getattr(_this, "event", None)
    if event is not None and event.is_set():
        raise Cancelled()

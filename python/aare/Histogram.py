# SPDX-License-Identifier: MPL-2.0

from . import _aare
from .factory import _stored_state_fields

_histogram_classes = {
    1: _aare.Histogram1D,
    2: _aare.Histogram2D,
    3: _aare.Histogram3D,
}


def _get_histogram_class(ndim):
    try:
        return _histogram_classes[ndim]
    except KeyError:
        raise ValueError(
            f"Histogram supports 1 to 3 dimensions, got {ndim}"
        ) from None


def Histogram(*axes):
    """Create an empty histogram with one dimension for each axis.

    This factory hides the dimension suffix used by the templated C++
    bindings. An entry is added with one value for each dimension. If any of
    them is outside its axis, the entry is counted in ``n_outside`` and not
    stored.

    Args:
        *axes: One to three ``HistogramAxis``, in the order of the
            dimensions of ``values()``.

    Raises:
        ValueError: If there are no axes or more than three.
        TypeError: If an axis is not a ``HistogramAxis``.
    """
    cls = _get_histogram_class(len(axes))
    return cls(*axes)


def load_state(filename):
    """Create a Histogram from a state file written by ``save_state()``.

    The new histogram has the axes, the bin counts and ``n_outside`` of the
    stored one, and can be filled further. To load into a histogram that
    already exists, call ``load_state(filename)`` on it.

    Args:
        filename: State file written by ``save_state()``.

    Raises:
        RuntimeError: If the file cannot be read, is not a state file of a
            Histogram, or is truncated or damaged.
        ValueError: If the stored histogram has more than three dimensions.
    """
    (axes,) = _stored_state_fields(filename, "Histogram", "axes")
    cls = _get_histogram_class(len(axes))
    return cls.from_state_file(filename)


Histogram.load_state = load_state

Histogram
=========

``Histogram`` counts entries in one to three dimensions. Each dimension has
a ``UniformAxis`` of evenly spaced bins. The values and the bin counts are
``float64``.

.. note::

    ``Histogram`` only counts entries. It has no weights, no overflow bins,
    no bins of varying width and no projections or slices. For those,
    convert it to a
    `boost-histogram <https://boost-histogram.readthedocs.io/en/latest/>`_
    as shown below.

.. code:: python

    import numpy as np
    from aare import Histogram, UniformAxis

    hist = Histogram(
        UniformAxis(100, 0.0, 1.0),    # 100 bins over [0, 1)
        UniformAxis(100, 0.0, 1.0),
        UniformAxis(40, 0.0, 8000.0),  # 40 bins over [0, 8000)
    )

    hist.fill(x, y, energy)        # one 1D array for each dimension
    hist.fill(0.31, 0.72, 5900.0)  # or one entry

    counts = hist.values()         # numpy array of shape (100, 100, 40)
    energy_edges = hist.axes[2].edges
    lost = hist.n_outside

``Histogram(*axes)`` returns a ``Histogram1D``, ``Histogram2D`` or
``Histogram3D``, depending on the number of axes. They share the same API.

**Bins**

An axis has ``n_bins`` bins of equal width over ``[min, max)``. A value
``x`` is in bin ``floor((x - min) * n_bins / (max - min))``, so a value on
an edge belongs to the bin above it and ``max`` is outside the axis.
``numpy.histogram`` differs in that it puts a value on the last edge in the
last bin. A value below ``min``, at or above ``max``, or NaN is outside the
axis. An entry with a value outside any of its axes is not stored; it
increases ``n_outside`` by one.

The bin is not compared with the edges after it is computed, which keeps
filling fast. A value within rounding error of an edge can therefore be
counted in the bin on the other side of it, where ``numpy.histogram`` with
the same edges would not. ``PixelHistogram`` uses the same bins.

**Filling**

``fill()`` takes one number or 1D array for each dimension, all of the same
length. Anything that is not a contiguous ``float64`` array is converted to
one first, which costs a copy. The GIL is released while the entries are
added. A histogram is not thread safe: fill one histogram per thread and
add them with ``+=``, which requires equal axes.

**Saving and restoring**

``save_state()`` writes the axes, the counts and ``n_outside`` to a state
file. ``Histogram.load_state(filename)`` returns a new histogram with the
number of dimensions stored in the file, and ``hist.load_state(filename)``
replaces the axes and the counts of an existing histogram with the same
number of dimensions. The file format is described in
:doc:`../../StateFile`.

.. code:: python

    hist.save_state("eta.aare")

    hist = Histogram.load_state("eta.aare")
    other.load_state("eta.aare")

**Converting to boost-histogram**

.. code:: python

    import boost_histogram as bh

    converted = bh.Histogram(
        *[bh.axis.Regular(axis.n_bins, axis.min, axis.max) for axis in hist.axes]
    )
    converted[...] = hist.values()

.. py:currentmodule:: aare

.. autofunction:: Histogram

.. autoclass:: UniformAxis
    :members:
    :undoc-members:
    :show-inheritance:
    :inherited-members:

Showing the API of Histogram3D; all three classes share it.

.. autoclass:: Histogram3D
    :members:
    :undoc-members:
    :show-inheritance:
    :inherited-members:

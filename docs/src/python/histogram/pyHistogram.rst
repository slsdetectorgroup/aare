Histogram
=========

``Histogram`` counts entries in one to three dimensions. Each dimension has
a ``HistogramAxis`` of bin edges, either evenly spaced or given one by one.
The values and the bin counts are ``float64``.

.. note::

    ``Histogram`` only counts entries. It has no weights, no overflow bins
    and no projections or slices. For those, convert it to a
    `boost-histogram <https://boost-histogram.readthedocs.io/en/latest/>`_
    as shown below.

.. code:: python

    import numpy as np
    from aare import Histogram, HistogramAxis

    hist = Histogram(
        HistogramAxis(100, 0.0, 1.0),               # 100 evenly spaced bins
        HistogramAxis(100, 0.0, 1.0),
        HistogramAxis([0.0, 2000.0, 4000.0, 8000.0]),  # given edges
    )

    hist.fill(x, y, energy)        # one 1D array for each dimension
    hist.fill(0.31, 0.72, 5900.0)  # or one entry

    counts = hist.values()         # numpy array of shape (100, 100, 3)
    energy_edges = hist.edges(2)
    lost = hist.n_outside

``Histogram(*axes)`` returns a ``Histogram1D``, ``Histogram2D`` or
``Histogram3D``, depending on the number of axes. They share the same API.

**Bins**

Bin ``i`` of an axis holds ``edges[i] <= x < edges[i + 1]``, so a value on
an edge belongs to the bin above it and the last edge is outside the axis.
``numpy.histogram`` differs in that it puts a value on the last edge in the
last bin. A value below the first edge, at or above the last edge, or NaN is
outside the axis. An entry with a value outside any of its axes is not
stored; it increases ``n_outside`` by one.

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

    converted = bh.Histogram(*[bh.axis.Variable(axis.edges) for axis in hist.axes])
    converted[...] = hist.values()

.. py:currentmodule:: aare

.. autofunction:: Histogram

.. autoclass:: HistogramAxis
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

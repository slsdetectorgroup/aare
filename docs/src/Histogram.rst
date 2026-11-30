Histogram
=========

``Histogram<Ndim, T>`` counts entries in a fixed number of dimensions. Each
dimension has a ``HistogramAxis`` of bin edges, either evenly spaced or
given one by one. The Python interface is described in
:doc:`python/histogram/pyHistogram`.

.. note::

    ``Histogram`` only counts entries. It has no weights, no overflow bins
    and no projections or slices. For those, fill a
    `boost-histogram <https://boost-histogram.readthedocs.io/en/latest/>`_
    from ``values()`` and the edges in Python.

.. code-block:: c++

   #include "aare/hist/Histogram.hpp"

   // 100 evenly spaced bins in two dimensions, given edges in the third
   aare::Histogram<3> hist(
       aare::HistogramAxis(100, 0.0, 1.0),
       aare::HistogramAxis(100, 0.0, 1.0),
       aare::HistogramAxis(std::vector<double>{0.0, 2000.0, 4000.0, 8000.0}));

   hist.fill(0.31, 0.72, 5900.0);          // one entry
   hist.fill({x.view(), y.view(), z.view()}); // one array for each dimension

   aare::NDView<const double, 3> counts = hist.values();

Bins
----

Bin ``i`` of an axis holds ``edges[i] <= x < edges[i + 1]``, so a value on
an edge belongs to the bin above it and the last edge is outside the axis.
This is the convention of boost-histogram; ``numpy.histogram`` differs in
that it puts a value on the last edge in the last bin. A value below the
first edge, at or above the last edge, or NaN is outside the axis.

An entry with a value outside any of its axes is not stored. It increases
``n_outside()`` by one, however many of its values are outside.

The edges alone define the bins. ``HistogramAxis(n_bins, min, max)`` and an
axis given the same edges are equal, and an axis whose edges are evenly
spaced finds the bin with a multiplication instead of a search, whichever
way it was created. ``is_uniform()`` tells whether that is the case.

Several threads
---------------

A histogram is not thread safe. Fill one histogram per thread and add them
with ``operator+=``, which requires equal axes and also adds ``n_outside()``.

Saving and restoring the state
------------------------------

``state()`` returns the axes, the counts and ``n_outside()`` as a plain
``HistogramState<Ndim>``. A histogram constructed from that state, or given
it with ``set_state()``, can be filled further. ``set_state()`` replaces the
axes as well as the counts, so only the number of dimensions has to match.
The counts of a state are always ``double`` and are converted to the type of
the histogram that takes it; ``dtype`` only records the type of the counts
in the histogram the state was taken from.

.. code-block:: c++

   #include "aare/StateFile.hpp"

   aare::save_state(hist.state(), "eta.aare");

   aare::Histogram<3> restored(
       aare::load_state<aare::HistogramState<3>>("eta.aare"));

``set_state()`` throws if the state does not have one axis of valid edges
for each dimension, or counts of another shape than the axes give, and then
leaves the histogram unchanged. State files can be written for one to three
dimensions; the format is described in :doc:`StateFile`.

API
---

.. doxygenclass:: aare::HistogramAxis
   :members:
   :undoc-members:

.. doxygenstruct:: aare::HistogramAxisState
   :members:
   :undoc-members:

.. doxygenstruct:: aare::HistogramState
   :members:
   :undoc-members:

.. doxygenclass:: aare::Histogram
   :members:
   :undoc-members:

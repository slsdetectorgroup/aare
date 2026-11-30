Histogram
=========

``Histogram<Ndim, T>`` counts entries in a fixed number of dimensions. Each
dimension has a ``UniformAxis<double>`` of evenly spaced bins. The Python
interface is described in :doc:`python/histogram/pyHistogram`.

.. note::

    ``Histogram`` only counts entries. It has no weights, no overflow bins,
    no bins of varying width and no projections or slices. For those, fill a
    `boost-histogram <https://boost-histogram.readthedocs.io/en/latest/>`_
    from ``values()`` and the edges in Python.

.. code-block:: c++

   #include "aare/hist/Histogram.hpp"

   // 100 bins over [0, 1) in two dimensions, 40 over [0, 8000) in the third
   aare::Histogram<3> hist(aare::UniformAxis(100, 0.0, 1.0),
                           aare::UniformAxis(100, 0.0, 1.0),
                           aare::UniformAxis(40, 0.0, 8000.0));

   hist.fill(0.31, 0.72, 5900.0);          // one entry
   hist.fill({x.view(), y.view(), z.view()}); // one array for each dimension

   aare::NDView<const double, 3> counts = hist.values();

Bins
----

An axis has ``n_bins`` bins of equal width over ``[min, max)``. A value
``x`` is in bin ``floor((x - min) * n_bins / (max - min))``, so a value on
an edge belongs to the bin above it and ``max`` is outside the axis. This is
the convention of boost-histogram; ``numpy.histogram`` differs in that it
puts a value on the last edge in the last bin. A value below ``min``, at or
above ``max``, or NaN is outside the axis.

The bin is found with one subtraction and one multiplication and is not
compared with the edges afterwards, which keeps filling fast. A value within
rounding error of an edge can therefore be counted in the bin on the other
side of it. ``PixelHistogram`` and ``PedestalTrackingPixelHistogram`` use
the same axis, with their own value type, and so the same bins.

An entry with a value outside any of its axes is not stored. It increases
``n_outside()`` by one, however many of its values are outside.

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
the histogram that takes it, limited to the range of an integer type; ``dtype`` only records the type of the counts
in the histogram the state was taken from.

.. code-block:: c++

   #include "aare/StateFile.hpp"

   aare::save_state(hist.state(), "eta.aare");

   aare::Histogram<3> restored(
       aare::load_state<aare::HistogramState<3>>("eta.aare"));

A state holds ``min`` and ``max`` of each axis; the number of bins is the
shape of the counts. ``set_state()`` throws if the state does not have one
axis with ``min < max`` for each dimension, or counts without bins in a
dimension, and then leaves the histogram unchanged. State files can be written for one to three
dimensions; the format is described in :doc:`StateFile`.

API
---

.. doxygenclass:: aare::UniformAxis
   :members:
   :undoc-members:

.. doxygenstruct:: aare::UniformAxisState
   :members:
   :undoc-members:

.. doxygenstruct:: aare::HistogramState
   :members:
   :undoc-members:

.. doxygenclass:: aare::Histogram
   :members:
   :undoc-members:

ClusterFinder
==============

``ClusterFinderImpl`` finds fixed-size photon clusters in single frames, using a
per-pixel pedestal and a noise threshold. It is a factory that returns the
compiled finder for the requested cluster size and dtype:

.. code-block:: python

   import numpy as np
   from aare import ClusterFinderImpl

   finder = ClusterFinderImpl((400, 400), cluster_size=(3, 3), dtype=np.int32)
   for frame in dark_frames:
       finder.push_pedestal_frame(frame)
   for frame_number, frame in enumerate(frames):
       finder.find_clusters(frame, frame_number)
   clusters = finder.steal_clusters()

.. autofunction:: aare.ClusterFinderImpl

Saving and restoring the state
------------------------------

``save_state()`` writes the state of the finder to a state file: its
pedestal, ``nSigma`` and the threshold as it was last computed. A finder
that loads the file continues exactly where the stored one stopped, whether
its pedestal was still initializing or ready. A pedestal and threshold taken
once from a dark run can this way be reused for many data files or in other
processes.

Clusters that have been found but not yet taken with ``steal_clusters()``
are not stored, so take them before saving.

The file records the cluster size and the ``dtype`` of the finder that wrote
it. There are two ways to load it:

* ``ClusterFinderImpl.load_state(filename, dtype=None, capacity=1024)`` returns
  a new finder. The image shape, the cluster size, ``nSigma`` and
  ``min_pedestal_samples`` come from the file, and so does the ``dtype``
  unless one is given.
* ``finder.load_state(filename)`` replaces the state of an existing finder
  and returns nothing. ``nSigma`` and ``min_pedestal_samples`` come from the
  file, the cluster size and image shape in the file must be those of the
  finder, and the finder keeps its ``dtype``. Clusters it still holds are
  dropped. If the file cannot be loaded, the finder is left unchanged.

A state can only be loaded into a finder with the same cluster size.

The file format is described in :doc:`../../StateFile`, including how to
read it with NumPy only. ``aare.read_state_header()`` returns its header as
a dict, for example to see the stored cluster size or ``n_sigma`` without
loading the arrays.

.. autofunction:: aare.ClusterFinderImpl.load_state

.. code-block:: python

   finder = ClusterFinderImpl((400, 400), cluster_size=(3, 3), dtype=np.int32)
   for frame in dark_frames:
       finder.push_pedestal_frame(frame)
   finder.save_state("finder.aare")

   # Later, or in another process: a new finder from the file, with the
   # cluster size stored in it and its dtype unless another is given
   finder = ClusterFinderImpl.load_state("finder.aare")
   finder = ClusterFinderImpl.load_state("finder.aare", dtype=np.float32)

   # Or into a finder that already exists, keeping its dtype
   finder = ClusterFinderImpl((400, 400), cluster_size=(3, 3), dtype=np.float64)
   finder.load_state("finder.aare")

Using a pedestal taken elsewhere
--------------------------------

A finder is normally restored from its own state file, which includes the
pedestal. To give a finder only a pedestal, for example one taken from a
dark run with a :doc:`../pedestal/pyFastPedestal`, use
``finder.set_pedestal(pedestal)`` or, from the state file of that pedestal,
``finder.load_pedestal(filename)``. The pedestal can have any dtype and must
have the image shape of the finder.

Both keep ``nSigma`` and the clusters found so far, and
``min_pedestal_samples`` becomes ``n_samples`` of the pedestal. The
threshold follows the rule of the finder: it is recomputed as noise times
``nSigma`` if the pedestal is ready, otherwise when pedestal frames make it
ready. If the pedestal does not fit or the file cannot be loaded, the finder
is left unchanged.

.. code-block:: python

   dark = FastPedestal.from_file("dark_master_0.json")
   dark.save_state("dark.aare")

   finder = ClusterFinderImpl((400, 400), cluster_size=(3, 3), n_sigma=5)
   finder.set_pedestal(dark)
   # or
   finder.load_pedestal("dark.aare")

``finder.get_pedestal()`` returns a copy of the pedestal of the finder as a
``FastPedestal``, and ``finder.save_pedestal(filename)`` writes it to a
state file that ``FastPedestal.load_state()`` and ``load_pedestal()`` read.

Multithreaded ClusterFinder
---------------------------

``ClusterFinderMT`` runs one cluster finder per thread. Pedestal frames go
to every thread, but each data frame goes to one thread, which updates its
pedestal from it, so the pedestals of the threads drift apart while clusters
are found. Like ``ClusterFinderImpl`` it is a factory that returns the
compiled finder for the requested cluster size and dtype, and its threads
start on construction.

.. important::

   A ``ClusterFinderMT`` must always be connected to a sink. The finder
   does not keep the clusters it finds: it puts them, one ``ClusterVector``
   per frame, into an output queue of limited size, and only a sink takes
   them out. Without a sink the queue fills up, the threads wait for room
   and ``find_clusters()`` eventually blocks forever. Connect the sink right
   after creating the finder, before the first frame is given.

.. autofunction:: aare.ClusterFinderMT

Sinks
~~~~~

A sink runs a thread of its own that empties the output queue of the
finder. There are two:

``ClusterVectorSink``
   Keeps the clusters in memory. ``steal_clusters()`` moves out the
   ``ClusterVector`` of every frame collected so far, as a list, and can be
   called while the finder is running. Use it when the clusters are
   processed further in the same program.

``ClusterFileSink``
   Writes the clusters to a binary cluster file, which can be read back with
   ``ClusterFile``. The file is replaced if it exists. Use it when the
   clusters are too many to keep in memory or are needed later.

Both are created with a factory function that takes the finder, creates the
sink for its cluster size and starts collecting from it right away:

* ``ClusterVectorSink(finder, dtype=np.int32)``
* ``ClusterFileSink(finder, cluster_file, dtype=np.int32)``

``dtype`` is the dtype of the clusters and must be that of the finder.

``finder.sync()`` waits until every frame given so far has been processed
and handed to the sink, so call it before ``steal_clusters()`` to get the
clusters of all those frames. To finish, stop the finder first, which
processes the remaining frames, and then the sink, which takes the
remaining clusters out of the queue. A ``ClusterFileSink`` closes its file
in ``stop()``, so the file is complete only afterwards and a stopped file
sink cannot collect again. A stopped ``ClusterVectorSink`` can be started
again with ``collect(finder)``.

.. autofunction:: aare.ClusterVectorSink

.. autofunction:: aare.ClusterFileSink

ClusterFinderVectorSink and ClusterFinderFileSink
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the common case of one multithreaded cluster finder with one sink, ``ClusterFinderVectorSink``
and ``ClusterFinderFileSink`` hold both in one object and handles synchronization automatically. 
The finder threads and the sink start on construction, and
frames are given with the same ``push_pedestal_frame()`` and
``find_clusters()`` calls as to a ``ClusterFinderMT``. ``stop()`` or leaving a
``with`` block stops the finder and then the sink, in the right order.

* ``ClusterFinderVectorSink`` keeps the clusters in memory.
  ``get_clusters()`` waits until all frames given so far are processed and
  then moves out their clusters; ``steal_clusters()`` moves out what has been
  collected so far without waiting.
* ``ClusterFinderFileSink`` writes the clusters to the file given as first
  argument. The file is complete once ``stop()`` has returned or the
  ``with`` block is left.

.. code-block:: python

   from aare import ClusterFinderVectorSink, ClusterFinderFileSink, ClusterFile

   with ClusterFinderVectorSink((400, 400), cluster_size=(3, 3)) as finder:
       for frame in dark_frames:
           finder.push_pedestal_frame(frame)
       for frame_number, frame in enumerate(frames):
           finder.find_clusters(frame, frame_number)
       clusters = finder.get_clusters()

   with ClusterFinderFileSink("clusters.clust", (400, 400), cluster_size=(3, 3)) as finder:
       for frame in dark_frames:
           finder.push_pedestal_frame(frame)
       for frame_number, frame in enumerate(frames):
           finder.find_clusters(frame, frame_number)

   with ClusterFile("clusters.clust", cluster_size=(3, 3), dtype=np.int32) as cf:
       for clusters in cf.frames():
           ...

They also provide ``sync()``, ``pedestal()``, ``noise()``,
``pedestal_ready()``, ``set_nSigma()`` and ``clear_pedestal()``. Saving and
loading the state and replacing the pedestal, described below, are
available only on ``ClusterFinderMT`` with a separate sink.

.. autofunction:: aare.ClusterFinderVectorSink

.. autofunction:: aare.ClusterFinderFileSink

Saving and restoring the state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The state file of a ``ClusterFinderMT`` holds the pedestal, ``nSigma`` and
threshold of every thread, and which thread takes the next frame. Clusters
are not part of it: take them from the sink first.

The state, the pedestals and the noise can be read and replaced while the
finder is running, without ``stop()``. These methods first wait for the
frames given so far to be processed: those frames use the previous state or
pedestal and are included in what is read or saved, and every later frame
sees the change. Call them from the thread that gives the finder its
frames; from another thread while frames are given they are a data race,
which is not checked.

.. code-block:: python

   finder = ClusterFinderMT((400, 400), n_threads=3)
   collector = ClusterVectorSink(finder)
   # ... push pedestal frames, find clusters ...

   finder.sync()
   clusters = collector.steal_clusters()

   finder.save_state("finder.aare")

   # Later: a new finder with the stored number of threads, cluster size
   # and dtype, already started. Connect a sink before giving it frames.
   finder = ClusterFinderMT.load_state("finder.aare")
   collector = ClusterVectorSink(finder)

   # Or into a finder that already exists, with the same number of threads
   other.load_state("finder.aare")

``finder.load_state()`` also takes the state file of a single-threaded
``ClusterFinderImpl``. It holds one state, which is given to every thread or,
with ``thread_index``, to that thread only.

.. autofunction:: aare.ClusterFinderMT.load_state

Pedestals per thread
~~~~~~~~~~~~~~~~~~~~

The pedestal methods of ``ClusterFinderImpl`` take a thread index here:

* ``finder.set_pedestal(pedestal, thread_index=None)`` and
  ``finder.load_pedestal(filename, thread_index=None)`` replace the pedestal
  of every thread or, with ``thread_index``, of that thread only. ``nSigma``
  is kept and the threshold of each thread that gets the pedestal follows
  the rule of the finder.
* ``finder.get_pedestal(thread_index=0)`` returns a copy of the pedestal of
  one thread as a ``FastPedestal``, and
  ``finder.save_pedestal(filename, thread_index=0)`` writes it to a state
  file.

.. code-block:: python

   finder.set_pedestal(dark)                  # every thread
   finder.set_pedestal(dark, thread_index=1)  # thread 1 only
   pedestals = [finder.get_pedestal(i) for i in range(finder.n_threads)]



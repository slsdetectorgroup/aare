# SPDX-License-Identifier: MPL-2.0
from . import _aare
import numpy as np
from .factory import _stored_state_fields, _type_to_char
from pathlib import Path

_supported_cluster_sizes = [(2,2), (3,3), (5,5), (7,7), (9,9),]

def _get_class(name, cluster_size, dtype):
    """
    Helper function to get the class based on the name, cluster size, and dtype.
    """
    try:
        class_name = f"{name}_Cluster{cluster_size[0]}x{cluster_size[1]}{_type_to_char(dtype)}"
        cls = getattr(_aare, class_name)
    except AttributeError:
        raise ValueError(f"Unsupported combination of type and cluster size: {dtype}/{cluster_size} when requesting {class_name}")
    return cls


def _get_stored_class(name, filename, dtype, within=()):
    """
    Helper function to get the class for the state file of a ``name``: with
    the cluster size and, unless given, the dtype of the ClusterFinderImpl state
    stored in it, which is ``within`` the state of the file.
    """
    size_x, size_y, stored_dtype = _stored_state_fields(
        filename, name, "cluster_size_x", "cluster_size_y", "cluster_dtype", within=within
    )
    return _get_class(name, (size_x, size_y), stored_dtype if dtype is None else dtype)


def ClusterFinderImpl(image_size, *, cluster_size=(3,3), n_sigma=5, dtype = np.int32, capacity = 1024, min_pedestal_samples = 1000):
    """
    Factory function to create a ClusterFinderImpl object. Provides a cleaner syntax for 
    the templated ClusterFinderImpl in C++.

    Parameters
    ----------
    image_size : tuple
        The size of the image as a tuple (height, width).
    cluster_size : tuple, optional
        The size of the cluster to find as a tuple (height, width). Default is (3,3).
    n_sigma : int, optional
        Multiplier of the standard deviation used as a threshold to identify potential photon pixels. Default is 5.
    dtype : data-type, optional
        The data type of the image. Default is np.int32.
    capacity : int, optional
        The maximum number of clusters than can be stored before reallocating. Default is 1024.
    min_pedestal_samples : int, optional
        The minimum number of pedestal samples to accumulate before using the pedestal. Default is 1000.
    """
    cls = _get_class("ClusterFinderImpl", cluster_size, dtype)
    return cls(image_size, n_sigma=n_sigma, capacity=capacity, min_pedestal_samples=min_pedestal_samples)


# Documented as aare.ClusterFinderImpl.load_state, which autodoc looks up as this
# name in this module
def load_state(filename, dtype=None, capacity=1024):
    """Create a ClusterFinderImpl from a state file written by ``save_state()``.

    The new finder continues where the stored one stopped. To load into a
    finder that already exists, call ``load_state(filename)`` on it.

    Parameters
    ----------
    filename : path-like
        State file written by ``save_state()``.
    dtype : data-type, optional
        The data type of the clusters. By default that of the finder that
        wrote the file, as stored in it.
    capacity : int, optional
        The maximum number of clusters that can be stored before
        reallocating. Default is 1024.

    Raises
    ------
    RuntimeError
        If the file cannot be read, is not a state file of a ClusterFinderImpl,
        or is truncated or damaged.
    ValueError
        If there is no ClusterFinderImpl with the stored cluster size and the
        dtype, given or stored.
    """
    cls = _get_stored_class("ClusterFinderImpl", filename, dtype)
    return cls.from_state_file(filename, capacity=capacity)


ClusterFinderImpl.load_state = load_state


def ClusterFinderMT(image_size, *, cluster_size = (3,3), dtype=np.int32, n_sigma=5, capacity = 1024, n_threads = 3, min_pedestal_samples = 1000): 
    """ 
    Factory function to create a ClusterFinderMT object. Provides a cleaner syntax for 
    the templated ClusterFinderMT in C++.

    Parameters
    ----------
    image_size : tuple
        The size of the image as a tuple (height, width).
    cluster_size : tuple, optional
        The size of the cluster to find as a tuple (height, width). Default is (3,3).
    n_sigma : int, optional
        Multiplier of the standard deviation used as a threshold to identify potential photon pixels. Default is 5.
    dtype : data-type, optional
        The data type of the image. Default is np.int32.
    capacity : int, optional
        The maximum number of clusters than can be stored before reallocating. Default is 1024.
    n_threads : int, optional
        The number of threads to use for processing. Default is 3.
    min_pedestal_samples : int, optional
        The minimum number of pedestal samples to accumulate before using the pedestal. Default is 1000.
    """

    cls = _get_class("ClusterFinderMT", cluster_size, dtype)
    return cls(image_size, n_sigma=n_sigma, capacity=capacity, min_pedestal_samples=min_pedestal_samples, n_threads=n_threads)


def _load_mt_state(filename, dtype=None, capacity=1024, queue_depth=16):
    """Create a ClusterFinderMT from a state file written by ``save_state()``.

    The new finder has the stored number of threads, which are started, and
    continues where the stored one stopped. To load into a finder that
    already exists, call ``load_state(filename)`` on it.

    Parameters
    ----------
    filename : path-like
        State file written by ``save_state()`` of a ClusterFinderMT.
    dtype : data-type, optional
        The data type of the clusters. By default that of the finder that
        wrote the file, as stored in it.
    capacity : int, optional
        The maximum number of clusters that can be stored per frame before
        reallocating. Default is 1024.
    queue_depth : int, optional
        The number of frame buffers per thread. Default is 16.

    Raises
    ------
    RuntimeError
        If the file cannot be read, is not a state file of a
        ClusterFinderMT, or is truncated or damaged.
    ValueError
        If there is no ClusterFinderMT with the stored cluster size and the
        dtype, given or stored.
    """
    cls = _get_stored_class("ClusterFinderMT", filename, dtype, within=("finders", 0))
    return cls.from_state_file(filename, capacity=capacity, queue_depth=queue_depth)


ClusterFinderMT.load_state = _load_mt_state


def ClusterVectorSink(clusterfindermt, dtype=np.int32): 
    """ 
    Factory function to create a ClusterVectorSink that keeps the clusters of
    a ClusterFinderMT in memory. Provides a cleaner syntax for the templated
    ClusterVectorSink in C++.

    The collector starts collecting from ``clusterfindermt`` right away. Take
    the clusters with ``steal_clusters()``; call ``sync()`` on the finder first
    to get the clusters of every frame given to it so far. After ``stop()``,
    ``collect(finder)`` starts it again.
    """

    cls = _get_class("ClusterVectorSink", clusterfindermt.cluster_size, dtype)
    collector = cls()
    collector.collect(clusterfindermt)
    return collector

def ClusterFileSink(clusterfindermt, cluster_file : Path, dtype=np.int32):
    """
    Factory function to create a ClusterFileSink object, which writes the
    clusters of a ClusterFinderMT to a binary cluster file. Provides a cleaner
    syntax for the templated ClusterFileSink in C++.

    The file is replaced if it exists and is complete once ``stop()`` has
    returned or the sink is deleted. ``stop()`` closes the file, so a stopped
    file sink cannot collect again. Raises ``RuntimeError`` if the file
    cannot be opened.
    """

    cls = _get_class("ClusterFileSink", clusterfindermt.cluster_size, dtype)
    sink = cls(cluster_file)
    sink.collect(clusterfindermt)
    return sink


def ClusterFinderVectorSink(image_size, *, cluster_size = (3,3), dtype=np.int32, n_sigma=5, capacity = 1024, n_threads = 3, min_pedestal_samples = 1000): 
    """
    Factory function to create a ClusterFinderVectorSink object, a multi-threaded
    cluster finder that keeps the found clusters in memory. Provides a cleaner
    syntax for the templated ClusterFinderVectorSink in C++.

    The finder threads and the collector start on construction. Take the
    clusters with ``get_clusters()``, which waits until all queued frames are
    processed, or with ``steal_clusters()``, which returns what has been
    collected so far without waiting. Clusters are returned only once.
    ``stop()`` or leaving a ``with`` block stops the finder and the collector.

    Parameters
    ----------
    image_size : tuple
        The size of the image as a tuple (height, width).
    cluster_size : tuple, optional
        The size of the cluster to find as a tuple (height, width). Default is (3,3).
    dtype : data-type, optional
        The data type of the cluster values. Default is np.int32.
    n_sigma : int, optional
        Multiplier of the standard deviation used as a threshold to identify potential photon pixels. Default is 5.
    capacity : int, optional
        The maximum number of clusters than can be stored before reallocating. Default is 1024.
    n_threads : int, optional
        The number of threads to use for processing. Default is 3.
    min_pedestal_samples : int, optional
        The minimum number of pedestal samples to accumulate before using the pedestal. Default is 1000.

    Returns
    -------
    ClusterFinderVectorSink
        The compiled ClusterFinderVectorSink specialization matching
        ``cluster_size`` and ``dtype``.

    Examples
    --------
    >>> import numpy as np
    >>> from aare import ClusterFinderVectorSink
    >>> num_pd_frames, num_frames = 1000, 5
    >>> pedestal_frames = np.full((num_pd_frames, 400, 400), 1000, dtype=np.uint16)
    >>> frames = np.full((num_frames, 400, 400), 1000, dtype=np.uint16)
    >>> frames[:, 100, 100] = 2000 # photon hit
    >>> with ClusterFinderVectorSink((400, 400), cluster_size=(3, 3)) as finder:
    ...     for frame in pedestal_frames[:]:
    ...         finder.push_pedestal_frame(frame)
    ...     for frame_number, frame in enumerate(frames[:]):
    ...         finder.find_clusters(frame, frame_number)
    ...     clusters = finder.get_clusters()
    >>> # the finder threads deliver frames in any order
    >>> for cv in sorted(clusters, key=lambda cv: cv.frame_number):
    ...     print(cv.frame_number, cv.size)
    0 1
    1 1
    2 1
    3 1
    4 1
    """

    cls = _get_class("ClusterFinderVectorSink", cluster_size, dtype)
    return cls(image_size, n_sigma=n_sigma, capacity=capacity, min_pedestal_samples=min_pedestal_samples, n_threads=n_threads)


def ClusterFinderFileSink(cluster_file : Path, image_size, *, cluster_size = (3,3), dtype=np.int32, n_sigma=5, capacity = 1024, n_threads = 3, min_pedestal_samples = 1000):
    """
    Factory function to create a ClusterFinderFileSink object, a multi-threaded
    cluster finder that writes the found clusters to a binary cluster file.
    Provides a cleaner syntax for the templated ClusterFinderFileSink in C++.

    The finder threads and the file writer start on construction. The file is
    replaced if it exists and is complete once ``stop()`` has returned, a
    ``with`` block is left, or the object is deleted. ``stop()`` closes the
    file, so a stopped finder cannot write again.

    Parameters
    ----------
    cluster_file : path-like
        The cluster file to write to.
    image_size : tuple
        The size of the image as a tuple (height, width).
    cluster_size : tuple, optional
        The size of the cluster to find as a tuple (height, width). Default is (3,3).
    dtype : data-type, optional
        The data type of the cluster values. Default is np.int32.
    n_sigma : int, optional
        Multiplier of the standard deviation used as a threshold to identify potential photon pixels. Default is 5.
    capacity : int, optional
        The maximum number of clusters than can be stored before reallocating. Default is 1024.
    n_threads : int, optional
        The number of threads to use for processing. Default is 3.
    min_pedestal_samples : int, optional
        The minimum number of pedestal samples to accumulate before using the pedestal. Default is 1000.

    Returns
    -------
    ClusterFinderFileSink
        The compiled ClusterFinderFileSink specialization matching
        ``cluster_size`` and ``dtype``.

    Raises
    ------
    RuntimeError
        If ``cluster_file`` cannot be opened.

    Examples
    --------
    >>> import numpy as np
    >>> from aare import ClusterFinderFileSink, ClusterFile
    >>> num_pd_frames, num_frames = 1000, 5
    >>> pedestal_frames = np.full((num_pd_frames, 400, 400), 1000, dtype=np.uint16)
    >>> frames = np.full((num_frames, 400, 400), 1000, dtype=np.uint16)
    >>> frames[:, 100, 100] = 2000 # photon hit
    >>> with ClusterFinderFileSink("clusters.clust", (400, 400), cluster_size=(3, 3)) as finder:
    ...     for frame in pedestal_frames:
    ...         finder.push_pedestal_frame(frame)
    ...     for frame_number, frame in enumerate(frames):
    ...         finder.find_clusters(frame, frame_number)
    >>> # The file is complete once the with block is left
    >>> with ClusterFile("clusters.clust", cluster_size=(3, 3), dtype=np.int32) as cf:
    ...     # the finder threads write frames in any order
    ...     for clusters in sorted(cf.frames(), key=lambda cv: cv.frame_number):
    ...         print(clusters.frame_number, clusters.size)
    0 1
    1 1
    2 1
    3 1
    4 1
    """

    cls = _get_class("ClusterFinderFileSink", cluster_size, dtype)
    return cls(cluster_file, image_size=image_size, n_sigma=n_sigma, capacity=capacity, min_pedestal_samples=min_pedestal_samples, n_threads=n_threads)



def ClusterFile(fname, cluster_size=(3,3), dtype=np.int32, chunk_size = 1000, mode = "r"):
    """Create a reader or writer for a binary cluster file.

    Parameters
    ----------
    fname : path-like
        Cluster file to open.
    cluster_size : tuple[int, int], default=(3, 3)
        Cluster dimensions stored in the file.
    dtype : numpy dtype, default=numpy.int32
        Data type of the cluster values stored in the file.
    chunk_size : int, default=1000
        Maximum number of selected clusters returned by ``chunks()`` and
        default iteration. Must be positive when iterating over chunks.
    mode : {"r", "w", "a"}, default="r"
        Open for reading, truncate and write, or append, respectively.

    Returns
    -------
    ClusterFile
        The compiled ClusterFile specialization matching ``cluster_size`` and
        ``dtype``.

    Notes
    -----
    The file format contains no cluster shape or data-type metadata. Supplying
    values that do not match the file causes its bytes to be interpreted
    incorrectly. Use ``frames()`` to iterate over complete frames, including
    empty or fully filtered frames with their stored frame numbers. Use
    ``chunks()`` or ``chunks(chunk_size)`` to iterate over selected clusters
    in batches. Chunks may combine frames, so their frame number is not
    reliable per-cluster metadata.

    Iterators consume the current file position without rewinding; use one
    traversal at a time. Each result owns its storage and remains valid after
    advancing the iterator or closing the file.

    Examples
    --------

    .. code-block:: python

        from aare import ClusterFile

        with ClusterFile(
            "clusters.clust", cluster_size=(3, 3), dtype=np.int32
        ) as cf:
            for clusters in cf.chunks():
                # Process clusters in chunks of at most 1000.
                ...

    """

    cls = _get_class("ClusterFile", cluster_size, dtype)
    return cls(fname, chunk_size=chunk_size, mode=mode)

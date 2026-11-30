# SPDX-License-Identifier: MPL-2.0
"""Tests for the ClusterFinderVectorSink and ClusterFinderFileSink factory
functions, which bundle a ClusterFinderMT with a sink."""

import numpy as np
import pytest

from aare import ClusterFile, ClusterFinderFileSink, ClusterFinderVectorSink

IMAGE_SIZE = (10, 12)
NUM_THREADS = 3
NUM_INITIAL_PEDESTALS = 100
DUMMY_PEDESTAL_VALUE = 10
DUMMY_PHOTON_ENERGY = 30


def get_frame_numbers(cluster_vectors : list) -> set:
    return {clusters.frame_number for clusters in cluster_vectors}


def get_frame_numbers_from_file(path, cluster_size, dtype) -> set:
    with ClusterFile(path, cluster_size=cluster_size, dtype=dtype) as file:
        frame_numbers = set()
        while (clusters := file.read_frame()) is not None:
            assert clusters.size == 1
            frame_numbers.add(clusters.frame_number)
    return frame_numbers

def create_cluster_frame(photon_center : tuple[np.uint, np.uint] = (4,5)): 
    # One photon per frame, so each frame gives exactly one cluster
    if photon_center[0] >= IMAGE_SIZE[0] or photon_center[1] >= IMAGE_SIZE[1]: 
        raise RuntimeError(f"photon hit coordinates {photon_center} outside image frame {IMAGE_SIZE}")
    frame = np.full(IMAGE_SIZE, DUMMY_PEDESTAL_VALUE, dtype=np.uint16)
    frame[4, 5] += DUMMY_PHOTON_ENERGY
    return frame

def create_pedestal_frame(pedestal_frame_num : int): 
    value = DUMMY_PEDESTAL_VALUE - 1 if pedestal_frame_num % 2 else DUMMY_PEDESTAL_VALUE + 2
    return np.full(IMAGE_SIZE, value, dtype=np.uint16)


@pytest.fixture(params=[((3, 3), np.int32), ((5, 5), np.float64)],
                ids=["3x3-int32", "5x5-int16"])
def cluster_type(request):
    """(cluster_size, dtype) used for the cluster finder under test."""
    return request.param

@pytest.fixture
def VectorSinkClusterFinderFixture(cluster_type):
    """ClusterFinderVectorSink with a pedestal that is ready to use."""
    cluster_size, dtype = cluster_type
    clusterfinder = ClusterFinderVectorSink(
        IMAGE_SIZE,
        cluster_size=cluster_size,
        dtype=dtype,
        n_sigma=5,
        n_threads=NUM_THREADS,
        min_pedestal_samples=NUM_INITIAL_PEDESTALS)
    #push pedestals 
    for i in range(NUM_INITIAL_PEDESTALS):
        clusterfinder.push_pedestal_frame(create_pedestal_frame(i))

    yield clusterfinder
    #finder.stop()

@pytest.fixture
def cluster_file_path(tmp_path):
    return tmp_path / "clusters.clust" 

@pytest.fixture
def FileSinkClusterFinderFixture(cluster_type, cluster_file_path):
    """ClusterFinderFileSink writing to a temporary file, with a pedestal that
    is ready to use."""
    cluster_size, dtype = cluster_type
    clusterfinder = ClusterFinderFileSink(
        cluster_file_path,
        IMAGE_SIZE,
        cluster_size=cluster_size,
        dtype=dtype,
        n_sigma=5,
        n_threads=NUM_THREADS,
        min_pedestal_samples=NUM_INITIAL_PEDESTALS,
    )
    for i in range(NUM_INITIAL_PEDESTALS):
        clusterfinder.push_pedestal_frame(create_pedestal_frame(i))

    yield clusterfinder
    #finder.stop()


# ClusterFinderVectorSink

def test_VectorSink_returns_the_requested_specialization(
    VectorSinkClusterFinderFixture):
    """ test basic utilities """
    assert VectorSinkClusterFinderFixture.running
    assert VectorSinkClusterFinderFixture.pedestal_ready()

def test_VectorSink_get_clusters(VectorSinkClusterFinderFixture):
    """ get clusters gets all clusters """ 

    num_frames = 20 
    photon_hit = (4,5)
    for i in range(num_frames): 
        VectorSinkClusterFinderFixture.find_clusters(create_cluster_frame(photon_hit), i)
    clusters = VectorSinkClusterFinderFixture.get_clusters()

    assert len(clusters) == num_frames # 1 cluster per frame

    assert get_frame_numbers(clusters) == set(range(num_frames))
    
    # Clusters are only returned once, later ones are still collected
    VectorSinkClusterFinderFixture.find_clusters(create_cluster_frame(photon_hit), num_frames)

    clusters = VectorSinkClusterFinderFixture.get_clusters()

    assert len(clusters) == 1

    assert get_frame_numbers(clusters) == {num_frames}


def test_VectorSink_get_clusters_after_steal_clusters(VectorSinkClusterFinderFixture):
    num_frames = 20 
    photon_hit = (4,5)
    for i in range(num_frames): 
        VectorSinkClusterFinderFixture.find_clusters(create_cluster_frame(photon_hit), i)
    VectorSinkClusterFinderFixture.sync()
    clusters = VectorSinkClusterFinderFixture.steal_clusters()
    assert len(clusters) == num_frames

    assert get_frame_numbers(clusters) == set(range(num_frames))

    # Stolen clusters are not returned again
    assert len(VectorSinkClusterFinderFixture.get_clusters()) == 0

    VectorSinkClusterFinderFixture.find_clusters(create_cluster_frame(photon_hit))

    clusters = VectorSinkClusterFinderFixture.get_clusters()

    assert len(clusters) == 1

    assert get_frame_numbers(clusters) == {0}


def test_VectorSink_stop(VectorSinkClusterFinderFixture):
    num_frames = 20 
    photon_hit = (4,5)
    for i in range(num_frames): 
        VectorSinkClusterFinderFixture.find_clusters(create_cluster_frame(photon_hit))

    VectorSinkClusterFinderFixture.stop() # synchronizes
    assert not VectorSinkClusterFinderFixture.running
    # stop() processes all queued frames before stopping the sink
    assert len(VectorSinkClusterFinderFixture.steal_clusters()) == num_frames
    # Calling stop() again does nothing
    VectorSinkClusterFinderFixture.stop()
    assert not VectorSinkClusterFinderFixture.running


def test_VectorSink_context_manager(VectorSinkClusterFinderFixture):
    photon_hit = (4,5)
    with VectorSinkClusterFinderFixture as finder:
        assert finder.running
        finder.push_pedestal_frame(create_pedestal_frame(0))
        finder.find_clusters(create_cluster_frame(photon_hit))
    assert not finder.running
    clusters = VectorSinkClusterFinderFixture.steal_clusters()
    assert len(clusters) == 1
    print(get_frame_numbers(clusters))
    assert get_frame_numbers(clusters) == {0}


# ClusterFinderFileSink


def test_FileSink_basic_functionalities(FileSinkClusterFinderFixture):
    """ test basic functionalities """
    assert FileSinkClusterFinderFixture.running
    assert FileSinkClusterFinderFixture.pedestal_ready()


def test_FileSink_stop_completes_the_file(FileSinkClusterFinderFixture, cluster_file_path, cluster_type):
    num_frames = 20 
    photon_hit = (4,5)
    for i in range(num_frames): 
        FileSinkClusterFinderFixture.find_clusters(create_cluster_frame(photon_hit), i)
    
    FileSinkClusterFinderFixture.stop()
    assert not FileSinkClusterFinderFixture.running
    # Calling stop() again does nothing
    FileSinkClusterFinderFixture.stop()
    assert get_frame_numbers_from_file(str(cluster_file_path), *cluster_type) == set(range(num_frames))


def test_FileSink_context_manager(FileSinkClusterFinderFixture, cluster_file_path, cluster_type):
    photon_hit = (4,5)
    with FileSinkClusterFinderFixture as finder:
        assert finder.running
        finder.push_pedestal_frame(create_pedestal_frame(0))
        finder.find_clusters(create_cluster_frame(photon_hit))
    assert not finder.running
    print(*cluster_type)
    assert get_frame_numbers_from_file(str(cluster_file_path), *cluster_type) == {0}


def test_FileSink_raises_if_the_file_cannot_be_opened(tmp_path):
    with pytest.raises(RuntimeError, match="could not open"):
        ClusterFinderFileSink(
            tmp_path / "missing" / "clusters.clust",
            IMAGE_SIZE)

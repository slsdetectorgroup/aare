# SPDX-License-Identifier: MPL-2.0
"""Tests for the ClusterFinder bindings that bundle a ClusterFinderMT with a
sink (ClusterFinderVectorSink_* and ClusterFinderFileSink_*)."""

import numpy as np
import pytest

from aare import ClusterFile, _aare

SHAPE = (10, 12)
N_SAMPLES = 8
N_THREADS = 3


def _push_pedestal(finder):
    for i in range(N_SAMPLES):
        value = 903 if i % 2 else 907
        finder.push_pedestal_frame(np.full(SHAPE, value, dtype=np.uint16))


def _find(finder, frame_numbers):
    frame = np.full(SHAPE, 905, dtype=np.uint16)
    frame[4, 5] += 300
    for frame_number in frame_numbers:
        finder.find_clusters(frame, frame_number)


def _frame_numbers(cluster_vectors):
    return sorted(clusters.frame_number for clusters in cluster_vectors)


def _collector_finder():
    finder = _aare.ClusterFinderVectorSink_Cluster3x3i(
        SHAPE, n_sigma=5, n_threads=N_THREADS, min_pedestal_samples=N_SAMPLES
    )
    _push_pedestal(finder)
    return finder


def _frame_numbers_in(path):
    with ClusterFile(path) as file:
        frame_numbers = []
        while (clusters := file.read_frame()) is not None:
            frame_numbers.append(clusters.frame_number)
    return sorted(frame_numbers)


@pytest.mark.parametrize("cluster_size", [(3, 3), (5, 5), (7, 7), (9, 9)])
@pytest.mark.parametrize("type_code", ["i", "f", "d"])
def test_all_specializations_are_bound(cluster_size, type_code):
    name = f"Cluster{cluster_size[0]}x{cluster_size[1]}{type_code}"
    assert hasattr(_aare, f"ClusterFinderVectorSink_{name}")
    assert hasattr(_aare, f"ClusterFinderFileSink_{name}")


def test_collector_finder_returns_clusters_of_every_frame():
    finder = _collector_finder()
    assert finder.running
    assert finder.cluster_size == (3, 3)
    assert finder.pedestal_ready()

    _find(finder, range(12))
    clusters = finder.get_clusters()
    assert _frame_numbers(clusters) == list(range(12))
    for cv in clusters:
        assert cv.size == 1

    # Clusters are only returned once, later ones are still collected
    _find(finder, range(12, 20))
    assert _frame_numbers(finder.get_clusters()) == list(range(12, 20))

    finder.stop()
    assert not finder.running
    finder.stop()
    assert len(finder.steal_clusters()) == 0


def test_collector_finder_steal_after_stop():
    finder = _collector_finder()
    _find(finder, range(10))
    finder.stop()
    assert _frame_numbers(finder.steal_clusters()) == list(range(10))


def test_pedestal_and_noise():
    finder = _collector_finder()
    # Reading the pedestal requires the finder threads to be stopped
    finder.stop()
    pd = finder.pedestal()
    noise = finder.noise(thread_index=N_THREADS - 1)
    assert pd.shape == SHAPE
    assert noise.shape == SHAPE
    np.testing.assert_allclose(pd, 905)
    np.testing.assert_allclose(noise, 2)


def test_frames_with_wrong_type_or_shape_are_rejected():
    finder = _collector_finder()
    with pytest.raises(TypeError):
        finder.find_clusters(np.zeros(SHAPE, dtype=np.int32))
    with pytest.raises(ValueError):
        finder.find_clusters(np.zeros(SHAPE[0], dtype=np.uint16))
    finder.stop()


def test_running_collector_finder_can_be_dropped():
    finder = _collector_finder()
    _find(finder, range(20))
    del finder


def test_file_sink_finder_writes_the_clusters_of_all_frames(tmp_path):
    path = tmp_path / "clusters.clust"
    with _aare.ClusterFinderFileSink_Cluster3x3i(
        path, image_size=SHAPE, n_threads=N_THREADS, min_pedestal_samples=N_SAMPLES
    ) as finder:
        _push_pedestal(finder)
        _find(finder, range(20))
    assert not finder.running
    assert _frame_numbers_in(path) == list(range(20))


def test_file_sink_finder_can_be_dropped_without_stop(tmp_path):
    path = tmp_path / "clusters.clust"
    finder = _aare.ClusterFinderFileSink_Cluster3x3i(
        path, image_size=SHAPE, n_threads=N_THREADS, min_pedestal_samples=N_SAMPLES
    )
    _push_pedestal(finder)
    _find(finder, range(20))
    del finder
    assert _frame_numbers_in(path) == list(range(20))


def test_file_sink_finder_raises_if_the_file_cannot_be_opened(tmp_path):
    with pytest.raises(RuntimeError, match="could not open"):
        _aare.ClusterFinderFileSink_Cluster3x3i(
            tmp_path / "missing" / "clusters.clust", image_size=SHAPE
        )

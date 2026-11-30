# SPDX-License-Identifier: MPL-2.0
import numpy as np
import pytest

from aare import (
    Histogram,
    Histogram1D,
    Histogram2D,
    Histogram3D,
    HistogramAxis,
    read_state_header,
)


def test_axis_with_evenly_spaced_bins():
    axis = HistogramAxis(4, -1.0, 1.0)

    assert axis.n_bins == 4
    assert len(axis) == 4
    assert axis.min == -1.0
    assert axis.max == 1.0
    assert axis.is_uniform
    assert np.array_equal(axis.edges, [-1.0, -0.5, 0.0, 0.5, 1.0])
    assert np.array_equal(axis.centers, [-0.75, -0.25, 0.25, 0.75])
    assert axis.edges.dtype == np.float64


def test_axis_with_given_edges():
    axis = HistogramAxis([0, 1, 10, 100])

    assert axis.n_bins == 3
    assert not axis.is_uniform
    assert np.array_equal(axis.edges, [0.0, 1.0, 10.0, 100.0])
    assert np.array_equal(axis.centers, [0.5, 5.5, 55.0])


def test_axis_from_linspace_is_evenly_spaced():
    edges = np.linspace(0.1, 0.7, 101)
    axis = HistogramAxis(edges)

    assert axis.is_uniform
    assert np.array_equal(axis.edges, edges)


def test_axis_index_puts_an_edge_in_the_bin_above():
    axis = HistogramAxis(4, -1.0, 1.0)

    assert axis.index(-1.0) == 0
    assert axis.index(-0.5) == 1
    assert axis.index(0.99) == 3
    assert axis.index(1.0) == -1
    assert axis.index(-1.01) == -1
    assert axis.index(np.nan) == -1


def test_axis_edges_are_a_copy():
    axis = HistogramAxis(2, 0.0, 1.0)
    edges = axis.edges
    edges[:] = 0
    assert np.array_equal(axis.edges, [0.0, 0.5, 1.0])


def test_axes_compare_by_their_edges():
    assert HistogramAxis(2, 0.0, 1.0) == HistogramAxis([0.0, 0.5, 1.0])
    assert HistogramAxis(2, 0.0, 1.0) != HistogramAxis(2, 0.0, 2.0)
    assert HistogramAxis(2, 0.0, 1.0) != HistogramAxis(4, 0.0, 1.0)


@pytest.mark.parametrize(
    "args",
    [
        (0, 0.0, 1.0),
        (4, 1.0, 1.0),
        (4, 2.0, 1.0),
        (4, 0.0, np.inf),
        ([],),
        ([1.0],),
        ([0.0, 1.0, 1.0],),
        ([0.0, 2.0, 1.0],),
        ([0.0, np.nan, 1.0],),
    ],
)
def test_axis_rejects_invalid_bins(args):
    with pytest.raises(ValueError):
        HistogramAxis(*args)


def test_axis_rejects_edges_with_more_than_one_dimension():
    with pytest.raises(ValueError, match="Expected 1D array"):
        HistogramAxis(np.zeros((2, 2)))


def test_factory_picks_the_class_from_the_number_of_axes():
    axis = HistogramAxis(2, 0.0, 1.0)

    assert isinstance(Histogram(axis), Histogram1D)
    assert isinstance(Histogram(axis, axis), Histogram2D)
    assert isinstance(Histogram(axis, axis, axis), Histogram3D)
    with pytest.raises(ValueError, match="1 to 3 dimensions, got 0"):
        Histogram()
    with pytest.raises(ValueError, match="1 to 3 dimensions, got 4"):
        Histogram(axis, axis, axis, axis)


def test_histogram_rejects_what_is_not_an_axis():
    with pytest.raises(TypeError, match="HistogramAxis"):
        Histogram(HistogramAxis(2, 0.0, 1.0), (2, 0.0, 1.0))
    with pytest.raises(TypeError, match="takes 2 axes, got 1"):
        Histogram2D(HistogramAxis(2, 0.0, 1.0))


def test_new_histogram_is_empty():
    hist = Histogram(HistogramAxis(2, 0.0, 1.0), HistogramAxis([0, 1, 10, 100]))

    assert hist.ndim == 2
    assert hist.shape == (2, 3)
    assert hist.n_outside == 0
    values = hist.values()
    assert values.shape == (2, 3)
    assert values.dtype == np.float64
    assert not values.any()
    assert hist.axes == (HistogramAxis(2, 0.0, 1.0), HistogramAxis([0, 1, 10, 100]))
    assert hist.axis(1) == HistogramAxis([0, 1, 10, 100])
    assert np.array_equal(hist.edges(0), [0.0, 0.5, 1.0])
    assert np.array_equal(hist.centers(1), [0.5, 5.5, 55.0])
    with pytest.raises(IndexError):
        hist.axis(2)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_fill_matches_numpy(ndim):
    rng = np.random.default_rng(ndim)
    all_edges = [
        np.linspace(0.0, 1.0, 11),
        np.array([-1.0, -0.2, 0.0, 0.3, 1.0]),
        np.linspace(-0.5, 0.5, 8),
    ][:ndim]
    samples = [rng.uniform(e[0] - 0.2, e[-1] + 0.2, 20000) for e in all_edges]
    hist = Histogram(*[HistogramAxis(e) for e in all_edges])

    hist.fill(*samples)

    # numpy puts a value on the last edge in the last bin; none of the
    # random samples is on an edge
    expected, _ = np.histogramdd(np.column_stack(samples), bins=all_edges)
    assert np.array_equal(hist.values(), expected)
    assert hist.n_outside == 20000 - expected.sum()
    assert hist.n_outside > 0


def test_fill_excludes_the_last_edge():
    hist = Histogram(HistogramAxis(2, 0.0, 1.0))
    hist.fill([0.0, 0.5, 1.0])

    assert np.array_equal(hist.values(), [1.0, 1.0])
    assert hist.n_outside == 1


def test_fill_counts_nan_as_outside():
    hist = Histogram(HistogramAxis(2, 0.0, 1.0), HistogramAxis(2, 0.0, 1.0))
    hist.fill([0.1, np.nan, 0.1], [0.1, 0.1, np.inf])

    assert hist.values().sum() == 1
    assert hist.n_outside == 2


def test_fill_takes_numbers_and_converts_other_types():
    hist = Histogram(HistogramAxis(4, 0.0, 4.0), HistogramAxis(4, 0.0, 4.0))

    hist.fill(1, 2.5)
    hist.fill([1, 3], (2.5, 0.0))
    hist.fill(np.array([1, 1], dtype=np.int32), np.array([2.5, 2.5], dtype=np.float32))
    # every second element of a larger array
    hist.fill(np.arange(8.0)[::2], np.zeros(8)[::2])

    values = hist.values()
    assert values[1, 2] == 4
    assert values[3, 0] == 1
    assert values[0, 0] == 1
    assert values[2, 0] == 1
    assert values.sum() == 7
    assert hist.n_outside == 2


def test_fill_rejects_wrong_arguments_and_leaves_the_histogram_unchanged():
    hist = Histogram(HistogramAxis(2, 0.0, 1.0), HistogramAxis(2, 0.0, 1.0))

    with pytest.raises(TypeError, match="takes 2 argument"):
        hist.fill([0.1, 0.2])
    with pytest.raises(ValueError, match="same length"):
        hist.fill([0.1, 0.2, 0.3], [0.1, 0.2])
    with pytest.raises(ValueError, match="has 2 dimensions"):
        hist.fill(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises((TypeError, ValueError)):
        hist.fill(["a", "b"], [0.1, 0.2])

    assert not hist.values().any()
    assert hist.n_outside == 0


def test_values_are_a_copy():
    hist = Histogram(HistogramAxis(2, 0.0, 1.0))
    hist.fill(0.1)
    values = hist.values()
    values[:] = 100
    hist.fill(0.1)
    assert np.array_equal(hist.values(), [2.0, 0.0])
    assert np.array_equal(values, [100.0, 100.0])


def test_clear_keeps_the_axes():
    hist = Histogram(HistogramAxis(2, 0.0, 1.0), HistogramAxis(3, 0.0, 1.0))
    hist.fill([0.1, 5.0], [0.1, 0.1])

    hist.clear()

    assert hist.shape == (2, 3)
    assert not hist.values().any()
    assert hist.n_outside == 0


def test_histograms_with_the_same_axes_can_be_added():
    axis = HistogramAxis(2, 0.0, 2.0)
    a = Histogram(axis)
    b = Histogram(HistogramAxis([0.0, 1.0, 2.0]))
    a.fill([0.5, 9.0])
    b.fill([0.5, 1.5, 9.0, 9.0])

    same = a
    a += b

    assert a is same
    assert np.array_equal(a.values(), [2.0, 1.0])
    assert a.n_outside == 3
    assert np.array_equal(b.values(), [1.0, 1.0])


def test_histograms_with_different_axes_cannot_be_added():
    a = Histogram(HistogramAxis(2, 0.0, 2.0))
    b = Histogram(HistogramAxis(2, 0.0, 3.0))
    a.fill(0.5)

    with pytest.raises(ValueError, match="different axes"):
        a += b
    with pytest.raises(TypeError):
        a += Histogram(HistogramAxis(2, 0.0, 2.0), HistogramAxis(2, 0.0, 2.0))
    assert np.array_equal(a.values(), [1.0, 0.0])


def _filled_histogram():
    hist = Histogram(
        HistogramAxis(3, 0.1, 0.7),
        HistogramAxis([0.0, 1.0, 10.0]),
        HistogramAxis(2, -1.0, 1.0),
    )
    rng = np.random.default_rng(3)
    hist.fill(rng.uniform(0, 0.8, 500), rng.uniform(0, 11, 500), rng.uniform(-1, 1, 500))
    return hist


def test_state_file_restores_a_histogram_that_can_be_filled_further(tmp_path):
    hist = _filled_histogram()
    filename = tmp_path / "histogram.aare"

    hist.save_state(filename)
    header = read_state_header(filename)
    assert header["type"] == "Histogram"
    assert len(header["state"]["axes"]) == 3

    loaded = Histogram.load_state(filename)
    assert isinstance(loaded, Histogram3D)
    assert loaded.axes == hist.axes
    assert loaded.n_outside == hist.n_outside
    assert hist.n_outside > 0
    assert np.array_equal(loaded.values(), hist.values())

    loaded.fill(0.2, 0.5, 0.0)
    assert loaded.values().sum() == hist.values().sum() + 1

    assert np.array_equal(
        Histogram3D.from_state_file(filename).values(), hist.values()
    )


def test_load_state_on_a_histogram_replaces_its_axes(tmp_path):
    hist = _filled_histogram()
    filename = tmp_path / "histogram.aare"
    hist.save_state(filename)

    axis = HistogramAxis(10, 0.0, 1.0)
    other = Histogram(axis, axis, axis)
    other.fill(0.5, 0.5, 0.5)
    other.load_state(filename)

    assert other.axes == hist.axes
    assert np.array_equal(other.values(), hist.values())
    assert other.n_outside == hist.n_outside


def test_state_file_of_another_number_of_dimensions_is_rejected(tmp_path):
    filename = tmp_path / "histogram.aare"
    _filled_histogram().save_state(filename)

    axis = HistogramAxis(2, 0.0, 1.0)
    hist = Histogram(axis, axis)
    hist.fill(0.1, 0.1)
    with pytest.raises(RuntimeError, match="has 3 dimensions, expected 2"):
        hist.load_state(filename)
    with pytest.raises(RuntimeError, match="has 3 dimensions, expected 2"):
        Histogram2D.from_state_file(filename)
    assert hist.values().sum() == 1


def test_load_state_rejects_the_state_of_another_class(tmp_path):
    from aare import PixelHistogram

    filename = tmp_path / "pixel_histogram.aare"
    PixelHistogram(rows=2, cols=2, n_bins=4, xmin=0.0, xmax=1.0).save_state(filename)

    with pytest.raises(RuntimeError, match="expected a Histogram"):
        Histogram.load_state(filename)

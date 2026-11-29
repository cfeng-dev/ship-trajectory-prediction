"""Tests for the shared generic position-trajectory export."""

import numpy as np
import pandas as pd
import pytest

from bayestraj.observations import io
from bayestraj.observations.io import export_processed_positions


def test_export_processed_positions_sorts_and_rounds_elapsed_time(tmp_path):
    """A generic position export writes sorted elapsed seconds and x/y only."""
    output_csv = tmp_path / "processed" / "trajectory.csv"

    output_path = export_processed_positions(
        time=[101.24, 100.0, 100.44],
        x=[3.0, 1.0, 2.0],
        y=[-3.0, -1.0, -2.0],
        output_csv=output_csv,
    )

    exported = pd.read_csv(output_path)

    assert output_path == output_csv
    assert exported.columns.tolist() == ["time", "x", "y"]
    assert exported["time"].tolist() == [0.0, 0.4, 1.2]
    np.testing.assert_allclose(exported["x"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(exported["y"], [-1.0, -2.0, -3.0])


def test_position_reader_preserves_source_time_covariance_and_reference(tmp_path):
    path = tmp_path / "positions.csv"
    pd.DataFrame(
        {
            "time": [101.5, 100.0, 100.5],
            "x": [3.0, 1.0, 2.0],
            "y": [6.0, 4.0, 5.0],
            "cov_xx": [4.0, 2.0, 3.0],
            "cov_xy": [0.5, 0.2, 0.3],
            "cov_yy": [9.0, 7.0, 8.0],
            "ground_truth_x": [30.0, 10.0, 20.0],
            "ground_truth_y": [60.0, 40.0, 50.0],
        }
    ).to_csv(path, index=False)

    data = io.read_position_trajectory(path)

    np.testing.assert_array_equal(data.time, [100.0, 100.5, 101.5])
    np.testing.assert_array_equal(data.x, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(data.ground_truth_x, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(
        io.position_measurement_covariances(data)[0], [[2.0, 0.2], [0.2, 7.0]]
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"cov_xx": [1.0, 1.0]},
        {"cov_xx": [1.0, 1.0], "cov_xy": [2.0, 2.0], "cov_yy": [1.0, 1.0]},
        {"cov_xx": [1.0, 1.0], "cov_xy": [0.0, 0.0], "cov_yy": [np.nan, 1.0]},
        {"ground_truth_x": [1.0, 2.0]},
        {"cycle_counter": [1.5, 2.0]},
        {"cycle_counter": [1.0, 1.0]},
        {"cycle_counter": [2.0, 1.0]},
    ],
)
def test_position_reader_rejects_invalid_optional_columns(tmp_path, extra):
    path = tmp_path / "positions.csv"
    pd.DataFrame(
        {"time": [100.0, 100.5], "x": [1.0, 2.0], "y": [3.0, 4.0], **extra}
    ).to_csv(path, index=False)
    with pytest.raises(ValueError):
        io.read_position_trajectory(path)


def test_position_reader_keeps_absent_covariance_distinct_from_zero(tmp_path):
    path = tmp_path / "positions.csv"
    pd.DataFrame({"time": [20.0, 21.0], "x": [1.0, 2.0], "y": [3.0, 4.0]}).to_csv(
        path, index=False
    )
    assert (
        io.position_measurement_covariances(io.read_position_trajectory(path)) is None
    )

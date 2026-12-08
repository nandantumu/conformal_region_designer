import numpy as np

from conformal_region_designer.case_studies.multirotor_experiments.residual_cache import (
    RESIDUAL_ONLY_SCORE_ASSUMPTION,
    load_or_generate_residuals,
    make_residual_only_inputs,
)


def test_residual_cache_reuses_exact_arrays_without_regeneration(tmp_path):
    checkpoint = tmp_path / "predictor.pt"
    checkpoint.write_bytes(b"checkpoint-v1")
    stream = np.arange(8, dtype=np.float32).reshape(4, 2)
    calibration = np.arange(12, dtype=np.float32).reshape(6, 2)
    generation_count = 0

    def generate():
        nonlocal generation_count
        generation_count += 1
        return stream, calibration

    first_stream, first_calibration, first_hit, cache_path = load_or_generate_residuals(
        tmp_path / "cache",
        checkpoint,
        seed=17,
        T=4,
        k_cal=6,
        generate=generate,
    )
    second_stream, second_calibration, second_hit, second_path = (
        load_or_generate_residuals(
            tmp_path / "cache",
            checkpoint,
            seed=17,
            T=4,
            k_cal=6,
            generate=generate,
        )
    )

    assert generation_count == 1
    assert not first_hit
    assert second_hit
    assert cache_path == second_path
    np.testing.assert_array_equal(first_stream, stream)
    np.testing.assert_array_equal(first_calibration, calibration)
    np.testing.assert_array_equal(second_stream, stream)
    np.testing.assert_array_equal(second_calibration, calibration)


def test_residual_cache_invalidates_when_checkpoint_changes(tmp_path):
    checkpoint = tmp_path / "predictor.pt"
    checkpoint.write_bytes(b"checkpoint-v1")
    generation_count = 0

    def generate():
        nonlocal generation_count
        generation_count += 1
        value = float(generation_count)
        return np.full((3, 2), value), np.full((5, 2), value)

    first_stream, _, first_hit, _ = load_or_generate_residuals(
        tmp_path / "cache",
        checkpoint,
        seed=9,
        T=3,
        k_cal=5,
        generate=generate,
    )
    checkpoint.write_bytes(b"checkpoint-v2")
    second_stream, _, second_hit, _ = load_or_generate_residuals(
        tmp_path / "cache",
        checkpoint,
        seed=9,
        T=3,
        k_cal=5,
        generate=generate,
    )

    assert not first_hit
    assert not second_hit
    assert generation_count == 2
    np.testing.assert_array_equal(first_stream, np.ones((3, 2)))
    np.testing.assert_array_equal(second_stream, np.full((3, 2), 2.0))


def test_residual_only_inputs_and_constraint_are_explicit():
    stream = np.array([[1.0, 2.0], [3.0, 4.0]])
    calibration = np.array([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]])

    X_stream, calibration_data = make_residual_only_inputs(stream, calibration)

    np.testing.assert_array_equal(X_stream, np.zeros((2, 1)))
    assert len(calibration_data) == 3
    for index, (x, residual) in enumerate(calibration_data):
        np.testing.assert_array_equal(x, np.zeros(1))
        np.testing.assert_array_equal(residual, calibration[index])
    assert "Input-dependent nonconformity scores require" in (
        RESIDUAL_ONLY_SCORE_ASSUMPTION
    )

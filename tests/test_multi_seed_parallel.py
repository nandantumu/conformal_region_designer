import numpy as np
import pytest

from conformal_region_designer.utils import comparison
from conformal_region_designer.utils.adaptnc_sensitivity import draw_evaluation_seeds


class _RecordingPool:
    requested_workers = None
    terminated = False
    closed = False
    joined = False

    def __init__(self, max_workers):
        type(self).requested_workers = max_workers
        type(self).terminated = False
        type(self).closed = False
        type(self).joined = False

    def imap_unordered(self, function, jobs):
        return reversed([function(job) for job in jobs])

    def terminate(self):
        type(self).terminated = True

    def close(self):
        type(self).closed = True

    def join(self):
        type(self).joined = True


def _seed_summary(**kwargs):
    seed = kwargs["seed"]
    return {"seed": seed, "metric": float(seed)}


def test_run_multi_seed_uses_requested_workers_and_preserves_seed_order(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        comparison,
        "_create_seed_worker_pool",
        lambda max_workers: _RecordingPool(max_workers),
    )
    monkeypatch.setattr(comparison, "print_aggregate_summary", lambda *args: None)

    aggregate = comparison.run_multi_seed(
        _seed_summary,
        output_dir=tmp_path,
        seeds=[3, 1, 2],
        master_seed=7,
        T=10,
        delta=0.9,
        k_cal=5,
        max_workers=4,
    )

    assert _RecordingPool.requested_workers == 4
    assert not _RecordingPool.terminated
    assert _RecordingPool.closed
    assert _RecordingPool.joined
    assert [summary["seed"] for summary in aggregate["per_seed_summaries"]] == [
        3,
        1,
        2,
    ]
    assert aggregate["mean"]["metric"] == 2.0


def test_run_multi_seed_executes_jobs_in_real_worker_processes(monkeypatch, tmp_path):
    monkeypatch.setattr(comparison, "print_aggregate_summary", lambda *args: None)

    aggregate = comparison.run_multi_seed(
        _seed_summary,
        output_dir=tmp_path,
        seeds=[8, 5],
        master_seed=3,
        T=10,
        delta=0.9,
        k_cal=5,
        max_workers=2,
    )

    assert [summary["seed"] for summary in aggregate["per_seed_summaries"]] == [8, 5]


class _InterruptingPool(_RecordingPool):
    def imap_unordered(self, function, jobs):
        del function, jobs
        raise KeyboardInterrupt


def test_run_multi_seed_terminates_and_joins_workers_on_ctrl_c(monkeypatch, tmp_path):
    monkeypatch.setattr(
        comparison,
        "_create_seed_worker_pool",
        lambda max_workers: _InterruptingPool(max_workers),
    )

    with pytest.raises(SystemExit) as exit_info:
        comparison.run_multi_seed(
            _seed_summary,
            output_dir=tmp_path,
            seeds=[1, 2, 3],
            master_seed=0,
            T=1,
            delta=0.9,
            k_cal=1,
            max_workers=2,
        )

    assert exit_info.value.code == 130
    assert _InterruptingPool.terminated
    assert not _InterruptingPool.closed
    assert _InterruptingPool.joined
    assert not (tmp_path / "aggregate_summary.json").exists()


def test_serial_multi_seed_exits_cleanly_on_ctrl_c(tmp_path):
    def interrupting_seed(**kwargs):
        del kwargs
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exit_info:
        comparison.run_multi_seed(
            interrupting_seed,
            output_dir=tmp_path,
            seeds=[1],
            master_seed=0,
            T=1,
            delta=0.9,
            k_cal=1,
            max_workers=1,
        )

    assert exit_info.value.code == 130
    assert not (tmp_path / "aggregate_summary.json").exists()


@pytest.mark.parametrize("max_workers", [0, -1, 1.5, True])
def test_run_multi_seed_rejects_invalid_worker_counts(tmp_path, max_workers):
    with pytest.raises(ValueError, match="positive integer"):
        comparison.run_multi_seed(
            _seed_summary,
            output_dir=tmp_path,
            seeds=[1],
            master_seed=0,
            T=1,
            delta=0.9,
            k_cal=1,
            max_workers=max_workers,
        )


def test_evaluation_seeds_match_paper_and_exclude_pilot_or_duplicate_runs():
    original = np.random.default_rng(0).integers(0, 100_000, size=50).tolist()
    assert draw_evaluation_seeds(50, 0) == original
    custom = draw_evaluation_seeds(10_000, 7)
    assert len(set(custom)) == len(custom)
    assert set(custom).isdisjoint({0, 1, 2})
    assert custom == draw_evaluation_seeds(10_000, 7)

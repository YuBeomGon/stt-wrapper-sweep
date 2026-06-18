"""LLM-loop harness tests — record paths + fail-fast guards (GPU-free, fake transcribe)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from sweep import llm_loop
from sweep.search_space import BEST_ANCHOR
from sweep.transcribe import ChannelHyp

_COUNTS = (("d1", 2), ("d2", 1))  # 3-file fake eval-of-record


def _fake_transcribe(engine, wav, date, channel, opts, *, stem=None):
    seg = SimpleNamespace(text="안녕", start=0.0, end=1.0, logprob=-0.1, no_speech_prob=0.0)
    return ChannelHyp(
        stem=stem, date=date, channel=channel,
        text="안녕하세요 고객님 보험 상담입니다", segments=[seg], rtf=0.01, audio_sec=300.0,
    )


def _setup(tmp_path, monkeypatch, counts=_COUNTS, backend="judge"):
    lines = ["date\tstem\tchannel\twav_path\tref_path\taudio_sec"]
    for date, n in counts:
        for i in range(n):
            ref = tmp_path / f"{date}_{i}.txt"
            ref.write_text("안녕하세요 고객님 보험 상담입니다", encoding="utf-8")
            lines.append(f"{date}\tstem{i}\tl\t/nope/{date}_{i}.wav\t{ref}\t300.0")
    man = tmp_path / "manifest.tsv"
    man.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("MANIFEST_PATH", str(man))
    monkeypatch.setenv("EXPERIMENTS_DIR", str(tmp_path / "exp"))
    monkeypatch.setenv("CER_BACKEND", backend)
    monkeypatch.setenv("EVAL_EXPECTED_COUNTS", ",".join(f"{d}:{n}" for d, n in _COUNTS))
    monkeypatch.setenv("AUDIO_PROFILE", "0")  # fake wavs aren't readable; profiler off here
    monkeypatch.delenv("ALIGN_SUPPORTED", raising=False)


def _eval(run_id="iter000", note="t"):
    return llm_loop.evaluate_config(
        dict(BEST_ANCHOR), run_id=run_id, note=note,
        engine=object(), transcribe_fn=_fake_transcribe,
    )


def test_smoke_records_full_experiment(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    m = _eval()
    # multi-faceted metrics present
    for k in ("cer_micro", "cer_macro", "cer_by_date", "cer_dist", "edit_breakdown",
              "jiwer_corpus_ref", "timing", "n_by_date", "audio_summary",
              "segment_confidence", "scorecard"):
        assert k in m
    assert m["scorecard"]["version"] == 1
    assert "robust_cer" in m["scorecard"]
    assert m["n_by_date"] == {"d1": 2, "d2": 1}
    # segment confidence is exact/ref-free (works even with audio profiling off)
    assert m["segment_confidence"]["n_segments"] == 3
    assert "seg" in m["worst_files"][0] and "audio" in m["worst_files"][0]
    base = llm_loop.experiments_dir()
    run = base / "iter000"
    assert (run / "config.json").exists()
    assert (run / "metrics.json").exists()
    assert (run / "per_file.tsv").exists()
    assert (run / "segments.tsv").exists()
    assert len(list((run / "srt").glob("*.srt"))) == 3
    assert (run / "record_status.json").exists()  # completion marker
    assert (base / "best.json").exists()
    assert (base / "journal.md").exists()
    assert sum(1 for _ in (base / "ledger.jsonl").open()) == 1
    # effective (anchor-filled) params recorded for reproducibility
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert "effective_params" in cfg and len(cfg["effective_params"]) == len(BEST_ANCHOR)
    # each run links to the shared dataset audio profile
    assert cfg["audio_profile_ref"].endswith("audio_profile.json")


def test_duplicate_run_id_rejected(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _eval()
    with pytest.raises(FileExistsError):
        _eval()  # same run_id, must not overwrite


def test_bad_run_id_rejected(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        _eval(run_id="../evil")


def test_non_judge_backend_rejected(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, backend="jiwer")
    with pytest.raises(RuntimeError):
        _eval()


def test_bad_count_rejected(tmp_path, monkeypatch):
    # manifest has 2+1 files but we claim 5+5 expected -> fail-fast
    _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("EVAL_EXPECTED_COUNTS", "d1:5,d2:5")
    with pytest.raises(RuntimeError):
        _eval()


def test_failed_eval_is_retryable(tmp_path, monkeypatch):
    """A mid-eval crash must not brick the run_id: no run_dir, no ledger, no staging left."""
    _setup(tmp_path, monkeypatch)
    base = llm_loop.experiments_dir()

    def boom(*a, **k):
        raise RuntimeError("transcribe blew up")

    with pytest.raises(RuntimeError, match="blew up"):
        llm_loop.evaluate_config(
            dict(BEST_ANCHOR), run_id="iter000", note="t",
            engine=object(), transcribe_fn=boom,
        )
    assert not (base / "iter000").exists()          # never promoted
    assert not (base / ".staging-iter000").exists() # staging cleaned up on failure
    assert not (base / "ledger.jsonl").exists()     # no orphan ledger entry

    # retry with the SAME run_id now succeeds (good transcribe), clearing any stale staging
    m = llm_loop.evaluate_config(
        dict(BEST_ANCHOR), run_id="iter000", note="retry",
        engine=object(), transcribe_fn=_fake_transcribe,
    )
    assert m["run_id"] == "iter000"
    assert (base / "iter000" / "config.json").exists()
    assert not (base / ".staging-iter000").exists()


def _ledger_lines(base):
    led = base / "ledger.jsonl"
    return [line for line in led.read_text().splitlines() if line.strip()] if led.exists() else []


def test_finalize_failure_is_healed_on_retry(tmp_path, monkeypatch):
    """Promote succeeds but finalize crashes: run dir exists w/o marker -> same run_id
    retry heals it from disk (no re-eval, no duplicate ledger line)."""
    _setup(tmp_path, monkeypatch)
    base = llm_loop.experiments_dir()
    run = base / "iter000"

    orig = llm_loop._update_best

    def boom(*a, **k):
        raise RuntimeError("best write failed")

    monkeypatch.setattr(llm_loop, "_update_best", boom)
    with pytest.raises(RuntimeError, match="best write failed"):
        _eval()
    # promoted artifacts present, but NOT committed and best missing
    assert (run / "metrics.json").exists()
    assert not (run / "record_status.json").exists()
    assert not (base / "best.json").exists()
    assert len(_ledger_lines(base)) == 1  # ledger line already appended

    # retry with the SAME run_id, finalize now healthy -> heal & return, no dup ledger
    monkeypatch.setattr(llm_loop, "_update_best", orig)
    m = _eval()
    assert m["run_id"] == "iter000"
    assert (run / "record_status.json").exists()  # now committed
    assert (base / "best.json").exists()
    assert len(_ledger_lines(base)) == 1  # NOT duplicated


def test_summary_reconciles_unfinalized_run(tmp_path, monkeypatch):
    """--summary heals a promoted-but-unfinalized run without an explicit retry."""
    _setup(tmp_path, monkeypatch)
    base = llm_loop.experiments_dir()
    run = base / "iter000"
    orig = llm_loop._update_best

    def boom(*a, **k):
        raise RuntimeError("best write failed")

    monkeypatch.setattr(llm_loop, "_update_best", boom)
    with pytest.raises(RuntimeError):
        _eval()
    assert not (run / "record_status.json").exists()

    monkeypatch.setattr(llm_loop, "_update_best", orig)
    llm_loop._print_summary()
    assert (run / "record_status.json").exists()  # reconciled
    assert len(_ledger_lines(base)) == 1


def test_best_updates_only_on_improvement(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _eval(run_id="iter000")
    best = json.loads((llm_loop.experiments_dir() / "best.json").read_text(encoding="utf-8"))
    assert best["run_id"] == "iter000"


def test_best_update_requires_noise_threshold(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    base = llm_loop.experiments_dir()
    noise_dir = base.parent / "noise_check"
    noise_dir.mkdir(parents=True)
    (noise_dir / "noise_floor.json").write_text(
        json.dumps({"threshold": 0.001}, ensure_ascii=False),
        encoding="utf-8",
    )
    first = {
        "run_id": "iter000", "note": "seed", "cer_micro": 0.1000,
        "cer_by_date": {"d1": 0.1}, "timing": {"rtf_mean": 0.1},
    }
    small_gain = {
        "run_id": "iter001", "note": "tiny", "cer_micro": 0.0995,
        "cer_by_date": {"d1": 0.0995}, "timing": {"rtf_mean": 0.1},
    }
    big_gain = {
        "run_id": "iter002", "note": "real", "cer_micro": 0.0988,
        "cer_by_date": {"d1": 0.0988}, "timing": {"rtf_mean": 0.1},
    }

    llm_loop._update_best(first, {"p": 1})
    llm_loop._update_best(small_gain, {"p": 2})
    best = json.loads((base / "best.json").read_text(encoding="utf-8"))
    assert best["run_id"] == "iter000"
    near = [json.loads(line) for line in (base / "near_best.jsonl").read_text(encoding="utf-8").splitlines()]
    assert near[0]["run_id"] == "iter001"
    assert near[0]["band"] == "NOISE"

    llm_loop._update_best(big_gain, {"p": 3})
    best = json.loads((base / "best.json").read_text(encoding="utf-8"))
    assert best["run_id"] == "iter002"
    assert best["best_update"]["band"] == "MEANINGFUL"


def test_experiments_are_isolated(tmp_path, monkeypatch):
    """Each experiment campaign has its own ledger/best/run dirs; same run_id can coexist."""
    _setup(tmp_path, monkeypatch)
    root = llm_loop.experiments_root()

    monkeypatch.setenv("EXPERIMENT_NAME", "expA")
    _eval(run_id="iter000", note="A")
    monkeypatch.setenv("EXPERIMENT_NAME", "expB")
    _eval(run_id="iter000", note="B")  # same run_id, different campaign -> no collision

    assert (root / "expA" / "iter000" / "metrics.json").exists()
    assert (root / "expB" / "iter000" / "metrics.json").exists()
    assert sorted(llm_loop.list_experiments()) == ["expA", "expB"]
    # ledgers are separate, one line each
    assert len(_ledger_lines(root / "expA")) == 1
    assert len(_ledger_lines(root / "expB")) == 1


def test_bad_experiment_name_rejected(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("EXPERIMENT_NAME", "../evil")
    with pytest.raises(ValueError):
        _eval()


def test_summary_prints_best(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch)
    _eval()
    capsys.readouterr()
    llm_loop._print_summary()
    out = capsys.readouterr().out
    assert "BEST:" in out and "iter000" in out

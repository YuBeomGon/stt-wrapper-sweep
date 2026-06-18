"""Step 1 DoD: manifest schema + pairing/drop logging (synthetic data, no real audio)."""

from __future__ import annotations

import wave
from pathlib import Path


from sweep.build_manifest import COLUMNS, build_rows, read_manifest, write_manifest
from sweep.config import load_config


def _write_wav(path: Path, seconds: float = 1.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * n)


def _cfg(tmp_path: Path, monkeypatch):
    wav_root = tmp_path / "wav"
    ref_root = tmp_path / "ref"
    monkeypatch.setenv("WAV_ROOT", str(wav_root))
    monkeypatch.setenv("REF_ROOT", str(ref_root))
    monkeypatch.setenv("MANIFEST_PATH", str(tmp_path / "manifest.tsv"))
    monkeypatch.setenv("MANIFEST_DATES", "20250704|20250715|20250813")
    monkeypatch.setenv("CHANNELS", "l|r")  # exercise both channels in this fixture
    return load_config(), wav_root, ref_root


def _make_dataset(wav_root: Path, ref_root: Path):
    # date -> list of (stem, channels_with_wav, channels_with_ref)
    plan = {
        "20250704": [("s1", ["l", "r"], ["l", "r"]), ("s2", [], ["l"])],   # s2 ref has no wav
        "20250715": [("s3", ["l"], ["l"])],
        "20250813": [("s4", ["l", "r"], ["l", "r"])],
    }
    for date, items in plan.items():
        date_ref = ref_root / f"AIG_녹취반출_{date}"
        date_wav = wav_root / f"AIG_녹취반출_{date}"
        date_ref.mkdir(parents=True, exist_ok=True)
        for stem, wav_chs, ref_chs in items:
            for ch in ref_chs:
                (date_ref / f"{stem}_{ch}.txt").write_text("정답 텍스트", encoding="utf-8")
            for ch in wav_chs:
                _write_wav(date_wav / f"{stem}_{ch}.wav", seconds=1.0)


def test_manifest_schema_and_rows(tmp_path, monkeypatch):
    cfg, wav_root, ref_root = _cfg(tmp_path, monkeypatch)
    _make_dataset(wav_root, ref_root)

    out = write_manifest(cfg)
    assert out.exists()

    rows = read_manifest(out)
    assert len(rows) > 0

    # header schema
    header = out.read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert tuple(header) == COLUMNS

    # all 3 dates present
    assert {r.date for r in rows} == {"20250704", "20250715", "20250813"}

    # paired rows: s1(l,r)=2, s3(l)=1, s4(l,r)=2 -> 5 ; s2 dropped (no wav)
    assert len(rows) == 5
    assert all(r.audio_sec > 0 for r in rows)
    assert all(r.channel in ("l", "r") for r in rows)


def test_unpaired_ref_is_dropped_and_counted(tmp_path, monkeypatch):
    cfg, wav_root, ref_root = _cfg(tmp_path, monkeypatch)
    _make_dataset(wav_root, ref_root)
    rows, summary = build_rows(cfg)
    assert summary["20250704"]["ref_no_wav"] == 1  # s2_l has ref but no wav
    stems = {(r.date, r.stem) for r in rows}
    assert ("20250704", "s2") not in stems

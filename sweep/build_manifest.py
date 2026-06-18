"""Build ``sweep/data/manifest.tsv`` from the 3 date folders.

Canonical spec (sweep_design.md §2 / impl §1): for each date, pair ``<id>_l.wav`` /
``<id>_r.wav`` with a same-stem ``.txt`` ref; channel = speaker (l/r), transcribed and
evaluated separately.  Drop unpaired files but LOG the count (no silent drops).

Real disk layout differs from the canonical "one folder" assumption: WAVs live under
``WAV_ROOT`` (a flat input dir) and refs under ``REF_ROOT/<date-folder>``.  Both roots
are env-configurable (config.py).  The pairing logic is the same either way: a row is
emitted only when both a ``{stem}_{channel}.wav`` and a ``{stem}_{channel}.txt`` exist.

TSV columns: date  stem  channel  wav_path  ref_path  audio_sec
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from sweep.config import Config, load_config

log = logging.getLogger("sweep.build_manifest")

COLUMNS = ("date", "stem", "channel", "wav_path", "ref_path", "audio_sec")
_CHANNELS = ("l", "r")


@dataclass
class ManifestRow:
    date: str
    stem: str
    channel: str
    wav_path: str
    ref_path: str
    audio_sec: float


def _date_dir(root_str: str, date: str) -> Path:
    """Locate the per-date subfolder under a root (tolerates name variants)."""
    root = Path(root_str)
    candidates = [
        root / f"AIG_녹취반출_{date}",
        root / date,
    ]
    for c in candidates:
        if c.is_dir():
            return c
    # fall back: any subdir whose name ends with the date
    if root.is_dir():
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and sub.name.endswith(date):
                return sub
    return candidates[0]


def _audio_seconds(wav_path: Path) -> float:
    try:
        info = sf.info(str(wav_path))
        if info.samplerate:
            return float(info.frames) / float(info.samplerate)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not read audio info for %s: %s", wav_path, exc)
    return 0.0


def build_rows(cfg: Config | None = None) -> tuple[list[ManifestRow], dict[str, dict[str, int]]]:
    """Walk the 3 dates, returning (rows, per-date drop/count summary)."""
    cfg = cfg or load_config()
    channels = tuple(cfg.channels)
    rows: list[ManifestRow] = []
    summary: dict[str, dict[str, int]] = {}

    for date in cfg.dates:
        ref_dir = _date_dir(cfg.ref_root, date)
        wav_dir = _date_dir(cfg.wav_root, date)
        counts = {"paired": 0, "ref_no_wav": 0}

        # index refs in this date's folder by (stem, channel), swept channels only
        ref_index: dict[tuple[str, str], Path] = {}
        if ref_dir.is_dir():
            for txt in sorted(ref_dir.glob("*.txt")):
                stem, channel = _split_channel(txt.stem)
                if channel is None or channel not in channels:
                    continue
                ref_index[(stem, channel)] = txt
        else:
            log.warning("[%s] ref dir not found: %s", date, ref_dir)

        # pair each ref with a wav of the same stem+channel (per-date wav subfolder)
        for (stem, channel), ref_path in sorted(ref_index.items()):
            wav_path = wav_dir / f"{stem}_{channel}.wav"
            if not wav_path.is_file():
                counts["ref_no_wav"] += 1
                log.info("[%s] DROP ref (no wav): %s_%s", date, stem, channel)
                continue
            rows.append(
                ManifestRow(
                    date=date,
                    stem=stem,
                    channel=channel,
                    wav_path=str(wav_path),
                    ref_path=str(ref_path),
                    audio_sec=round(_audio_seconds(wav_path), 3),
                )
            )
            counts["paired"] += 1

        summary[date] = counts

    return rows, summary


def _split_channel(stem: str) -> tuple[str, str | None]:
    for ch in _CHANNELS:
        if stem.endswith(f"_{ch}"):
            return stem[: -(len(ch) + 1)], ch
    return stem, None


def write_manifest(cfg: Config | None = None) -> Path:
    """Build and write the manifest TSV; returns its path."""
    cfg = cfg or load_config()
    rows, summary = build_rows(cfg)

    out = Path(cfg.manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(COLUMNS)]
    for r in rows:
        lines.append(
            "\t".join(
                [r.date, r.stem, r.channel, r.wav_path, r.ref_path, f"{r.audio_sec:.3f}"]
            )
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # human summary
    print(f"manifest -> {out}  ({len(rows)} rows)")
    for date, counts in summary.items():
        date_rows = [r for r in rows if r.date == date]
        total_sec = sum(r.audio_sec for r in date_rows)
        print(
            f"  {date}: files={counts['paired']} "
            f"total_audio_sec={total_sec:.1f}  "
            f"dropped(ref_no_wav={counts['ref_no_wav']})"
        )
    return out


def read_manifest(path: str | Path) -> list[ManifestRow]:
    """Parse a manifest TSV back into rows (used by run_sweep)."""
    rows: list[ManifestRow] = []
    text = Path(path).read_text(encoding="utf-8").splitlines()
    if not text:
        return rows
    header = text[0].split("\t")
    if tuple(header) != COLUMNS:
        raise ValueError(f"unexpected manifest columns: {header}")
    for line in text[1:]:
        if not line.strip():
            continue
        date, stem, channel, wav_path, ref_path, audio_sec = line.split("\t")
        rows.append(
            ManifestRow(
                date=date,
                stem=stem,
                channel=channel,
                wav_path=wav_path,
                ref_path=ref_path,
                audio_sec=float(audio_sec),
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    write_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())

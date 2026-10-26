"""Create a small, reviewable SADA pilot sample from local metadata and WAV files."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any


def field(row: dict[str, str], *names: str) -> str:
    values = {key.casefold(): value for key, value in row.items() if key}
    for name in names:
        value = values.get(name.casefold(), "")
        if value and value.strip():
            return value.strip()
    return ""


def label_is(value: str, target: str) -> bool:
    return value.split("--", maxsplit=1)[0].strip().casefold() == target.casefold()


def extract_segment(source: Path, target: Path, start_s: float, end_s: float) -> None:
    with wave.open(str(source), "rb") as reader:
        params = reader.getparams()
        start_frame = int(start_s * params.framerate)
        end_frame = int(end_s * params.framerate)
        if end_frame <= start_frame or start_frame >= params.nframes:
            raise ValueError(f"Invalid segment boundaries for {source}: {start_s}–{end_s}")
        reader.setpos(start_frame)
        frames = reader.readframes(min(end_frame, params.nframes) - start_frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(frames)


def candidate_rows(
    metadata_path: Path,
    audio_root: Path,
    min_duration: float,
    max_duration: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    with metadata_path.open(encoding="utf-8-sig", newline="") as metadata:
        for line_number, row in enumerate(csv.DictReader(metadata), start=2):
            dialect = field(row, "SpeakerDialect", "speaker_dialect", "dialect")
            environment = field(row, "Environment", "environment")
            speaker = field(row, "Speaker", "speaker", "speaker_id")
            if not label_is(dialect, "Najdi") or not label_is(environment, "Clean"):
                continue
            if "more than one" in speaker.casefold() or "أكثر من متحدث" in speaker:
                continue
            source_name = field(row, "FileName", "filename", "audio_path", "audio_filepath")
            segment_id = field(row, "SegmentID", "segment_id", "id")
            try:
                start_s = float(field(row, "SegmentStart", "segment_start", "start_s", "start"))
                end_s = float(field(row, "SegmentEnd", "segment_end", "end_s", "end"))
            except ValueError as error:
                raise ValueError(f"{metadata_path}:{line_number}: invalid segment boundaries") from error
            duration = end_s - start_s
            reference = field(row, "GroundTruthText", "ground_truth_text", "raw_text", "text", "ProcessedText")
            if not source_name or not segment_id or not reference or not min_duration <= duration <= max_duration:
                continue
            source = (audio_root / source_name).resolve()
            if not source.is_relative_to(audio_root.resolve()):
                raise ValueError(f"{metadata_path}:{line_number}: audio path escapes --audio-root")
            candidates.append(
                {
                    "id": segment_id,
                    "source": source,
                    "source_name": source_name,
                    "start_s": start_s,
                    "end_s": end_s,
                    "reference_text": reference,
                }
            )
    if not candidates:
        raise ValueError("No rows matched Najdi, Clean, single-speaker, and duration filters")
    return candidates


def choose_sample(
    candidates: list[dict[str, Any]],
    count: int,
    max_source_files: int,
    per_source_file: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        grouped[row["source_name"]].append(row)
    rng = random.Random(seed)
    source_names = list(grouped)
    rng.shuffle(source_names)
    source_names.sort(key=lambda name: len(grouped[name]), reverse=True)
    source_names = source_names[:max_source_files]
    for rows in grouped.values():
        rng.shuffle(rows)

    selected: list[dict[str, Any]] = []
    while len(selected) < count:
        added = False
        for source_name in source_names:
            rows = grouped[source_name]
            already_selected = sum(row["source_name"] == source_name for row in selected)
            if rows and already_selected < per_source_file and len(selected) < count:
                selected.append(rows.pop())
                added = True
        if not added:
            break
    if len(selected) < count:
        raise ValueError(
            f"Only {len(selected)} clips matched across at most {max_source_files} audio files; "
            "increase --max-source-files or --per-source-file"
        )
    return selected


def create_sample(args: argparse.Namespace) -> None:
    rows = candidate_rows(args.metadata, args.audio_root, args.min_duration, args.max_duration)
    selected = choose_sample(rows, args.count, args.max_source_files, args.per_source_file, args.seed)
    output_dir = args.output_dir.resolve()
    clip_dir = output_dir / "clips"
    review_path = output_dir / "review.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    with review_path.open("w", encoding="utf-8-sig", newline="") as review:
        writer = csv.DictWriter(
            review,
            fieldnames=["id", "audio_path", "reference_text", "source_file", "start_s", "end_s", "review_status"],
        )
        writer.writeheader()
        for row in selected:
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", row["id"])
            clip_path = clip_dir / f"{safe_id}.wav"
            extract_segment(row["source"], clip_path, row["start_s"], row["end_s"])
            writer.writerow(
                {
                    "id": safe_id,
                    "audio_path": clip_path.relative_to(output_dir).as_posix(),
                    "reference_text": row["reference_text"],
                    "source_file": row["source_name"],
                    "start_s": row["start_s"],
                    "end_s": row["end_s"],
                    "review_status": "review_required",
                }
            )
    print(f"Wrote {len(selected)} clips and transcript review sheet: {review_path}")
    print("Listen to every clip, correct reference_text if needed, and set review_status to verified.")


def finalize_review(review_path: Path, output_dir: Path) -> None:
    manifest_path = output_dir / "manifest.jsonl"
    seen_ids: set[str] = set()
    rows: list[dict[str, str]] = []
    with review_path.open(encoding="utf-8-sig", newline="") as review:
        for line_number, row in enumerate(csv.DictReader(review), start=2):
            item_id = row.get("id", "").strip()
            audio_path = row.get("audio_path", "").strip()
            reference = row.get("reference_text", "").strip()
            status = row.get("review_status", "").strip().casefold()
            if not item_id or item_id in seen_ids:
                raise ValueError(f"{review_path}:{line_number}: missing or duplicate id {item_id!r}")
            if status != "verified":
                raise ValueError(f"{review_path}:{line_number}: mark the transcript verified after listening")
            if not reference:
                raise ValueError(f"{review_path}:{line_number}: reference_text is empty")
            if not (output_dir / audio_path).is_file():
                raise FileNotFoundError(f"{review_path}:{line_number}: missing clip {audio_path}")
            seen_ids.add(item_id)
            rows.append({"id": item_id, "audio_path": audio_path, "reference_text": reference})
    if not rows:
        raise ValueError(f"No reviewed rows in {review_path}")
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for row in rows:
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote verified evaluation manifest: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser("sample", help="extract a deterministic, reviewable Najdi sample")
    sample.add_argument("--metadata", type=Path, required=True, help="SADA CSV with transcript and segment fields")
    sample.add_argument("--audio-root", type=Path, required=True, help="Root containing SADA source WAV files")
    sample.add_argument("--output-dir", type=Path, required=True)
    sample.add_argument("--count", type=int, default=40)
    sample.add_argument("--seed", type=int, default=32)
    sample.add_argument("--min-duration", type=float, default=3.0)
    sample.add_argument("--max-duration", type=float, default=15.0)
    sample.add_argument("--max-source-files", type=int, default=12)
    sample.add_argument("--per-source-file", type=int, default=5)
    sample.set_defaults(func=create_sample)

    finalize = subparsers.add_parser("finalize", help="write the evaluation manifest after transcript review")
    finalize.add_argument("--review-csv", type=Path, required=True)
    finalize.add_argument("--output-dir", type=Path, required=True)
    finalize.set_defaults(func=lambda args: finalize_review(args.review_csv, args.output_dir))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

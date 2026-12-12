"""Thmanyah YouTube podcasts -> audio chunks -> STT comparison report (task 3.2).

Stages (run in order; each one resumes where it stopped):
  list      channel video list -> <out>/videos.jsonl            (yt-dlp, metadata only)
  download  audio of the selected videos -> <out>/audio/*.wav   (16 kHz mono)
  segment   cut each file at silences into <= --max-chunk s     -> <out>/chunks/, <out>/segments.jsonl
  report    compare the transcripts of every model              -> <out>/report.md, report.json

Transcription runs per model, in that model's own venv: podcast_stt/transcribe.py.
Needs yt-dlp and ffmpeg on PATH. Audio stays in the git-ignored outputs/ folder.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from stt import edit_distance, normalize_arabic  # noqa: E402  (shared Arabic normalizer of the 3.2 STT pipeline)

CHANNEL = "https://www.youtube.com/@thmanyah/videos"
SR = 16000


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------- list


def cmd_list(args: argparse.Namespace) -> None:
    rows: list[dict] = []
    for url in args.channel:
        out = subprocess.run(
            ["yt-dlp", "--flat-playlist", "--print", "%(.{id,title,duration})j", url],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for line in out.splitlines():
            row = json.loads(line)
            row["duration"] = float(row.get("duration") or 0)
            row["url"] = f"https://www.youtube.com/watch?v={row['id']}"
            row["source"] = url
            rows.append(row)
    write_jsonl(args.out / "videos.jsonl", rows)
    hours = sum(r["duration"] for r in rows) / 3600
    print(f"{len(rows)} videos, {hours:.1f} h -> {args.out / 'videos.jsonl'}")


def select_videos(args: argparse.Namespace) -> list[dict]:
    rows = read_jsonl(args.out / "videos.jsonl")
    if not rows:
        sys.exit(f"Run the list stage first: no {args.out / 'videos.jsonl'}")
    if args.ids:
        wanted = set(args.ids.split(","))
        return [r for r in rows if r["id"] in wanted]
    rows = [r for r in rows if args.min_duration <= r["duration"] <= args.max_duration]
    if args.order == "longest":
        rows.sort(key=lambda r: -r["duration"])
    elif args.order == "shortest":
        rows.sort(key=lambda r: r["duration"])
    return rows[: args.limit] if args.limit else rows


# ---------------------------------------------------------------- download


def cmd_download(args: argparse.Namespace) -> None:
    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    videos = select_videos(args)
    print(f"{len(videos)} videos selected, {sum(v['duration'] for v in videos) / 3600:.1f} h")
    failed = []
    for i, video in enumerate(videos, 1):
        target = audio_dir / f"{video['id']}.wav"
        if target.is_file():
            continue
        print(f"[{i}/{len(videos)}] {video['id']} {video['title'][:60]}", flush=True)
        result = subprocess.run(
            [
                "yt-dlp",
                "--quiet",
                "--no-progress",
                "-f",
                "bestaudio",
                "-x",
                "--audio-format",
                "wav",
                "--postprocessor-args",
                f"ffmpeg:-ar {SR} -ac 1",
                "-o",
                str(audio_dir / "%(id)s.%(ext)s"),
                video["url"],
            ],
            check=False,
        )
        if result.returncode != 0:
            failed.append(video["id"])
        time.sleep(args.sleep)
    if failed:
        print(f"{len(failed)} failed (rerun to retry): {','.join(failed)}")


# ---------------------------------------------------------------- segment


def silences(wav: Path, noise_db: float, min_silence: float) -> list[tuple[float, float]]:
    """Silent stretches from ffmpeg silencedetect, as (start, end) seconds."""
    log = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(wav),
            "-af",
            f"silencedetect=n={noise_db}dB:d={min_silence}",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    return list(zip(starts, ends))


def duration_of(wav: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return float(out.strip())


def cut_points(
    total: float, quiet: list[tuple[float, float]], max_chunk: float, min_chunk: float
) -> list[tuple[float, float]]:
    """Greedy: end each chunk at the last silence midpoint before max_chunk; hard cut if there is none."""
    mids = [(s + e) / 2 for s, e in quiet]
    spans, start = [], 0.0
    while total - start > max_chunk:
        options = [m for m in mids if start + min_chunk <= m <= start + max_chunk]
        end = options[-1] if options else start + max_chunk
        spans.append((start, end))
        start = end
    if total - start >= 0.3:
        spans.append((start, total))
    return spans


def cmd_segment(args: argparse.Namespace) -> None:
    chunk_dir = args.out / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for video in select_videos(args):
        wav = args.out / "audio" / f"{video['id']}.wav"
        if not wav.is_file():
            continue
        total = duration_of(wav)
        spans = cut_points(total, silences(wav, args.noise_db, args.min_silence), args.max_chunk, args.min_chunk)
        for k, (start, end) in enumerate(spans):
            chunk = chunk_dir / video["id"] / f"{video['id']}_{k:04d}.wav"
            if not chunk.is_file():
                chunk.parent.mkdir(exist_ok=True)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        f"{start:.3f}",
                        "-to",
                        f"{end:.3f}",
                        "-i",
                        str(wav),
                        str(chunk),
                    ],
                    check=True,
                )
            rows.append(
                {
                    "id": chunk.stem,
                    "video_id": video["id"],
                    "audio_path": str(chunk.relative_to(args.out)),
                    "start": round(start, 3),
                    "end": round(end, 3),
                }
            )
        print(f"{video['id']}: {total / 60:.1f} min -> {len(spans)} chunks")
    write_jsonl(args.out / "segments.jsonl", rows)
    print(f"{len(rows)} chunks -> {args.out / 'segments.jsonl'}")


# ---------------------------------------------------------------- report


def longest_repeat(words: list[str]) -> int:
    """Longest run of one repeated word: a sign of a decoding loop (hallucination)."""
    return max((len(list(g)) for _, g in itertools.groupby(words)), default=0)


def cer(ref: str, hyp: str) -> tuple[int, int]:
    r, h = normalize_arabic(ref).replace(" ", ""), normalize_arabic(hyp).replace(" ", "")
    return edit_distance(list(r), list(h)), len(r)


def cmd_report(args: argparse.Namespace) -> None:
    segments = {s["id"]: s for s in read_jsonl(args.out / "segments.jsonl")}
    models = {}
    for path in sorted((args.out / "transcripts").glob("*.jsonl")):
        rows = {r["id"]: r for r in read_jsonl(path) if r["id"] in segments}
        if rows:
            models[path.stem] = rows
    if not models:
        sys.exit("No transcripts yet: run podcast_stt/transcribe.py first")
    common = sorted(set.intersection(*(set(m) for m in models.values())))
    audio_s = sum(segments[i]["end"] - segments[i]["start"] for i in common)
    refs = {r["id"]: r["reference_text"] for r in read_jsonl(args.reference)} if args.reference else {}

    stats = {}
    for name, rows in models.items():
        texts = [rows[i]["text"] for i in common]
        words = [normalize_arabic(t).split() for t in texts]
        row = {
            "chunks": len(common),
            "empty": sum(not w for w in words),
            "loops": sum(longest_repeat(w) >= 6 for w in words),
            "chars_per_s": round(sum(len("".join(w)) for w in words) / audio_s, 2) if audio_s else 0,
            "rtf": round(sum(rows[i]["seconds"] for i in common) / audio_s, 3) if audio_s else 0,
        }
        if refs:
            e = n = 0
            for i in common:
                if i in refs:
                    de, dn = cer(refs[i], rows[i]["text"])
                    e, n = e + de, n + dn
            row["cer_vs_reference"] = round(e / n, 4) if n else None
        stats[name] = row

    # Agreement without references: CER of each model against each other model on the same chunks.
    names = list(models)
    pair = {}
    for a, b in itertools.permutations(names, 2):
        e = n = 0
        for i in common:
            de, dn = cer(models[a][i]["text"], models[b][i]["text"])
            e, n = e + de, n + dn
        pair[(a, b)] = e / n if n else 0.0
    for a in names:
        others = [pair[(b, a)] for b in names if b != a]
        stats[a]["mean_cer_vs_others"] = round(sum(others) / len(others), 4) if others else None

    order = sorted(names, key=lambda m: (stats[m].get("cer_vs_reference") or 9, stats[m]["mean_cer_vs_others"] or 9))
    lines = [
        "# Thmanyah podcast STT comparison",
        "",
        f"{len(common)} chunks, {audio_s / 60:.1f} min of audio, {len({segments[i]['video_id'] for i in common})} videos.",
        "Without references, `mean CER vs others` is agreement with the other models (lower = closer to the",
        "consensus), not accuracy. Add `--reference` (JSONL: id, reference_text) for true CER.",
        "",
        "| Model | CER vs ref | Mean CER vs others | Empty | Loops | Chars/s | RTF |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in order:
        s = stats[m]
        ref = s.get("cer_vs_reference")
        lines.append(
            f"| {m} | {'–' if ref is None else ref} | {s['mean_cer_vs_others']} | {s['empty']} | {s['loops']} "
            f"| {s['chars_per_s']} | {s['rtf']} |"
        )
    lines += ["", "Pairwise CER (row = reference, column = hypothesis):", "", "| | " + " | ".join(names) + " |"]
    lines.append("|---" * (len(names) + 1) + "|")
    for a in names:
        lines.append(f"| {a} | " + " | ".join("–" if a == b else f"{pair[(a, b)]:.3f}" for b in names) + " |")
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "report.json").write_text(json.dumps({"stats": stats}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Side-by-side sheet for listening and correcting references.
    with (args.out / "side_by_side.tsv").open("w", encoding="utf-8") as f:
        f.write("\t".join(["id", "audio_path", "start", "end", *names]) + "\n")
        for i in common:
            s = segments[i]
            cells = [models[m][i]["text"].replace("\t", " ").replace("\n", " ") for m in names]
            f.write("\t".join([i, s["audio_path"], str(s["start"]), str(s["end"]), *cells]) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["list", "download", "segment", "report"])
    p.add_argument("--out", type=Path, default=Path("outputs/thmanyah"))
    p.add_argument("--channel", action="append", help=f"Channel/playlist URL, repeatable (default {CHANNEL})")
    sel = p.add_argument_group("video selection (download, segment)")
    sel.add_argument("--ids", help="Comma-separated video ids; overrides the filters below")
    sel.add_argument("--min-duration", type=float, default=120, help="Skip shorter videos (s); default skips promos")
    sel.add_argument("--max-duration", type=float, default=6 * 3600)
    sel.add_argument("--order", choices=["channel", "longest", "shortest"], default="channel")
    sel.add_argument("--limit", type=int, default=0, help="0 = all selected videos")
    sel.add_argument("--sleep", type=float, default=2.0, help="Pause between downloads (s)")
    seg = p.add_argument_group("segment")
    seg.add_argument("--max-chunk", type=float, default=28.0, help="Below the 30 s window of Audar/Jais")
    seg.add_argument("--min-chunk", type=float, default=4.0)
    seg.add_argument("--noise-db", type=float, default=-35.0)
    seg.add_argument("--min-silence", type=float, default=0.3)
    p.add_argument("--reference", type=Path, help="report: JSONL with id, reference_text for true CER")
    args = p.parse_args()
    args.channel = args.channel or [CHANNEL]
    args.out.mkdir(parents=True, exist_ok=True)
    {"list": cmd_list, "download": cmd_download, "segment": cmd_segment, "report": cmd_report}[args.stage](args)


if __name__ == "__main__":
    main()

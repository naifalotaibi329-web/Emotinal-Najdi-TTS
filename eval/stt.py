"""Compare Arabic ASR models on a manually transcribed podcast manifest."""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class Recognizer(Protocol):
    def transcribe(self, audio_path: Path) -> str: ...


@dataclass(frozen=True)
class Candidate:
    backend: str
    model: str

    @property
    def name(self) -> str:
        return f"{self.backend}-{self.model.replace('/', '--')}"


def normalize_arabic(text: str) -> str:
    """Normalize orthographic noise while retaining dialect words and hamza forms."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)
    text = text.replace("ـ", "")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Return Levenshtein distance with memory proportional to the shorter input."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, ref_char in enumerate(reference, start=1):
        current = [row]
        for column, hyp_char in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (ref_char != hyp_char),
                )
            )
        previous = current
    return previous[-1]


def error_counts(reference: str, hypothesis: str) -> dict[str, int]:
    ref = normalize_arabic(reference)
    hyp = normalize_arabic(hypothesis)
    ref_words = ref.split()
    hyp_words = hyp.split()
    ref_chars = "".join(ref_words)
    hyp_chars = "".join(hyp_words)
    return {
        "wer_errors": edit_distance(ref_words, hyp_words),
        "wer_words": len(ref_words),
        "cer_errors": edit_distance(list(ref_chars), list(hyp_chars)),
        "cer_chars": len(ref_chars),
    }


def load_manifest(path: Path, audio_root: Path | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
            missing = {"id", "audio_path", "reference_text"} - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields: {', '.join(sorted(missing))}")
            if not normalize_arabic(str(row["reference_text"])):
                raise ValueError(f"{path}:{line_number}: reference_text is empty after normalization")
            item_id = str(row["id"])
            if item_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {item_id!r}")
            seen_ids.add(item_id)
            audio_path = Path(row["audio_path"])
            if not audio_path.is_absolute():
                audio_path = (audio_root or path.parent) / audio_path
            if not audio_path.is_file():
                raise FileNotFoundError(f"{path}:{line_number}: audio not found: {audio_path}")
            row["audio_path"] = audio_path
            rows.append(row)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


class FasterWhisperRecognizer:
    def __init__(self, model: str, device: str, compute_type: str) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError("Install faster-whisper to run this candidate") from error
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio_path: Path) -> str:
        segments, _ = self.model.transcribe(
            str(audio_path),
            language="ar",
            task="transcribe",
            beam_size=5,
            condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()


class QwenASRRecognizer:
    def __init__(self, model: str, device: str, compute_type: str) -> None:
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as error:
            raise RuntimeError("Install qwen-asr to run this candidate") from error
        if compute_type == "int8":
            raise ValueError("qwen-asr does not use faster-whisper's int8 compute type")
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[compute_type]
        self.model = Qwen3ASRModel.from_pretrained(model, dtype=dtype, device_map=device)

    def transcribe(self, audio_path: Path) -> str:
        return self.model.transcribe(audio=str(audio_path), language="Arabic")[0].text.strip()


def make_recognizer(candidate: Candidate, args: argparse.Namespace) -> Recognizer:
    if candidate.backend == "faster-whisper":
        return FasterWhisperRecognizer(candidate.model, args.device, args.compute_type)
    if candidate.backend == "qwen-asr":
        return QwenASRRecognizer(candidate.model, args.device, args.compute_type)
    raise ValueError(f"Unsupported backend {candidate.backend!r}; use faster-whisper or qwen-asr")


def parse_candidate(value: str) -> Candidate:
    backend, separator, model = value.partition(":")
    if not separator or not model:
        raise argparse.ArgumentTypeError("candidate must have the form BACKEND:MODEL")
    if backend not in {"faster-whisper", "qwen-asr"}:
        raise argparse.ArgumentTypeError("backend must be faster-whisper or qwen-asr")
    return Candidate(backend, model)


def evaluate_candidate(
    candidate: Candidate,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    recognizer = make_recognizer(candidate, args)
    prediction_path = output_dir / f"{candidate.name}.jsonl"
    totals = {"wer_errors": 0, "wer_words": 0, "cer_errors": 0, "cer_chars": 0}
    elapsed = 0.0
    with prediction_path.open("w", encoding="utf-8") as predictions:
        for row in rows:
            started = time.perf_counter()
            hypothesis = recognizer.transcribe(row["audio_path"])
            seconds = time.perf_counter() - started
            elapsed += seconds
            counts = error_counts(row["reference_text"], hypothesis)
            for key in totals:
                totals[key] += counts[key]
            predictions.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "audio_path": str(row["audio_path"]),
                        "reference_text": row["reference_text"],
                        "hypothesis": hypothesis,
                        **counts,
                        "inference_seconds": round(seconds, 3),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return {
        "candidate": candidate.name,
        "backend": candidate.backend,
        "model": candidate.model,
        "clips": len(rows),
        **totals,
        "wer": totals["wer_errors"] / totals["wer_words"] if totals["wer_words"] else 0.0,
        "cer": totals["cer_errors"] / totals["cer_chars"] if totals["cer_chars"] else 0.0,
        "inference_seconds": round(elapsed, 3),
        "predictions": prediction_path.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with id, audio_path, reference_text")
    parser.add_argument("--audio-root", type=Path, help="Base directory for relative audio_path values")
    parser.add_argument(
        "--candidate",
        type=parse_candidate,
        action="append",
        required=True,
        help="Repeat for each candidate, e.g. faster-whisper:large-v3 or qwen-asr:Qwen/Qwen3-ASR-0.6B",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="Backend device, e.g. cpu, cuda, or cuda:0")
    parser.add_argument("--compute-type", default="float16", choices=["float16", "bfloat16", "float32", "int8"])
    parser.add_argument("--selection-criterion", choices=["cer", "wer"], default="cer")
    args = parser.parse_args()
    if len({candidate.name for candidate in args.candidate}) < 2:
        parser.error("provide at least two distinct candidates to select a model")
    rows = load_manifest(args.manifest, args.audio_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [evaluate_candidate(candidate, rows, args, args.output_dir) for candidate in args.candidate]
    results.sort(key=lambda result: (result[args.selection_criterion], result["wer"], result["inference_seconds"]))
    report = {
        "manifest": str(args.manifest.resolve()),
        "clips": len(rows),
        "selection_criterion": args.selection_criterion,
        "device": args.device,
        "compute_type": args.compute_type,
        "ranking": results,
        "selected_model": results[0]["candidate"],
        "selection_note": "Lowest normalized aggregate error rate; review per-clip errors before adoption.",
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

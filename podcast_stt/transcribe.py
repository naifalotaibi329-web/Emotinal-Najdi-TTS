"""Transcribe the chunks in <out>/segments.jsonl with one STT model -> <out>/transcripts/<model>.jsonl.

Models: the top 7 of Elm's Open Universal Arabic ASR Leaderboard (average WER, 2026-12-12),
https://huggingface.co/spaces/elmresearchcenter/open_universal_arabic_asr_leaderboard
Each runs in its own venv (the pinned transformers versions conflict); see podcast_stt/README.md.

  python podcast_stt/transcribe.py --model cohere_2 --out outputs/thmanyah [--limit 20]

Resumes: chunks already in the transcript file are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# key: (Hugging Face id, venv podcast_stt/.venv-<name>, leaderboard rank)
MODELS = {
    "sirocco": ("AI71ai/Sirocco-ASR-v1", "sirocco", 1),
    "cohere_2": ("CohereLabs/cohere-transcribe-2.0", "cohere", 2),
    "cohere_2_nano": ("CohereLabs/cohere-transcribe-2.0-nano", "cohere", 3),
    "jais": ("IFM/Jais-ASR", "jais", 4),
    "sygma": ("abedbanna/Sygma-ASR-Arabic", "sygma", 5),
    "audar_turbo": ("audarai/Audar-ASR-V1-Turbo", "audar", 6),
    "cohere_arabic": ("CohereLabs/cohere-transcribe-arabic-07-2026", "cohere", 7),
}


def pick_device(name: str):
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def as_text(result) -> str:
    """Models return str, dict, list or an object with .text; normalise to one string."""
    if isinstance(result, (list, tuple)):
        result = result[0] if result else ""
    if isinstance(result, dict):
        result = result.get("text", "")
    if hasattr(result, "text"):
        result = result.text
    return str(result).strip()


def load(key: str, device: str):
    """Return a function: wav path -> transcript. Usage follows each model card."""
    import torch

    repo = MODELS[key][0]
    dtype = torch.float32 if device == "cpu" else torch.bfloat16

    if key in ("cohere_2", "cohere_2_nano"):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        proc = AutoProcessor.from_pretrained(repo)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=dtype).to(device).eval()

        def run(path: Path) -> str:
            inputs = proc.apply_transcription_request(str(path), language="ar")
            chunks = inputs.get("audio_chunk_index")
            inputs = inputs.to(model.device, dtype=model.dtype)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=440)
            return as_text(proc.decode(out, skip_special_tokens=True, audio_chunk_index=chunks))

        return run

    if key == "cohere_arabic":
        import librosa
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        proc = AutoProcessor.from_pretrained(repo)
        model = CohereAsrForConditionalGeneration.from_pretrained(repo, dtype=dtype).to(device).eval()

        def run(path: Path) -> str:
            audio, _ = librosa.load(path, sr=16000)
            inputs = proc(audio, sampling_rate=16000, return_tensors="pt", language="ar")
            chunks = inputs.pop("audio_chunk_index", None)
            inputs = inputs.to(model.device, dtype=model.dtype)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=440)
            kw = {"audio_chunk_index": chunks, "language": "ar"} if chunks is not None else {}
            return as_text(proc.decode(out, skip_special_tokens=True, **kw))

        return run

    if key == "sirocco":
        from transformers import AutoModelForSpeechSeq2Seq

        model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, trust_remote_code=True, dtype=dtype).to(device).eval()
        return lambda path: as_text(model.transcribe(str(path)))

    if key == "jais":
        from transformers import pipeline

        asr = pipeline("automatic-speech-recognition", model=repo, trust_remote_code=True, device=device, dtype=dtype)
        return lambda path: as_text(asr(str(path), max_new_tokens=256))

    if key == "audar_turbo":
        from qwen_asr import Qwen3ASRModel

        model = Qwen3ASRModel.from_pretrained(repo, dtype=dtype, device_map=device)
        return lambda path: as_text(model.transcribe(audio=[str(path)], language=["Arabic"]))

    if key == "sygma":
        # Decoding code from github.com/abedbanna/Sygma-ASR-Arabic, cloned into podcast_stt/.vendor/ (README)
        sys.path.insert(0, str(Path(__file__).parent / ".vendor" / "Sygma-ASR-Arabic"))
        from sygma_asr import SygmaASR

        model = SygmaASR(device=device)
        return lambda path: as_text(model.transcribe([str(path)]))

    raise ValueError(key)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--out", type=Path, default=Path("outputs/thmanyah"))
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--limit", type=int, default=0, help="Only the first N chunks (0 = all)")
    args = p.parse_args()

    segments = [json.loads(x) for x in (args.out / "segments.jsonl").read_text(encoding="utf-8").splitlines() if x]
    if args.limit:
        segments = segments[: args.limit]
    target = args.out / "transcripts" / f"{args.model}.jsonl"
    target.parent.mkdir(exist_ok=True)
    done = set()
    if target.is_file():
        done = {json.loads(x)["id"] for x in target.read_text(encoding="utf-8").splitlines() if x}
    todo = [s for s in segments if s["id"] not in done]
    print(f"{args.model}: {len(todo)} chunks to do ({len(done)} done)", flush=True)
    if not todo:
        return

    device = pick_device(args.device)
    started = time.perf_counter()
    run = load(args.model, device)
    print(f"loaded {MODELS[args.model][0]} on {device} in {time.perf_counter() - started:.0f} s", flush=True)
    audio_s = work_s = 0.0
    with target.open("a", encoding="utf-8") as f:
        for n, seg in enumerate(todo, 1):
            t0 = time.perf_counter()
            text = run(args.out / seg["audio_path"])
            took = time.perf_counter() - t0
            audio_s += seg["end"] - seg["start"]
            work_s += took
            f.write(json.dumps({"id": seg["id"], "text": text, "seconds": round(took, 3)}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  RTF {work_s / audio_s:.2f}", flush=True)


if __name__ == "__main__":
    main()

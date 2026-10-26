"""Task 3.1: automatic metrics for synthesized speech (docs/architecture.md, section 7).

- utmos: UTMOS22 strong (SpeechMOS). Naturalness, secondary only: the predictor is English-trained.
- asr: transcribe with an STT model and compare with the target text -> CER / WER. Backend "cohere"
  (Cohere Transcribe Arabic, the 3.1 default since 2026-10-26) or Whisper ("backend" left out); set it in
  the eval config. 3.2 selects the project's STT; task 3.4 owns the final metric.
- speaker_sim: cosine similarity of speaker embeddings (ECAPA-TDNN or WavLM x-vector, set in the config)
  between the output and its reference clip. eval/calibrate_speaker_sim.py checks which one separates voices.
- dialect: P(dialect), the probability that the clip is spoken dialect rather than MSA, from a SADA-trained
  classifier (najdi-classifier/; proposal pending in 0.3): audio, fused with a text model on the clip's
  STT transcript when the asr metric runs. It does not separate Najdi from other dialects.
- markers: Najdi marker score (eval/markers.py): per tagged slot, does the Najdi or the MSA pronunciation
  fit the audio better. Needs test items with slotted phonemes (eval/markers/build_markers.py).
- emotion: slot for the 3.5 classifier (not available yet).
All models load lazily, once, on the first item.
"""

import re
import unicodedata
from pathlib import Path

import numpy as np

SR = 16000

# Light normalization applied to both sides before CER/WER, so spelling variants that do not change
# the spoken words are not counted as errors. It is an evaluation normalizer, not the 1.6 normalizer.
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # harakat, tatweel
_PUNCT = re.compile(r"[^\w\s]|_")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_ar(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = _DIACRITICS.sub("", text).translate(_LETTERS).translate(_DIGITS)
    text = _PUNCT.sub(" ", text.lower())
    return " ".join(text.split())


def load_audio(path, sr=SR):
    import librosa

    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    return audio


def edit_counts(ref, hyp):
    """Levenshtein distance between two sequences, with the reference length."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1], len(ref)


def device_name(name="auto"):
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_speaker_model(cfg, device):
    """Return audio (16 kHz float array) -> speaker embedding, for the backend named in the config:
    "ecapa" (SpeechBrain ECAPA-TDNN, VoxCeleb) or "wavlm" (WavLM x-vector)."""
    import torch

    backend = cfg.get("backend", "wavlm")
    if backend == "ecapa":
        from speechbrain.inference.speaker import EncoderClassifier

        name = cfg.get("model", "speechbrain/spkrec-ecapa-voxceleb")
        dev = "cpu" if device == "mps" else device  # small model; some SpeechBrain ops lack MPS kernels
        model = EncoderClassifier.from_hparams(
            source=name,
            run_opts={"device": dev},
            savedir=str(Path.home() / ".cache" / "speechbrain" / name.replace("/", "--")),
        )
        return lambda audio: model.encode_batch(torch.from_numpy(audio).unsqueeze(0).to(dev))
    if backend == "wavlm":
        from transformers import AutoFeatureExtractor, WavLMForXVector

        name = cfg.get("model", "microsoft/wavlm-base-plus-sv")
        fe, model = AutoFeatureExtractor.from_pretrained(name), WavLMForXVector.from_pretrained(name).to(device).eval()
        return lambda audio: model(**fe(audio, sampling_rate=SR, return_tensors="pt").to(device)).embeddings[0]
    raise ValueError(f"unknown speaker_sim backend: {backend}")


def load_cohere_asr(cfg, device):
    """Cohere Transcribe Arabic (CohereLabs/cohere-transcribe-arabic-07-2026, Apache-2.0, gated: accept the
    terms on its Hugging Face page). Runs in bf16 on CUDA and Apple MPS; long audio is chunked by the processor."""
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    proc = AutoProcessor.from_pretrained(cfg["model"])
    model = CohereAsrForConditionalGeneration.from_pretrained(cfg["model"]).to(device).eval()
    lang = cfg.get("language", "ar")

    def run(audio):
        inputs = proc(audio, sampling_rate=SR, return_tensors="pt", language=lang)
        chunks = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(model.device, dtype=model.dtype)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=cfg.get("max_new_tokens", 256))
        kw = {"audio_chunk_index": chunks, "language": lang} if chunks is not None else {}
        text = proc.decode(out, skip_special_tokens=True, **kw)
        return text[0] if isinstance(text, list) else text

    return run


def load_whisper_asr(cfg, device):
    import torch
    from transformers import pipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    asr = pipeline("automatic-speech-recognition", model=cfg["model"], torch_dtype=dtype, device=device)
    kwargs = {"language": cfg.get("language", "arabic"), "task": "transcribe"}
    return lambda audio: asr({"raw": audio, "sampling_rate": SR}, generate_kwargs=kwargs)["text"]


class Metrics:
    def __init__(self, cfg, device="auto"):
        self.cfg = cfg
        self.device = device_name(device)
        self._utmos = self._asr = self._sv = self._dialect = self._markers = None

    def describe(self):
        """What produced the numbers, saved with every run."""
        return {k: v for k, v in self.cfg.items() if v is not None} | {"device": self.device}

    # --- UTMOS -----------------------------------------------------------------------------------
    def utmos(self, audio):
        import torch

        if self._utmos is None:
            c = self.cfg["utmos"]
            self._utmos = (
                torch.hub.load(
                    c.get("repo", "tarepan/SpeechMOS:v1.2.0"), c.get("model", "utmos22_strong"), trust_repo=True
                )
                .to(self.device)
                .eval()
            )
        with torch.no_grad():
            wave = torch.from_numpy(audio).unsqueeze(0).to(self.device)
            return float(self._utmos(wave, SR).item())

    # --- STT -> CER / WER ------------------------------------------------------------------------
    def transcribe(self, audio):
        if self._asr is None:
            c = self.cfg["asr"]
            self._asr = (load_cohere_asr if c.get("backend") == "cohere" else load_whisper_asr)(c, self.device)
        return self._asr(audio).strip()

    def asr(self, audio, target):
        hyp = self.transcribe(audio)
        ref_n, hyp_n = normalize_ar(target), normalize_ar(hyp)
        ce, cn = edit_counts(ref_n.replace(" ", ""), hyp_n.replace(" ", ""))
        we, wn = edit_counts(ref_n.split(), hyp_n.split())
        return {
            "asr_text": hyp,
            "char_errors": ce,
            "chars": cn,
            "word_errors": we,
            "words": wn,
            "cer": ce / max(cn, 1),
            "wer": we / max(wn, 1),
        }

    # --- speaker similarity ----------------------------------------------------------------------
    def embed(self, audio):
        import torch

        if self._sv is None:
            self._sv = load_speaker_model(self.cfg["speaker_sim"], self.device)
        with torch.no_grad():
            emb = self._sv(audio)
        return torch.nn.functional.normalize(emb.flatten(), dim=-1).cpu().numpy()

    def speaker_sim(self, audio, ref_audio):
        return float(np.dot(self.embed(audio), self.embed(ref_audio)))

    # --- dialect vs MSA ---------------------------------------------------------------------------
    def dialect(self, audio, transcript=None):
        if self._dialect is None:
            import sys

            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "najdi-classifier"))
            from najdi_score import DialectScorer

            model = Path(self.cfg["dialect"]["model"])
            if not model.is_absolute():
                model = Path(__file__).resolve().parent.parent / model
            self._dialect = DialectScorer(model, self.device)
        return self._dialect.scores(audio, transcript)

    # --- Najdi markers ----------------------------------------------------------------------------
    def markers(self, audio, phonemes):
        if not phonemes:
            return {}
        if self._markers is None:
            from markers import MODEL, MarkerScorer

            self._markers = MarkerScorer(self.cfg["markers"].get("model", MODEL), self.device)
        return {"marker_slots": self._markers.score(audio, phonemes)}

    # --- all metrics for one clip ----------------------------------------------------------------
    def score(self, wav_path, target_text, ref_path, phonemes=None, transcript=None):
        audio = load_audio(wav_path)
        row = {"duration_s": round(len(audio) / SR, 3)}
        if self.cfg.get("utmos") is not None:
            row["utmos"] = self.utmos(audio)
        if self.cfg.get("asr") is not None:
            row |= self.asr(audio, target_text)
        if self.cfg.get("speaker_sim") is not None:
            row["speaker_sim"] = self.speaker_sim(audio, load_audio(ref_path))
        if self.cfg.get("dialect") is not None:  # the text side reads this clip's STT transcript
            row |= self.dialect(audio, row.get("asr_text", transcript))
        if self.cfg.get("markers") is not None:
            row |= self.markers(audio, phonemes)
        if self.cfg.get("emotion") is not None:
            raise NotImplementedError("emotion accuracy needs the 3.5 classifier; set metrics.emotion to null")
        return row

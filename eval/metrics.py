"""Task 3.1: automatic metrics for synthesized speech (docs/architecture.md, section 7).

- utmos: UTMOS22 strong (SpeechMOS). Naturalness, secondary only: the predictor is English-trained.
- asr: transcribe with an STT model and compare with the target text -> CER / WER. The STT model is a
  placeholder (Whisper) until 3.2 selects one; set it in the eval config. Task 3.4 owns the final metric.
- speaker_sim: cosine similarity of WavLM x-vectors between the output and its reference clip.
- emotion: slot for the 3.5 classifier (not available yet).
All models load lazily, once, on the first item.
"""

import re
import unicodedata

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


class Metrics:
    def __init__(self, cfg, device="auto"):
        self.cfg = cfg
        self.device = device_name(device)
        self._utmos = self._asr = self._sv = None

    def describe(self):
        """What produced the numbers, saved with every run."""
        return {k: v for k, v in self.cfg.items() if v is not None} | {"device": self.device}

    # --- UTMOS -----------------------------------------------------------------------------------
    def utmos(self, audio):
        import torch

        if self._utmos is None:
            c = self.cfg["utmos"]
            self._utmos = torch.hub.load(c.get("repo", "tarepan/SpeechMOS:v1.2.0"), c.get("model", "utmos22_strong"),
                                         trust_repo=True).to(self.device).eval()
        with torch.no_grad():
            wave = torch.from_numpy(audio).unsqueeze(0).to(self.device)
            return float(self._utmos(wave, SR).item())

    # --- STT -> CER / WER ------------------------------------------------------------------------
    def transcribe(self, audio):
        import torch
        from transformers import pipeline

        if self._asr is None:
            c = self.cfg["asr"]
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._asr = pipeline("automatic-speech-recognition", model=c["model"], torch_dtype=dtype,
                                 device=self.device)
            self._asr_kwargs = {"language": c.get("language", "arabic"), "task": "transcribe"}
        out = self._asr({"raw": audio, "sampling_rate": SR}, generate_kwargs=self._asr_kwargs)
        return out["text"].strip()

    def asr(self, audio, target):
        hyp = self.transcribe(audio)
        ref_n, hyp_n = normalize_ar(target), normalize_ar(hyp)
        ce, cn = edit_counts(ref_n.replace(" ", ""), hyp_n.replace(" ", ""))
        we, wn = edit_counts(ref_n.split(), hyp_n.split())
        return {"asr_text": hyp, "char_errors": ce, "chars": cn, "word_errors": we, "words": wn,
                "cer": ce / max(cn, 1), "wer": we / max(wn, 1)}

    # --- speaker similarity ----------------------------------------------------------------------
    def embed(self, audio):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        if self._sv is None:
            name = self.cfg["speaker_sim"].get("model", "microsoft/wavlm-base-plus-sv")
            self._sv = (AutoFeatureExtractor.from_pretrained(name),
                        WavLMForXVector.from_pretrained(name).to(self.device).eval())
        fe, model = self._sv
        inputs = fe(audio, sampling_rate=SR, return_tensors="pt").to(self.device)
        with torch.no_grad():
            emb = model(**inputs).embeddings[0]
        return torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()

    def speaker_sim(self, audio, ref_audio):
        return float(np.dot(self.embed(audio), self.embed(ref_audio)))

    # --- all metrics for one clip ----------------------------------------------------------------
    def score(self, wav_path, target_text, ref_path):
        audio = load_audio(wav_path)
        row = {"duration_s": round(len(audio) / SR, 3)}
        if self.cfg.get("utmos") is not None:
            row["utmos"] = self.utmos(audio)
        if self.cfg.get("asr") is not None:
            row |= self.asr(audio, target_text)
        if self.cfg.get("speaker_sim") is not None:
            row["speaker_sim"] = self.speaker_sim(audio, load_audio(ref_path))
        if self.cfg.get("emotion") is not None:
            raise NotImplementedError("emotion accuracy needs the 3.5 classifier; set metrics.emotion to null")
        return row

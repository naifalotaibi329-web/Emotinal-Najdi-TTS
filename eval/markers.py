"""Task 3.1: Najdi marker score (option B of docs/najdi-measure-proposal.md).

Each test sentence carries tagged slots where Najdi and MSA (or another dialect) pronounce a word
differently. A multilingual phoneme recognizer (wav2vec2 XLSR-53, espeak IPA, CTC) scores each slot as a
forced choice: the CTC log-likelihood of the whole sentence with the slot's Najdi variant against the
same sentence with the other variant, every other slot fixed at its Najdi variant. Errors in the rest
of the transcript affect both sides equally, so they mostly cancel.

Phoneme strings follow the 1.2 format (space-separated IPA, "|" between words). A slot is
  {FEATURE:najdi/other}   variants as phonemes joined by "+", "-" for nothing, "," between alternatives
  {QAF:g/q}  {KAF:ts,tʃ/k}  {DIPH:eː/a+j}  {CLUSTER:-/i}  {GAHAWA:a/-}  {THETA:θ/t}  {JIM:dʒ/j}
Features where Najdi differs from MSA: QAF, KAF, DIPH, GAHAWA. Controls (Najdi = MSA, other dialects
differ): THETA, DHAL (ð/d, Hijazi), JIM (dʒ/j, Khaliji). Native calibration (20 sentences read in Najdi
and in MSA by one native speaker, eval/calibrate_markers.py native) validated only QAF (AUC 1.00); this
recognizer does not separate KAF (it never hears ts/tʃ), DIPH or GAHAWA, so those are diagnostics only.

  from markers import MarkerScorer
  MarkerScorer().score(audio_16k, "ʔ a b uː j | {QAF:g/q} aː l")   # [{"feature": "QAF", "llr": 3.1, ...}]
llr > 0: the Najdi variant fits the audio better.
"""

import re

import numpy as np

SR = 16000
MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
SLOT = re.compile(r"\{([A-Z_]+):([^/{}]+)/([^/{}]+)\}")
MAIN = ("QAF", "KAF", "DIPH", "GAHAWA")
CONTROLS = ("THETA", "DHAL", "JIM")
# 1.2 phonemes -> recognizer symbols (no emphatic s/t/dh in its vocab; emphatics are not markers here)
TO_VOCAB = {"g": "ɡ", "sˤ": "s", "tˤ": "t", "ðˤ": "ð"}


def _variants(side):
    """ "ts,tʃ" -> [["ts"], ["tʃ"]]; "a+j" -> [["a", "j"]]; "-" -> [[]]"""
    return [[] if v == "-" else v.split("+") for v in side.split(",")]


def parse(phonemes):
    """-> (tokens, slots). tokens: phonemes and slot indexes; slot: feature, najdi and other variants."""
    tokens, slots = [], []
    for part in re.split(r"(\{[^{}]+\})", phonemes):
        m = SLOT.fullmatch(part)
        if m:
            tokens.append(len(slots))
            slots.append(
                {"feature": m.group(1), "najdi": _variants(m.group(2)), "other": _variants(m.group(3)), "text": part}
            )
        else:
            tokens += [p for p in part.split() if p != "|"]
    return tokens, slots


def expand(tokens, slots, choice):
    """Phoneme list with every slot at its first Najdi variant, except choice = {slot index: variant}."""
    out = []
    for t in tokens:
        # "in", not "or": an empty variant ("-") is a real choice, not a missing one
        out += (choice[t] if t in choice else slots[t]["najdi"][0]) if isinstance(t, int) else [t]
    return out


class MarkerScorer:
    def __init__(self, model=MODEL, device="auto"):
        import json

        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.torch = torch
        # the bundled tokenizer needs phonemizer; the slots already give phonemes, so read the vocab directly
        self.vocab = json.load(open(hf_hub_download(model, "vocab.json")))
        self.blank = self.vocab["<pad>"]
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model)
        self.device = "cpu" if device == "mps" else device  # CTC loss is not implemented on MPS
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Wav2Vec2ForCTC.from_pretrained(model).to(self.device).eval()

    def ids(self, phonemes):
        missing = {p for p in phonemes if TO_VOCAB.get(p, p) not in self.vocab}
        if missing:
            raise ValueError(f"phonemes not in the recognizer vocab: {sorted(missing)}")
        return [self.vocab[TO_VOCAB.get(p, p)] for p in phonemes]

    def log_probs(self, audio):
        x = self.fe(np.asarray(audio, dtype=np.float32), sampling_rate=SR, return_tensors="pt").input_values
        with self.torch.no_grad():
            logits = self.model(x.to(self.device)).logits
        return logits.log_softmax(-1)[0].cpu()  # frames x vocab

    def nll(self, lp, phonemes):
        target = self.torch.tensor(self.ids(phonemes))
        return float(
            self.torch.nn.functional.ctc_loss(
                lp[:, None], target[None], [lp.shape[0]], [len(target)], blank=self.blank, reduction="sum"
            )
        )

    def score(self, audio, phonemes, lp=None):
        """Per slot: feature, llr (best other variant's NLL minus best Najdi variant's NLL), najdi (llr > 0)."""
        tokens, slots = parse(phonemes)
        lp = self.log_probs(audio) if lp is None else lp
        out = []
        for k, s in enumerate(slots):
            best = {
                side: min(self.nll(lp, expand(tokens, slots, {k: v})) for v in s[side]) for side in ("najdi", "other")
            }
            llr = best["other"] - best["najdi"]
            out.append({"feature": s["feature"], "slot": s["text"], "llr": round(llr, 3), "najdi": llr > 0})
        return out

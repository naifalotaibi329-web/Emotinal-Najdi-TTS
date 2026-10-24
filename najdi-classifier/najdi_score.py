"""Task 3.1: Najdi dialect scorer, shared by the training notebook and the eval pipeline.

Features: mean-pooled hidden states of a Whisper encoder (over the real audio frames only) at chosen
layers. Classifier: logistic regression on one layer, trained in najdi_classifier.ipynb on SADA
dialect labels. The trained bundle (git-ignored) is outputs/najdi-classifier/model.joblib.

  from najdi_score import NajdiScorer
  scorer = NajdiScorer("outputs/najdi-classifier/model.joblib")
  scorer.proba(audio_16k)   # {"Najdi": 0.91, "Hijazi": 0.03, ...}
"""

import numpy as np

SR = 16000
FRAMES_PER_S = 50  # Whisper encoder output rate (30 s -> 1500 frames)


def device_name(name="auto"):
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class WhisperEncoder:
    """audio (16 kHz float array, <= 30 s) -> {layer: mean-pooled hidden state}."""

    def __init__(self, name="openai/whisper-large-v3-turbo", device="auto"):
        import torch
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.name, self.device = name, device_name(device)
        self.fe = WhisperFeatureExtractor.from_pretrained(name)
        # float32 everywhere, so features do not depend on the machine (checkpoints load as fp16 by default)
        self.model = WhisperModel.from_pretrained(name, dtype=torch.float32).get_encoder().to(self.device).eval()
        self.torch = torch

    def __call__(self, audio, layers):
        audio = np.asarray(audio, dtype=np.float32)[: 30 * SR]
        feats = self.fe(audio, sampling_rate=SR, return_tensors="pt").input_features.to(self.device)
        with self.torch.no_grad():
            hidden = self.model(feats, output_hidden_states=True).hidden_states
        n = max(1, int(np.ceil(len(audio) / SR * FRAMES_PER_S)))
        return {l: hidden[l][0, :n].mean(0).float().cpu().numpy() for l in layers}


def load_audio(path):
    import librosa

    audio, _ = librosa.load(str(path), sr=SR, mono=True)
    return audio


class NajdiScorer:
    def __init__(self, model_path, device="auto"):
        import joblib

        self.bundle = joblib.load(model_path)
        self.encoder = WhisperEncoder(self.bundle["encoder"], device)
        self.classes = list(self.bundle["clf"].classes_)

    def proba(self, audio):
        b = self.bundle
        x = self.encoder(audio, [b["layer"]])[b["layer"]][None]
        p = b["clf"].predict_proba(b["scaler"].transform(x))[0]
        return dict(zip(self.classes, map(float, p)))

    def p_najdi(self, audio):
        return self.proba(audio)["Najdi"]

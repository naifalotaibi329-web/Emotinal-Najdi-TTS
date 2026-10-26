"""Task 3.1: dialect-vs-MSA scorer, shared by the training notebook and the eval pipeline.

Features: mean-pooled hidden states of a Whisper encoder (over the real audio frames only) at chosen
layers, concatenated. Model: chosen by show-grouped cross-validation in najdi_classifier.ipynb, trained
on SADA (MSA vs every spoken dialect). The trained bundle (git-ignored) is
outputs/najdi-classifier/model.joblib. A 5-class Najdi / Hijazi / Khaliji classifier was tried first
and does not generalize to unseen shows (docs/worklog/3.1.md), so the score is P(dialect), not P(Najdi).

Text side (optional in the bundle): a dialect-vs-MSA text model on the STT transcript of the clip
(spelling and word cues such as وش / ماذا, الحين / الآن), trained on Whisper transcripts of the same SADA
clips. With a transcript, P(dialect) = (1 - w) * P_audio + w * P_text, w chosen by show-grouped CV.

  from najdi_score import DialectScorer
  scorer = DialectScorer("outputs/najdi-classifier/model.joblib")
  scorer.p_dialect(audio_16k)                 # audio only: 0.97 dialect-like, 0.05 MSA-like
  scorer.scores(audio_16k, "وش تبي الحين")    # {"p_dialect", "p_dialect_audio", "p_dialect_text"}
"""

import re
import unicodedata

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

SR = 16000
FRAMES_PER_S = 50  # Whisper encoder output rate (30 s -> 1500 frames)


_DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def normalize_text(text):
    """Transcript normalizer for the text model (a module-level function, so the model pickles)."""
    text = _DIACRITICS.sub("", unicodedata.normalize("NFKC", text or "")).translate(_LETTERS)
    return " ".join(re.sub(r"[^\w\s]|\d|_", " ", text).split())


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


def _head(n_layers, dim, hidden, dropout):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(n_layers))
            self.net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Dropout(dropout),
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )

        def forward(self, x):  # x: batch x layers x dim
            return self.net((torch.softmax(self.w, 0)[None, :, None] * x).sum(1)).squeeze(1)

    return Head()


class LayerWeightedMLP(ClassifierMixin, BaseEstimator):
    """Binary neural head (SUPERB-style): learned softmax weights over the layers, then a one-hidden-layer
    MLP, class-weighted. Input: the layers' pooled vectors concatenated (n x layers*dim)."""

    def __init__(self, n_layers=7, hidden=256, dropout=0.7, weight_decay=0.1, epochs=40, lr=1e-3, seed=7):
        self.n_layers, self.hidden, self.dropout = n_layers, hidden, dropout
        self.weight_decay, self.epochs, self.lr, self.seed = weight_decay, epochs, lr, seed

    def _x(self, x):
        import torch

        x = (np.asarray(x, dtype=np.float32) - self.mu_) / self.sd_
        return torch.tensor(x.reshape(len(x), self.n_layers, -1))

    def fit(self, x, y):
        import torch

        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        x = np.asarray(x, dtype=np.float32)
        self.mu_, self.sd_ = x.mean(0), x.std(0) + 1e-5
        xt, yt = self._x(x), torch.tensor((np.asarray(y) == self.classes_[1]).astype(np.float32))
        net = _head(self.n_layers, x.shape[1] // self.n_layers, self.hidden, self.dropout)
        opt = torch.optim.AdamW(net.parameters(), self.lr, weight_decay=self.weight_decay)
        pos = yt.mean()
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
        for _ in range(self.epochs):
            net.train()
            for b in torch.randperm(len(xt)).split(64):
                opt.zero_grad()
                loss(net(xt[b]), yt[b]).backward()
                opt.step()
        # plain arrays, so the fitted model pickles without torch classes
        self.state_ = {k: v.detach().numpy() for k, v in net.state_dict().items()}
        self.dim_ = x.shape[1] // self.n_layers
        return self

    def layer_weights(self):
        w = np.exp(self.state_["w"] - self.state_["w"].max())
        return w / w.sum()

    def predict_proba(self, x):
        import torch

        net = _head(self.n_layers, self.dim_, self.hidden, self.dropout)
        net.load_state_dict({k: torch.tensor(v) for k, v in self.state_.items()})
        with torch.no_grad():
            p = torch.sigmoid(net.eval()(self._x(x))).numpy()
        return np.stack([1 - p, p], 1)

    def predict(self, x):
        return self.classes_[(self.predict_proba(x)[:, 1] > 0.5).astype(int)]


class DialectScorer:
    def __init__(self, model_path, device="auto"):
        import joblib

        self.bundle = joblib.load(model_path)
        self.encoder = WhisperEncoder(self.bundle["encoder"], device)

    def p_audio(self, audio):
        layers, model = self.bundle["layers"], self.bundle["model"]
        f = self.encoder(audio, layers)
        p = model.predict_proba(np.concatenate([f[l] for l in layers])[None])[0]
        return float(p[list(model.classes_).index("Dialect")])

    def p_text(self, transcript):
        model = self.bundle.get("text_model")
        if model is None or not normalize_text(transcript):
            return None
        return float(model.predict_proba([transcript])[0][list(model.classes_).index("Dialect")])

    def scores(self, audio, transcript=None):
        pa = self.p_audio(audio)
        pt = self.p_text(transcript) if transcript is not None else None
        w = self.bundle.get("text_weight", 0.0)
        return {"p_dialect": pa if pt is None else (1 - w) * pa + w * pt, "p_dialect_audio": pa, "p_dialect_text": pt}

    def p_dialect(self, audio, transcript=None):
        return self.scores(audio, transcript)["p_dialect"]

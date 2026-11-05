# labels/: labeling tools

| Path | Task | What |
|---|---|---|
| `label_app/` | 1.1 (+ 1.3) | Native labeling of SADA Najdi clips: Saudi dialect, emotion, audio problems, transcript |

## label_app (task 1.1; emotion field offered to 1.3)

```bash
python3 labels/label_app/server.py --root outputs/sada-full          # open http://127.0.0.1:8766
python3 labels/label_app/server.py --root outputs/sada-full export   # labels.jsonl + shares + agreement
```

- Draws a fixed sample once (`--sample 300`, spread over shows and Clean / Noisy) from the 1.1 manifest
  (`outputs/sada-full/najdi/manifest.jsonl`, or `candidates.jsonl` before `final`), so every annotator
  labels the same clips. Delete `outputs/labels/sada_najdi/sample.jsonl` to draw a new one.
- Enter your name once; labels save on every click to `outputs/labels/sada_najdi/<name>.json` (git-ignored).
- Keyboard: <kbd>Space</kbd> play · dialect <kbd>N</kbd> <kbd>S</kbd> <kbd>M</kbd> <kbd>A</kbd> <kbd>U</kbd> ·
  emotion <kbd>1</kbd>–<kbd>6</kbd> · transcript <kbd>T</kbd> / <kbd>W</kbd> · <kbd>Enter</kbd> next.
- Listens on 127.0.0.1 only. The emotion labels are a starting set for task 1.3 (Waleed Almutairi,
  Mohammed Aldekhiyl), who set that task's protocol.

"""Task 1.2: generate Najdi-dialect sentences with OpenAI for the synthetic dataset.

  python synth/sentences.py --hours 25            # dry run: shows the plan and size
  python synth/sentences.py --hours 25 --run      # writes outputs/synthetic/sentences.jsonl

Resumable: rerunning appends until the target size is reached and skips duplicate sentences.
Size estimate: ~12 Arabic characters per second of speech (measured on eleven_v4 pilot clips; adjust with
--chars-per-sec). Key: OPENAI_API_KEY in .env.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voices import ROOT, load_env  # noqa: E402

OUT = ROOT / "outputs" / "synthetic" / "sentences.jsonl"

# hand-laid table: keep the formatter from putting one item per line
# fmt: off
TOPICS = [
    "family gatherings and relatives", "Arabic coffee, dates and hospitality", "desert trips and camping (kashta)",
    "weather: heat, dust, rain and winter in Riyadh", "food and home cooking", "restaurants and cafes",
    "shopping and malls", "cars, driving and traffic", "work and the office", "school and university",
    "football and sports", "phones, apps and social media", "health and visiting the doctor",
    "travel and holidays", "Ramadan and Eid", "weddings and occasions", "neighbours and the neighbourhood",
    "camels, farms and the countryside", "money, prices and bills", "friends joking and teasing",
    "giving directions and places in Riyadh", "childhood memories", "plans for the weekend",
    "complaints and everyday problems", "news and conversations at the majlis", "jobs and career plans",
]
# fmt: on

PROMPT = """Write {n} different sentences that a native speaker from Najd (Riyadh, Qassim) would say in
everyday speech, about: {topic}.

Rules:
- Najdi Saudi dialect, NOT Modern Standard Arabic, NOT Egyptian, Levantine or Gulf-coastal.
  Use Najdi words and grammar naturally (e.g. وش، ليه، وشلون، ترى، مرة، زين، أبي، يبي، الحين، لين، ذولا).
- Arabic script only, no diacritics, no Latin letters, no emojis. Write numbers as words.
- Vary the form: statements, questions, requests, exclamations, short replies.
- Vary the length from 4 to 25 words. No two sentences may start with the same word.
- Each sentence stands alone (no numbering, no speaker names).

Return JSON: {{"sentences": ["...", "..."]}}"""


def ask(key, model, topic, n):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(n=n, topic=topic)}],
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            content = json.load(r)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        sys.exit(f"OpenAI HTTP {e.code}: {e.read().decode()[:500]}")
    return [s.strip() for s in json.loads(content).get("sentences", []) if s.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, required=True, help="target hours of speech")
    ap.add_argument("--chars-per-sec", type=float, default=12.0)
    ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--per-call", type=int, default=50)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    target = int(args.hours * 3600 * args.chars_per_sec)
    rows = [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []
    seen = {r["text"] for r in rows}
    have = sum(len(r["text"]) for r in rows)
    print(f"target {args.hours} h ≈ {target:,} chars; have {len(rows):,} sentences / {have:,} chars")
    if have >= target:
        print("Target reached.")
        return
    if not args.run:
        print(f"Dry run. ~{(target - have) // (args.per_call * 60) + 1} OpenAI calls with {args.model}. Add --run.")
        return

    load_env()
    key = os.environ.get("OPENAI_API_KEY") or sys.exit("OPENAI_API_KEY missing in .env")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    call = len(rows) // args.per_call
    with OUT.open("a") as f:
        while have < target:
            topic = TOPICS[call % len(TOPICS)]
            new = 0
            for s in ask(key, args.model, topic, args.per_call):
                if s in seen:
                    continue
                seen.add(s)
                f.write(
                    json.dumps({"id": f"syn_{len(seen):06d}", "text": s, "topic": topic}, ensure_ascii=False) + "\n"
                )
                have += len(s)
                new += 1
            f.flush()
            call += 1
            print(f"[{call}] {topic}: +{new} → {have:,}/{target:,} chars")


if __name__ == "__main__":
    main()

"""Task 3.1: build the Najdi marker test set (option B of docs/najdi-measure-proposal.md).

  python3 eval/markers/build_markers.py      # -> outputs/eval/markers/{test,refs}.jsonl
  (needs outputs/eval/smoke/refs.jsonl from eval/make_smoke_set.py: its reference clips are reused,
  one per marker sentence in turn, so every system clones the same Dr. Mohammed voice)

Sentences are written only with words from LEX, so the text and the slotted phonemes cannot drift
apart. Phonemes follow the 1.2 conventions (space-separated IPA, "|" between words; ق written /g/,
the Najdi ك near front vowels /tʃ/). Macros in LEX:
  Q  {QAF:g/q}        K  {KAF:ts,tʃ/k}     AY {DIPH:eː/a+j}    AW {DIPH:oː/a+w}
  G  {GAHAWA:a/-}     TH {THETA:θ/t}       DH {DHAL:ð/d}       J  {JIM:dʒ/j}
Main features (Najdi differs from MSA): QAF, KAF, DIPH, GAHAWA. Controls (Najdi keeps the MSA sound,
Hijazi or Khaliji do not): THETA, DHAL, JIM.
Text written by Claude (Opus 5.5) for task 3.1; it needs a native Najdi check before use (task 0.4
owns the test set). Not taken from the 1.2 corpus, so no model trained on 1.2 has seen it.
"""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "eval" / "markers"
MACROS = {
    "Q": "{QAF:g/q}",
    "K": "{KAF:ts,tʃ/k}",
    "AY": "{DIPH:eː/a+j}",
    "AW": "{DIPH:oː/a+w}",
    "G": "{GAHAWA:a/-}",
    "TH": "{THETA:θ/t}",
    "DH": "{DHAL:ð/d}",
    "J": "{JIM:dʒ/j}",
}

# hand-laid lexicon: keep the formatter from putting one entry per line
# fmt: off
LEX = {
    # --- function words and common words (no slots, or slots where they apply) ---
    "أنا": "ʔ a n a", "إنتي": "ʔ i n t i", "يا": "j a", "ما": "m a", "لا": "l a", "في": "f i",
    "من": "m i n", "على": "ʕ a l a", "اللي": "a l l i", "عشان": "ʕ a ʃ aː n", "بس": "b a s",
    "وش": "w ʃ", "ترى": "t a r a", "الحين": "a l ħ iː n", "لازم": "l aː z i m", "أبي": "ʔ a b i",
    "تبين": "t i b iː n", "أمي": "ʔ u m m i", "أبوي": "ʔ a b uː j", "بكرة": "b u k r a",
    "شوي": "ʃ w a j j", "مرة": "m a r r a", "كل": "k u l l", "عاد": "ʕ aː d", "طيب": "tˤ a j j i b",
    "نروح": "n i r uː ħ", "روحي": "r uː ħ i", "تعالي": "t a ʕ aː l i", "شفت": "ʃ i f t",
    "سوي": "s a w w i", "نشرب": "n i ʃ r a b", "نطبخ": "n i tˤ b a x", "الغدا": "a l ɣ a d a",
    "العشا": "a l ʕ a ʃ a", "الصبح": "a sˤ sˤ u b ħ", "المغرب": "a l m a ɣ r i b",
    "الماي": "a l m aː j", "حار": "ħ aː r", "بارد": "b aː r i d", "خلاص": "x a l aː sˤ",
    "والله": "w a l l a h", "أختي": "ʔ u x t i", "أخوي": "ʔ a x uː j", "ولدي": "w i l d i",
    "بنتي": "b i n t i", "نورة": "n uː r a", "سارة": "s aː r a", "يمه": "j u m m a", "مو": "m uː",
    "كان": "k aː n", "صار": "sˤ aː r", "راح": "r aː ħ", "أشوف": "ʔ a ʃ uː f", "تشوفين": "t i ʃ uː f iː n",
    "ودي": "w u d d i", "هنا": "h i n a", "متى": "m i t a", "ورا": "w a r a", "الباب": "a l b aː b",
    "الغرفة": "a l ɣ u r f a", "المطبخ": "a l m a tˤ b a x", "السيارة": "a s s a j j aː r a",
    "المدرسة": "a l m a d r a s a", "الدوام": "a d d a w aː m", "الحر": "a l ħ a r r",
    "المطر": "a l m a tˤ a r", "البر": "a l b a r r", "الربع": "a r r i b ʕ", "العيد": "a l ʕ iː d",
    "تاكلين": "t aː k l iː n", "حطيت": "ħ a tˤ tˤ AY t", "خذي": "x i ð i", "الشاهي": "a ʃ ʃ aː h i",
    "تمر": "t a m r", "التمر": "a t t a m r", "مع": "m a ʕ", "وراح": "w i r aː ħ", "زعلانة": "z i ʕ l aː n a",
    "تعبانة": "t a ʕ b aː n a", "مشغولة": "m a ʃ ɣ uː l a", "فرحانة": "f a r ħ aː n a",
    "يسلم": "j i s l a m", "تكفين": "t i k f iː n", "أحد": "ʔ a ħ a d", "ثاني": "TH aː n i",
    "صحيح": "sˤ a ħ iː ħ", "الناس": "a n n aː s", "حنا": "ħ i n n a", "رحنا": "r i ħ n a",
    "نسيت": "n i s AY t", "سويت": "s a w w AY t", "سوت": "s a w w a t", "أبغى": "ʔ a b ɣ a",
    "زين": "z AY n", "وين": "w AY n", "ليش": "l AY ʃ", "بعدين": "b a ʕ d AY n", "حيل": "ħ AY l",
    "عليه": "ʕ a l AY h", "مشينا": "m i ʃ AY n a", "جينا": "J AY n a", "جيت": "J AY t",
    "عيني": "ʕ AY n i", "ثنين": "TH i n AY n", "لين": "l eː n", "إلين": "ʔ i l eː n",
    # --- QAF ---
    "قال": "Q aː l", "قالت": "Q aː l a t", "يقول": "j i Q uː l", "تقول": "t i Q uː l", "قلت": "Q i l t",
    "قلبي": "Q a l b i", "قبل": "Q a b l", "قريب": "Q i r iː b", "قديم": "Q i d iː m", "قديمة": "Q i d iː m a",
    "قاعد": "Q aː ʕ i d", "قاعدة": "Q aː ʕ d a", "قومي": "Q uː m i", "تقدرين": "t i Q d i r iː n",
    "أقدر": "ʔ a Q d a r", "القمر": "a l Q u m a r", "قليل": "Q i l iː l", "الطريق": "a tˤ tˤ i r iː Q",
    "صديقتي": "sˤ a d iː Q a t i", "صديقي": "sˤ a d iː Q i", "فوق": "f AW Q", "السوق": "a s s uː Q",
    "دقيقة": "d i Q iː Q a", "دقايق": "d i Q aː j i Q", "قطعة": "Q i tˤ ʕ a", "قصير": "Q i sˤ iː r",
    "قصيرة": "Q i sˤ iː r a", "القميص": "a l Q i m iː sˤ", "الورق": "a l w a r a Q", "قريت": "Q a r AY t",
    "البقالة": "a l b a Q Q aː l a", "الحقيقة": "a l ħ a Q iː Q a", "يقرا": "j i Q r a",
    "نقعد": "n i Q ʕ i d", "قعدنا": "Q i ʕ a d n a", "وقت": "w a Q t", "الوقت": "a l w a Q t",
    "قدام": "Q i d d aː m", "بقرة": "b a Q a r a", "قوي": "Q a w i", "طريق": "tˤ i r iː Q",
    "ضيق": "ðˤ AY Q",
    # --- GAHAWA (Najdi inserts a vowel after a guttural in CaCC words) ---
    "قهوة": "Q a h G w a", "القهوة": "a l Q a h G w a", "أهلي": "ʔ a h G l i", "أهلك": "ʔ a h G l i K",
    "بحر": "b a ħ G r", "البحر": "a l b a ħ G r", "لحم": "l a ħ G m", "اللحم": "a l l a ħ G m",
    "نخلة": "n a x G l a", "النخل": "a n n a x G l", "صحن": "sˤ a ħ G n", "الصحن": "a sˤ sˤ a ħ G n",
    # --- KAF (Najdi ك -> ts / tʃ; 2nd person feminine suffix, and near front vowels) ---
    "عليك": "ʕ a l AY K", "لك": "l i K", "بيتك": "b AY t i K", "أمك": "ʔ u m m i K", "أبوك": "ʔ a b uː K",
    "أخوك": "ʔ a x uː K", "معك": "m a ʕ i K", "عندك": "ʕ i n d i K", "شفتك": "ʃ i f t i K",
    "جوالك": "J a w w aː l i K", "وجهك": "w i J h i K", "بنتك": "b i n t i K", "ولدك": "w i l d i K",
    "كيفك": "K AY f i K", "كيف": "K AY f", "كبيرة": "K i b iː r a", "الكبير": "a l K i b iː r",
    "كثير": "K i TH iː r", "الكلب": "a l K a l b", "الديك": "a d d iː K", "السمك": "a s s i m a K",
    "سيارتك": "s a j j aː r i t i K", "ديرتك": "d iː r i t i K", "قلبك": "Q a l b i K",
    "صديقتك": "sˤ a d iː Q a t i K", "شعرك": "ʃ a ʕ r i K", "ثوبك": "TH AW b i K",
    # --- DIPH (ay -> eː, aw -> oː) ---
    "البيت": "a l b AY t", "بيت": "b AY t", "اليوم": "a l j AW m", "يوم": "j AW m", "لون": "l AW n",
    "الصيف": "a sˤ sˤ AY f", "خوف": "x AW f", "بيض": "b AY ðˤ", "الليل": "a l l AY l",
    "الليلة": "a l l AY l a", "النوم": "a n n AW m", "خيمة": "x AY m a", "زوجي": "z AW J i",
    "الثوب": "a TH TH AW b", "عيونك": "ʕ i j uː n i K",
    # --- controls: THETA, DHAL, JIM ---
    "ثلاثة": "TH a l aː TH a", "ثوب": "TH AW b", "مثل": "m i TH l", "الثلاجة": "a TH TH a l l aː J a",
    "هذا": "h aː DH a", "هذي": "h aː DH i", "ذهب": "DH a h a b", "إذا": "ʔ i DH a", "لذيذ": "l i DH iː DH",
    "لذيذة": "l i DH iː DH a", "الأذان": "a l ʔ a DH aː n", "ذاك": "DH aː k", "جديد": "J i d iː d",
    "جديدة": "J i d iː d a", "جاي": "J aː j", "جاية": "J aː j a", "الرجال": "a r r i J aː l",
    "المسجد": "a l m a s J i d", "دجاج": "d i J aː J", "جدتي": "J a d d a t i", "واجد": "w aː J i d",
    "الجمعة": "a l J u m ʕ a",
}
# fmt: on
SENTENCES = [  # every word must be in LEX; every sentence with a 2nd-person ك names the woman addressed
    "قال أبوي لازم نروح السوق قبل المغرب",
    "يا نورة وش لون أهلك اليوم",
    "قومي يا بنتي القهوة جاهزة",  # جاهزة added below
    "ترى البيت قريب من الطريق",
    "أمي تقول اللحم في الثلاجة",
    "قلت لأختي القميص قصير عليها",
    "يا سارة كيفك وكيف أمك",
    "صديقتي قاعدة في البيت من الصبح",
    "حطيت القهوة والتمر فوق الصحن",
    "الليلة القمر قريب وحيل زين",
    "يا يمه وين جوالك",
    "قريت الورق كله قبل الدوام",
    "ترى الطريق ضيق والمطر واجد",
    "قالت جدتي الدجاج لذيذ اليوم",
    "تقدرين تجيبين ثلاثة قطع من البقالة",
    "يا نورة عليك القهوة وعلي الشاهي",
    "أبي أشوف بيتك الجديد بكرة",
    "سيارتك قدام الباب يا سارة",
    "النخل قديم في ديرتك يا سارة",
    "قعدنا على البحر لين المغرب",
    "الحقيقة القهوة اليوم قوية",
    "يا نورة ثوبك الجديد زين عليك",
    "الأذان قريب قومي نروح المسجد",
    "قلبي يقول المطر جاي اليوم",
    "يا بنتي ليش وجهك تعبان",
    "قال أخوي السمك في السوق قليل",
    "ولدك قاعد عند الباب يا أم محمد",
    "هذا الوقت حيل حار في الصيف",
    "أمك قالت الغدا لحم ودجاج",
    "نقعد شوي في البر بعدين نروح",
    "خذي التمر معك يا نورة",
    "جينا البيت قبل الأذان بدقايق",
    "الرجال قاعدين في الخيمة من العصر",
    "ذاك الديك يصحي الناس قبل الفجر",
    "يا سارة صديقتك تقول إنها جاية",
    "قلت لك يا سارة الوقت قليل",
    "ما أقدر أنام الليل من الحر",
    "عندك قهوة يا يمه",
    "يا نورة شفتك أمس عند البقالة",
    "زوجي يقول الثلاجة فاضية",
    "هذي القطعة لك يا بنتي",
    "مشينا على الطريق القديم يوم الجمعة",
    "يا نورة عيونك حمرا من قلة النوم",
    "الكلب نايم ورا البيت",
    "يا سارة أخوك قال إنه جاي بعد دقيقة",
    "يا نورة شعرك طويل مثل أمك",
    "اليوم الجمعة نروح لأهلي",
    "ثلاثة دقايق بس وأكون عندك يا يمه",
    "البقرة تحت النخلة من الصبح",
    "قالت سارة القهوة الجديدة لذيذة",
    "كيف بنتك يا أم محمد",
    "يا بنتي أبوك يقول الطريق زحمة",
    "الصحن هذا قديم من بيت جدتي",
    "نسيت جوالي في السيارة",
    "سويت لك قهوة يا سارة",
    "كثير من الناس في السوق اليوم",
    "قومي يا نورة الوقت تأخر",
    "يقرا القرآن كل يوم قبل النوم",
    "وش لون البحر اليوم",
    "قاعدة أطبخ لحم للعشا",
    "ترى الكبير في البيت مشغول",
    "إذا جيت قبل المغرب نروح السوق",
    "قلبك طيب يا نورة",
    "بيض الدجاج في الثلاجة",
    "الصيف هنا حار وطويل",
    "أبي ثوب جديد للعيد",
    "يا نورة ديرتك قريبة من البحر",
    "قصيرة القصة بس حلوة",
    "متى تقولين لأمك",
    "صديقي قال الدوام بكرة",
    "يا يمه وش تبين من السوق",
    "يا بنتي حطيت جوالك فوق الثلاجة",
    "البيت القديم فيه نخلتين",
    "قال الرجال الأذان قريب",
    "الليلة نشرب القهوة عند أهلي",
    "قلت لك لا تروحين البر بروحك",
    "ثنين من الربع قاعدين في الخيمة",
    "يا سارة معك قلم",
    "كيف الدوام معك اليوم يا سارة",
    "قدام البيت نخلة كبيرة",
]

# words used above that were not in LEX yet (added here so the sentence list stays readable)
# fmt: off
LEX |= {
    "جاهزة": "J aː h z a", "لأختي": "l a ʔ u x t i", "عليها": "ʕ a l AY h a", "وكيف": "w i K AY f",
    "والتمر": "w a t t a m r", "وحيل": "w i ħ AY l", "كله": "k u l l a h", "والمطر": "w a l m a tˤ a r",
    "تجيبين": "t i J iː b iː n", "قطع": "Q i tˤ a ʕ", "وعلي": "w a ʕ a l AY", "تعبان": "t a ʕ b aː n",
    "أم": "ʔ u m m", "محمد": "m u ħ a m m a d", "ودجاج": "w i J aː J", "قاعدين": "Q aː ʕ d iː n",
    "العصر": "a l ʕ a sˤ r", "يصحي": "j i sˤ a ħ ħ i", "الفجر": "a l f a J r", "إنها": "ʔ i n n a h a",
    "أنام": "ʔ a n aː m", "أمس": "ʔ a m s", "فاضية": "f aː ðˤ j a", "القطعة": "a l Q i tˤ ʕ a",
    "حمرا": "ħ a m r a", "قلة": "Q i l l a", "نايم": "n aː j i m", "إنه": "ʔ i n n a h", "بعد": "b a ʕ d",
    "طويل": "tˤ i w iː l", "لأهلي": "l a ʔ a h G l i", "وأكون": "w a ʔ a k uː n", "البقرة": "a l b a Q a r a",
    "تحت": "t a ħ a t", "النخلة": "a n n a x G l a", "زحمة": "z a ħ m a", "جوالي": "J a w w aː l i",
    "القرآن": "a l q u r ʔ aː n", "أطبخ": "ʔ a tˤ b u x", "للعشا": "l i l ʕ a ʃ a", "مشغول": "m a ʃ ɣ uː l",
    "قريبة": "Q i r iː b a", "القصة": "a l Q i sˤ sˤ a", "حلوة": "ħ i l w a", "تقولين": "t i Q uː l iː n",
    "لأمك": "l a ʔ u m m i K", "تأخر": "t a ʔ a x x a r", "فيه": "f iː h", "نخلتين": "n a x l a t AY n",
    "تروحين": "t i r uː ħ iː n", "بروحك": "b i r uː ħ i K", "قلم": "Q a l a m", "للعيد": "l i l ʕ iː d",
    "وطويل": "w i tˤ i w iː l", "الجديد": "a l J i d iː d", "الجديدة": "a l J i d iː d a",
    "الخيمة": "a l x AY m a", "الدجاج": "a d d i J aː J", "القديم": "a l Q i d iː m",
    "بدقايق": "b i d i Q aː j i Q", "عند": "ʕ i n d", "قوية": "Q a w i j j a", "تأخرت": "t a ʔ a x x a r t", "كبيرة": "K i b iː r a",
}
# fmt: on


def expand(ph):
    return " ".join(MACROS.get(t, t) for t in ph.split())


def main():
    rows, feats, missing = [], Counter(), set()
    for k, s in enumerate(SENTENCES, 1):
        words = s.split()
        missing |= {w for w in words if w not in LEX}
        if any(w not in LEX for w in words):
            continue
        ph = " | ".join(expand(LEX[w]) for w in words)
        f = Counter(re.findall(r"\{([A-Z]+):", ph))
        feats.update(f)
        rows.append(
            {
                "id": f"nm_{k:03d}",
                "text": s,
                "phonemes": ph,
                "features": dict(f),
                "split": "markers",
                "text_source": "claude-opus-5.5",
            }
        )
    if missing:
        raise SystemExit(f"words not in LEX: {sorted(missing)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "test.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    refs = [json.loads(l) for l in (ROOT / "outputs" / "eval" / "smoke" / "refs.jsonl").read_text().splitlines()]
    with open(OUT / "refs.jsonl", "w", encoding="utf-8") as f:
        for k, r in enumerate(rows):
            f.write(json.dumps({**refs[k % len(refs)], "id": r["id"]}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} sentences -> {OUT / 'test.jsonl'} (+ refs.jsonl, {len(refs)} reference clips reused)")
    print("slots per feature:", dict(feats.most_common()))


if __name__ == "__main__":
    main()

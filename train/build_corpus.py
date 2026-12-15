#!/usr/bin/env python3
"""Build the Malay compact-model training corpus.

Sources:
  * Tatoeba Malay (zsm_sentences.tsv.bz2, CC BY 2.0 FR)
  * Malay Wikipedia (wikimedia/wikipedia 20231101.ms, CC BY-SA 4.0)
  * number/date/currency/code-switch templates written for this project

Sentences are normalised with the same Suarify ms_norm and filtered through the
same G2P used by the compact model, so every row can be phonemised exactly as at
inference. Output: corpus_ml.json {train:[{id,text,source}], held:[...]}.
"""
from __future__ import annotations

import argparse
import bz2
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "g2p"))
from ms_g2p import G2P, VOCAB  # noqa: E402
from ms_norm import normalize  # noqa: E402

G2P_OPTIONS = dict(stress=False, r="r", diph="glide", final_a="a")
LATIN_OK = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"()%&/+–—-]+$")
FUNCTION_WORDS = {"yang", "dan", "di", "ke", "ialah", "adalah", "untuk", "dengan", "pada", "dalam",
                  "tidak", "ini", "itu", "akan", "telah", "dari", "oleh", "sebagai", "juga", "atau",
                  "boleh", "ada", "merupakan", "kerana", "bagi", "seperti", "lebih", "serta", "turut",
                  "kepada", "bahawa", "mereka", "kita", "saya", "anda", "kami", "beliau", "nya", "menjadi",
                  "mempunyai", "terdapat", "seorang", "sebuah", "para", "tahun", "hari", "orang", "benda"}
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def clean_text(s: str) -> str:
    s = s.replace("\u00a0", " ").replace("\u200b", "")
    s = re.sub(r"\[\d+\]", "", s)
    s = re.sub(r"\{\{[^}]*\}\}", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def good_sentence(text: str, g2p: G2P, min_w=3, max_w=22, min_t=12, max_t=120):
    text = clean_text(text)
    if not text or not LATIN_OK.match(text):
        return None
    words = [w for w in re.findall(r"[A-Za-z]+", text)]
    if not (min_w <= len(words) <= max_w):
        return None
    # reject mostly non-Malay/odd tokens
    low = {w.lower() for w in words}
    if not (low & FUNCTION_WORDS):
        return None
    if sum(ch.isdigit() for ch in text) > 0.22 * len(text):
        return None
    norm = normalize(text).strip()
    if not norm:
        return None
    ph = g2p(norm).strip()
    if not any(c.isalpha() and c in VOCAB for c in ph):
        return None
    ids = g2p.tokens(ph)
    T = len(ids)
    if not (min_t <= T <= max_t):
        return None
    # avoid pathological phoneme strings
    if any(ch * 4 in ph for ch in "aeiouə"):
        return None
    return {"text": norm, "ps": ph, "T": T}


def tatoeba_candidates(path: Path, g2p: G2P):
    out = []
    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            sid, text = parts[0], parts[2]
            r = good_sentence(text, g2p)
            if r:
                r.update({"id": f"tat_{sid}", "source": "tatoeba"})
                out.append(r)
    return out


def wiki_candidates(path: Path, g2p: G2P, max_articles: int = 40000):
    import pyarrow.parquet as pq
    out = []
    seen = set()
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches(batch_size=2000, columns=["id", "text"]):
        rows = batch.to_pylist()
        for row in rows:
            n += 1
            text = row.get("text") or ""
            if not text.strip():
                continue
            for sent in SENT_SPLIT.split(clean_text(text)):
                sent = sent.strip()
                if not (20 <= len(sent) <= 200):
                    continue
                if "(" in sent or ")" in sent or ":" in sent or ";" in sent:
                    continue
                r = good_sentence(sent, g2p, min_w=4, max_w=22, min_t=15, max_t=120)
                if r and r["text"] not in seen:
                    seen.add(r["text"])
                    r.update({"id": f"wiki_{row['id']}", "source": "wikipedia"})
                    out.append(r)
            if len(out) >= 12000 or n >= max_articles:
                return out
    return out


def templates():
    days = ["Isnin", "Selasa", "Rabu", "Khamis", "Jumaat", "Sabtu", "Ahad"]
    months = ["Januari", "Februari", "Mac", "April", "Mei", "Jun", "Julai", "Ogos", "September", "Oktober", "November", "Disember"]
    items = ["buku", "telefon", "kereta", "rumah", "tiket", "komputer", "meja", "kerusi", "beg", "kasut"]
    places = ["Kuala Lumpur", "Petaling Jaya", "Johor Bahru", "Pulau Pinang", "Ipoh", "Melaka", "Kota Kinabalu", "Kuching", "Shah Alam", "Seremban"]
    out = []
    rnd = random.Random(20261215)
    for i in range(20):
        out.append(f"Harga {items[i % len(items)]} itu ialah RM{rnd.randint(5, 999)}.{rnd.randint(0, 99):02d}.")
    for i in range(20):
        day = days[i % 7]; date = rnd.randint(1, 28); month = months[(i * 3) % 12]; year = rnd.choice([2024, 2025, 2026])
        out.append(f"Mesyuarat itu akan diadakan pada hari {day}, {date} {month} {year}.")
    for i in range(20):
        pct = rnd.choice([1.5, 2.8, 3.5, 4.2, 5.0, 6.5, 7.8, 8.5])
        out.append(f"Kadar faedah tahunan ialah {pct}%.")
    for i in range(20):
        phone = f"01{rnd.randint(1, 9)}-{rnd.randint(100, 999)} {rnd.randint(1000, 9999)}"
        out.append(f"Sila hubungi {rnd.choice(['Encik', 'Puan', 'Cik'])} {rnd.choice(['Ahmad', 'Siti', 'Rajesh', 'Mei Ling', 'Farid'])} di {phone}.")
    for i in range(20):
        out.append(f"Tolong {rnd.choice(['save', 'hantar', 'semak', 'buka', 'tutup'])} nombor ini dalam {rnd.choice(['phone', 'komputer', 'dokumen'])} {rnd.choice(['saya', 'tuan', 'puan'])}.")
    for i in range(20):
        out.append(f"Bas ke {rnd.choice(places)} akan bertolak pada pukul {rnd.randint(6, 22)}.{rnd.choice(['00', '15', '30', '45'])} {rnd.choice(['pagi', 'petang', 'malam'])}.")
    for i in range(20):
        out.append(f"Kami memerlukan {rnd.randint(2, 50)} {rnd.choice(['unit', 'buah', 'helai', 'keping', 'botol'])} {rnd.choice(items)} untuk program ini.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tatoeba", default="/tmp/malay_corpus/zsm_sentences.tsv.bz2")
    ap.add_argument("--wiki", default="/tmp/malay_corpus/wiki/20231101.ms/train-00000-of-00001.parquet")
    ap.add_argument("--out", default=str(ROOT / "train" / "corpus_ml.json"))
    ap.add_argument("--n-train-tat", type=int, default=1900)
    ap.add_argument("--n-train-wiki", type=int, default=1250)
    ap.add_argument("--n-train-tpl", type=int, default=100)
    ap.add_argument("--n-held-tat", type=int, default=100)
    ap.add_argument("--n-held-wiki", type=int, default=50)
    ap.add_argument("--n-held-tpl", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261215)
    A = ap.parse_args()
    g2p = G2P(**G2P_OPTIONS)
    rnd = random.Random(A.seed)

    tat = tatoeba_candidates(Path(A.tatoeba), g2p)
    print("tatoeba candidates:", len(tat), flush=True)
    rnd.shuffle(tat)
    need_tat = A.n_train_tat + A.n_held_tat
    if len(tat) < need_tat:
        raise SystemExit(f"only {len(tat)} tatoeba candidates, need {need_tat}")
    tat_held, tat_train = tat[:A.n_held_tat], tat[A.n_held_tat:need_tat]

    wiki = []
    if Path(A.wiki).exists():
        wiki = wiki_candidates(Path(A.wiki), g2p)
    print("wikipedia candidates:", len(wiki), flush=True)
    rnd.shuffle(wiki)
    need_w = A.n_train_wiki + A.n_held_wiki
    if len(wiki) < need_w:
        raise SystemExit(f"only {len(wiki)} wiki candidates, need {need_w}")
    wiki_held, wiki_train = wiki[:A.n_held_wiki], wiki[A.n_held_wiki:need_w]

    tpl_ok = []
    seen = {r["text"] for r in tat_train + tat_held + wiki_train + wiki_held}
    for t in templates():
        r = good_sentence(t, g2p, min_w=3, max_w=26, min_t=12, max_t=140)
        if r and r["text"] not in seen:
            seen.add(r["text"]); r.update({"id": f"tpl_{len(tpl_ok):03d}", "source": "template"}); tpl_ok.append(r)
    print("template candidates:", len(tpl_ok), flush=True)
    rnd.shuffle(tpl_ok)
    tpl_held, tpl_train = tpl_ok[:A.n_held_tpl], tpl_ok[A.n_held_tpl:A.n_held_tpl + A.n_train_tpl]

    # Held-out also includes the 8 fixed evaluation sentences (converted to single sentence rows where needed;
    # they are kept for the final comparison/ASR and must never be in train).
    fixed = [
        "Selamat pagi, apa khabar?", "Saya mahu makan nasi lemak.",
        "Hari ini cuaca sangat panas, jadi kita pergi ke pantai.",
        "Boleh saya dapatkan tiket bas ke Kuala Lumpur?",
        "Dia bekerja di bank dan tinggal di Petaling Jaya.",
        "Terima kasih kerana membantu saya menyiapkan kerja rumah ini.",
        "Kanak-kanak itu bermain bola di padang.",
        "Kontrak sewa perlu ditandatangani sebelum hari Jumaat.",
        "Tolong save nombor ni dalam phone Dato.", "Kadar faedah tahunan ialah 1.8%.",
    ]
    fixed_rows = []
    for i, t in enumerate(fixed):
        r = good_sentence(t, g2p, min_w=2, max_w=26, min_t=8, max_t=140)
        if r and r["text"] not in seen:
            seen.add(r["text"]); r.update({"id": f"eval_{i:02d}", "source": "eval"}); fixed_rows.append(r)

    train = tat_train + wiki_train + tpl_train
    held = tat_held + wiki_held + tpl_held + fixed_rows
    rnd.shuffle(train); rnd.shuffle(held)
    out = {
        "license": {"tatoeba": "CC BY 2.0 FR", "wikipedia": "CC BY-SA 4.0", "templates": "project"},
        "seed": A.seed,
        "train": [{"id": r["id"], "text": r["text"], "source": r["source"]} for r in train],
        "held": [{"id": r["id"], "text": r["text"], "source": r["source"]} for r in held],
    }
    Path(A.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {A.out}: {len(train)} train, {len(held)} held")
    from collections import Counter
    print("train sources:", Counter(r["source"] for r in train), "held:", Counter(r["source"] for r in held))
    print("sample train:", [r["text"] for r in train[:5]])
    print("sample held:", [r["text"] for r in held[:5]])


if __name__ == "__main__":
    main()

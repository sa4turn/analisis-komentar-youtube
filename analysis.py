"""Pengolahan komentar mengikuti notebook Kelompok Spongebob."""
import re
import unicodedata
from functools import lru_cache

import emoji
import pandas as pd
from lingua import Language, LanguageDetectorBuilder


# Kamus normalisasi informal
normalization_dict = {
    "bgt": "banget", "bgtt": "banget", "bangettt": "banget",
    "yg": "yang", "gak": "tidak", "ga": "tidak", "ngga": "tidak",
    "gk": "tidak", "engga": "tidak", "enggak": "tidak",
    "kalo": "kalau", "klo": "kalau", "kl": "kalau",
    "krn": "karena", "karna": "karena", "jd": "jadi",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah",
    "blm": "belum", "belom": "belum", "bkn": "bukan",
    "dgn": "dengan", "dr": "dari",
    "tp": "tapi", "tpi": "tapi", "trs": "terus",
    "aja": "saja", "aj": "saja", "pls": "please",
    "plis": "please", "thx": "thanks",
    "makasih": "terima kasih",
    "gpp": "tidak apa apa", "gapapa": "tidak apa apa",
    "cm": "cuma", "cuman": "cuma", "pgn": "ingin",
    "pengen": "ingin", "bbrp": "beberapa", "org": "orang",
    "gw": "aku", "gue": "aku", "lu": "kamu",
    "lo": "kamu", "kak": "kakak"
}

norm_pattern = re.compile(
    r"(?<!\w)(" + "|".join(
        map(re.escape, sorted(normalization_dict, key=len, reverse=True))
    ) + r")(?!\w)",
    flags=re.IGNORECASE
)

def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Emoji to text
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ")

    # Remove URL and username
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"(?<!\w)@\w+", " ", text)

    # Remove hashtag symbol, keep its text
    text = re.sub(r"#([\w]+)", r"\1", text)

    # Case folding
    text = text.lower()

    # Reduce repeated characters
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # Normalize informal words
    text = norm_pattern.sub(
        lambda m: normalization_dict[m.group(0).lower()],
        text
    )

    # Remove unnecessary symbols
    text = re.sub(r"[^\w\s.,!?']", " ", text)

    # Reduce repeated punctuation
    text = re.sub(r"([!?.,])\1+", r"\1", text)

    # Clean whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text



LANGUAGES = ("Indonesia", "Inggris", "Campuran ID–EN", "Tidak terdeteksi")
COLUMNS = ("comment_id", "comment", "published_at", "updated_at", "like_count",
           "reply_count", "comment_type")


@lru_cache(maxsize=1)
def detector():
    return LanguageDetectorBuilder.from_languages(Language.INDONESIAN, Language.ENGLISH).build()


@lru_cache(maxsize=16000)
def word_language(word):
    return detector().detect_language_of(word)


def language_of(text):
    words = re.findall(r"\b[a-zA-ZÀ-ÿ]+\b", text)
    if len(text.strip()) < 3 or len(words) < 2:
        return LANGUAGES[3]
    votes = [word_language(word) for word in words]
    indonesian = votes.count(Language.INDONESIAN)
    english = votes.count(Language.ENGLISH)
    total = indonesian + english
    if total == 0:
        return LANGUAGES[3]
    if min(indonesian, english) / total >= 0.2:
        return LANGUAGES[2]
    return LANGUAGES[0] if indonesian > english else LANGUAGES[1]


def prepare(frame):
    if "comment" not in frame.columns:
        raise ValueError("CSV perlu kolom comment yang berisi teks komentar.")
    data = frame[[c for c in COLUMNS if c in frame]].copy()
    if "comment_type" in data:
        data = data[data["comment_type"].str.strip().str.lower().eq("top_level")].copy()
    top_level = len(data)
    data["comment"] = data["comment"].fillna("").astype(str).str.strip()
    data = data[data["comment"].ne("")].copy()
    if "comment_id" in data:
        ids = data["comment_id"].fillna("").str.strip()
        data = data[ids.eq("") | ~ids.duplicated()].copy()
    data["clean_text"] = data["comment"].map(preprocess_text)
    data = data[data["clean_text"].ne("")].drop_duplicates("clean_text").reset_index(drop=True)
    return data, top_level


def distribution(series, categories):
    counts = series.value_counts().reindex(categories, fill_value=0)
    return pd.DataFrame({"Kategori": counts.index, "Jumlah": counts.values,
                         "Persen": 100 * counts.values / max(len(series), 1)})

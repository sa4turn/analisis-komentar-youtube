import re
import time
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import requests

from analysis import COLUMNS


def video_id(value):
    raw = value.strip()
    if re.fullmatch(r"[\w-]{11}", raw, flags=re.ASCII):
        return raw
    url = urlsplit(raw if "://" in raw else "https://" + raw)
    host = url.hostname
    path = url.path.strip("/").split("/")
    candidate = ""
    if url.scheme in ("https", "http"):
        if host in ("youtu.be", "www.youtu.be") and len(path) == 1:
            candidate = path[0]
        elif host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
            if path == ["watch"]:
                candidate = parse_qs(url.query).get("v", [""])[0]
            elif len(path) == 2 and path[0] in ("shorts", "embed", "live"):
                candidate = path[1]
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        return candidate
    raise ValueError("Masukkan link satu video YouTube atau ID video 11 karakter.")


ERRORS = {
    "commentsDisabled": "Pemilik video menonaktifkan komentar.",
    "videoNotFound": "Video tidak ditemukan atau tidak dapat diakses.",
    "quotaExceeded": "Kuota YouTube Data API proyek ini sudah habis.",
    "dailyLimitExceeded": "Batas harian YouTube Data API sudah tercapai.",
    "keyInvalid": "API key tidak valid. Periksa YOUTUBE_API_KEY.",
    "accessNotConfigured": "Aktifkan YouTube Data API v3 di proyek Google Cloud pemilik key.",
    "forbidden": "Akses ditolak. Periksa visibilitas video dan pembatasan API key.",
}


def fetch_page(session, params, key, resource="commentThreads"):
    for attempt in range(3):
        try:
            response = session.get(f"https://www.googleapis.com/youtube/v3/{resource}",
                                   params=params, headers={"X-Goog-Api-Key": key}, timeout=(8, 35))
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise ValueError("Koneksi ke YouTube terputus. Coba ulangi analisis.") from None
        else:
            if response.ok:
                return response.json()
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                try:
                    errors = response.json()["error"]["errors"]
                    reason = errors[0]["reason"]
                except (ValueError, KeyError, IndexError, TypeError):
                    reason = ""
                raise ValueError(ERRORS.get(reason, f"YouTube menolak permintaan (HTTP {response.status_code}). Periksa API key, izin API, dan kuota proyek."))
        time.sleep(2 ** attempt)


def video_title(video, key):
    with requests.Session() as session:
        page = fetch_page(session, {"part": "snippet", "id": video,
                                    "fields": "items(snippet/title)"}, key, resource="videos")
    items = page.get("items", [])
    return items[0]["snippet"]["title"] if items else None


def fetch_comments(video, key, limit=None, progress=lambda n: None):
    """Return rows and whether YouTube had another page at the selected limit."""
    rows, seen_tokens = [], set()
    token = None
    with requests.Session() as session:
        while True:
            params = {"part": "snippet", "videoId": video, "textFormat": "plainText",
                      "order": "time", "maxResults": min(100, limit - len(rows)) if limit else 100,
                      "fields": "nextPageToken,items(snippet(totalReplyCount,topLevelComment(id,snippet(textDisplay,publishedAt,updatedAt,likeCount))))"}
            if token:
                params["pageToken"] = token
            page = fetch_page(session, params, key)
            for thread in page.get("items", []):
                info = thread["snippet"]
                comment = info["topLevelComment"]
                s = comment["snippet"]
                rows.append((comment["id"], s["textDisplay"], s["publishedAt"], s["updatedAt"],
                             s.get("likeCount", 0), info.get("totalReplyCount", 0), "top_level"))
            progress(len(rows))
            token = page.get("nextPageToken")
            if not token or (limit and len(rows) >= limit):
                return pd.DataFrame(rows, columns=COLUMNS), bool(token)
            if token in seen_tokens:
                raise ValueError("YouTube mengulang halaman yang sama. Ulangi pengambilan data.")
            seen_tokens.add(token)

"""Model lists for the node dropdowns, read live from MartLLM's model list (no key needed).

The answer is kept in memory for 5 minutes. ComfyUI asks for the lists when it
loads and whenever you press R (Refresh node definitions), so a new model shows
up without updating the pack. With no network the last list read is used, and
before any was read, the one shipped in models_cache.json. Refresh that file with:

    python3 martllm_models.py --write-cache
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request

try:
    from . import martllm_client as ull
except ImportError:  # run as a script, or imported flat in the tests
    import martllm_client as ull

MODELS_URL = (os.environ.get("MARTLLM_MODELS_URL") or os.environ.get("UBERLLM_MODELS_URL")
              or ull.BASE_URL + "/v1/models?type=image,video")
CACHE_FILE = os.path.join(ull.PACK_DIR, "models_cache.json")
KINDS = ("t2v", "i2v", "v2v", "image", "image_edit")
PATHS = {"t2v": ull.VIDEO_PATH, "i2v": ull.VIDEO_PATH, "v2v": ull.VIDEO_PATH, "image": ull.IMAGE_PATH,
         "image_edit": ull.EDIT_PATH}
# What the list calls a model that changes a video it is given (media_options.features).
SOURCE_VIDEO_FEATURES = {"video-to-video", "video-extend", "motion-control", "lip-sync", "video-upscale",
                         "video-tool"}
# A model that makes a new clip, maybe following reference pictures, videos or recordings (its list may
# say it takes video and audio): Text/Image to Video, never Video to Video.
MAKES_NEW_FEATURES = {"text-to-video", "image-to-video", "reference_images", "reference_videos", "talking-avatar"}
TTL = 300          # seconds a list read from MartLLM is used before it is read again
RETRY_AFTER = 60   # seconds to wait after a failed read, so a dead network never slows every click

_lock = threading.Lock()
_state: dict = {"lists": None, "read_at": 0.0, "failed_at": 0.0, "live": False}


def kinds_of(m: dict) -> list[str]:
    """The dropdowns a model belongs in; [] to leave it out."""
    if not m.get("available") or m.get("nsfw"):
        return []
    inp, ends = m.get("input_modalities") or [], m.get("endpoints") or []
    if ull.EDIT_PATH in ends:
        return ["image_edit"]
    if ull.IMAGE_PATH in ends:
        return ["image"]
    if ull.VIDEO_PATH in ends:
        features = set((m.get("media_options") or {}).get("features") or [])
        if "follow-up" in features:  # continues one of your own jobs (source_job): no node sends that yet
            return []
        # A model that changes the video it is given (edit, extend, motion control, lip sync, upscale):
        # its list says so, or it takes a video and is not one that makes a new clip. A text or picture
        # to video model that also takes reference videos stays with those (Image to Video sends them).
        if features & SOURCE_VIDEO_FEATURES or ("video" in inp and not features & MAKES_NEW_FEATURES):
            return ["v2v"]
        # A model that takes a picture may or may not also work from text alone; the list does not
        # say. It is offered for both, and MartLLM answers "needs a picture" before any charge.
        return ["i2v", "t2v"] if "image" in inp else ["t2v"]
    return []


def group(models: list[dict]) -> dict[str, list[str]]:
    """{"t2v": [...], "i2v": [...], "v2v": [...], "image": [...], "image_edit": [...], "video_resolutions": [...],
    "image_resolutions": [...]}: ids in alphabetical order; in t2v the text-only models come first."""
    ids: dict[str, set] = {k: set() for k in KINDS}
    text_only: set = set()
    res: dict[str, set] = {"video": set(), "image": set()}
    for m in models:
        kinds = kinds_of(m)
        for k in kinds:
            ids[k].add(m["id"])
        if kinds == ["t2v"]:
            text_only.add(m["id"])
        if kinds:
            family = "image" if kinds[0].startswith("image") else "video"
            for row in (m.get("pricing") or {}).get("resolutions") or []:
                if row.get("resolution"):
                    res[family].add(str(row["resolution"]))
    out = {k: sorted(v) for k, v in ids.items()}
    out["t2v"] = sorted(text_only) + sorted(ids["t2v"] - text_only)
    out["video_resolutions"] = sorted(res["video"], key=_res_rank)
    out["image_resolutions"] = sorted(res["image"], key=_res_rank)
    return out


def _res_rank(r: str) -> tuple:
    low = r.lower()
    digits = "".join(ch for ch in low if ch.isdigit() or ch == ".")
    n = float(digits) if digits.replace(".", "", 1).isdigit() else 0.0
    return (n * 1000 if low.endswith("k") else n, r)


def fetch(timeout: float = 4) -> list[dict]:
    req = urllib.request.Request(MODELS_URL, headers={"User-Agent": ull.USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["data"]


def _shipped() -> dict[str, list[str]]:
    with open(CACHE_FILE, encoding="utf-8") as f:
        return json.load(f)


def lists(force: bool = False) -> dict[str, list[str]]:
    """The current lists. Never raises: with no network it answers the last or the shipped list."""
    now = time.monotonic()
    with _lock:
        fresh = _state["lists"] is not None and _state["live"] and now - _state["read_at"] < TTL
        cooling = _state["failed_at"] and now - _state["failed_at"] < RETRY_AFTER
        if force or not (fresh or (cooling and _state["lists"] is not None)):
            try:
                got = group(fetch())
                if not all(got[k] for k in KINDS):
                    raise ValueError("the model list came back incomplete")
                _state.update(lists=got, read_at=now, live=True, failed_at=0.0)
            except Exception:  # offline, blocked or a bad answer: keep what we have
                _state["failed_at"] = now
                if _state["lists"] is None:
                    _state.update(lists=_shipped(), read_at=now, live=False)
        return _state["lists"]


def path_for(model: str) -> str | None:
    """The route a listed model is sent to; None for a model not in the lists."""
    current = lists()
    for kind in KINDS:
        if model in current[kind]:
            return PATHS[kind]
    return None


if __name__ == "__main__" and "--write-cache" in sys.argv:
    fresh_lists = group(fetch(timeout=30))
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(fresh_lists, f, indent=1)
        f.write("\n")
    print({k: len(v) for k, v in fresh_lists.items()})

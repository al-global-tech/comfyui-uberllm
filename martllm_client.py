"""HTTP client for the MartLLM API (https://martllm.com/docs/media).

Standard library only, so the pack adds no dependency to ComfyUI. Nothing in
here imports ComfyUI, torch or numpy, which keeps it testable on its own.

The API key never appears in a workflow: it is read from the MARTLLM_API_KEY
environment variable or from a small local file (see key_files()).
"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import random
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

VERSION = "1.2.0"
BASE_URL = (os.environ.get("MARTLLM_BASE_URL") or os.environ.get("UBERLLM_BASE_URL") or "https://api.martllm.com").rstrip("/")
USER_AGENT = "comfyui-martllm/" + VERSION
KEYS_URL = "https://martllm.com/dashboard/keys"
CREDITS_URL = "https://martllm.com/dashboard/credits"
ACTIVITY_URL = "https://martllm.com/dashboard/activity"
PACK_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_FILE_NAME = "martllm_api_key.txt"

IMAGE_PATH = "/v1/images/generations"
EDIT_PATH = "/v1/images/edits"
VIDEO_PATH = "/v1/video/generations"
FILES_PATH = "/v1/files"
MAX_UPLOAD_BYTES = 50 << 20  # a video (MP4 or MOV) or a recording (MP3, WAV, M4A, AAC, OGG) sent as a file
TERMINAL = {"succeeded", "failed", "canceled", "expired"}
AUTO = "auto"


class MartLLMError(Exception):
    """An error with a message a person can act on."""

    def __init__(self, message: str, status: int = 0, code: str = "", request_id: str = ""):
        super().__init__(message)
        self.status, self.code, self.request_id = status, code, request_id


# ---------------------------------------------------------------- the key

def key_files() -> list[str]:
    """Where a key file is looked for, in order. The first one that holds a key wins."""
    files = [os.environ.get("MARTLLM_KEY_FILE") or "",
             os.path.join(os.path.expanduser("~"), ".martllm", "api_key"),
             os.path.join(PACK_DIR, KEY_FILE_NAME)]
    return [f for f in files if f]


def resolve_key() -> str:
    key = (os.environ.get("MARTLLM_API_KEY") or os.environ.get("UBERLLM_API_KEY") or "").strip()
    if key:
        return key
    for path in key_files():
        try:
            with open(path, encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip().strip("\"'")
                    if line and not line.startswith("#"):
                        return line.split("=", 1)[1].strip().strip("\"'") if "=" in line else line
        except OSError:
            continue
    raise MartLLMError(
        "No MartLLM API key found. Set the MARTLLM_API_KEY environment variable before starting ComfyUI, "
        f"or save the key as one line in the file {key_files()[-1]} and run again. Make a key at {KEYS_URL}.")


def _scrub(text: str, key: str | None) -> str:
    return text.replace(key, "ull_***") if key else text


# ---------------------------------------------------------------- requests

def _sleep(seconds: float, should_stop=None) -> None:
    """Sleep in short slices so a cancel in ComfyUI is noticed within a quarter second."""
    end = time.monotonic() + seconds
    while True:
        if should_stop:
            should_stop()
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.25, left))


def run_stoppable(fn, should_stop=None):
    """Run a blocking call while checking should_stop() (which raises to cancel).
    On cancel the call is left to finish in the background and its answer is dropped."""
    if should_stop is None:
        return fn()
    box: dict = {}

    def work():
        try:
            box["value"] = fn()
        except BaseException as e:  # handed to the caller below
            box["error"] = e

    t = threading.Thread(target=work, daemon=True, name="martllm-request")
    t.start()
    while t.is_alive():
        should_stop()
        t.join(0.25)
    if "error" in box:
        raise box["error"]
    return box["value"]


def _friendly(status: int, body: bytes, request_id: str = "") -> MartLLMError:
    """MartLLM's own message, in plain words, plus what to do for the common cases."""
    code, message = "", ""
    try:
        err = json.loads(body.decode("utf-8", "replace")).get("error") or {}
        code, message = str(err.get("code") or ""), str(err.get("message") or "")
    except (ValueError, AttributeError):
        message = body.decode("utf-8", "replace").strip()[:300]
    if status == 401:
        text = (f"MartLLM did not accept the API key ({message or 'no reason given'}) "
                f"Check it, or make a new one at {KEYS_URL}.")
    elif code == "insufficient_credits":
        text = f"Your MartLLM balance is too low for this. Add credit at {CREDITS_URL}. ({message})"
    elif code == "max_cost_too_low":
        text = f"This can cost more than your max_cost, so nothing was made or charged. ({message})"
    elif status == 429:
        text = f"Too many requests to MartLLM right now. Wait a few seconds and run it again. ({message})"
    elif message:
        text = "MartLLM: " + message
    else:
        text = f"MartLLM answered with an error (HTTP {status}) and no message. Try again in a minute."
    if request_id:
        text += f" (request {request_id})"
    return MartLLMError(text, status, code, request_id)


def _retry_after(headers, attempt: int) -> float:
    try:
        wait = float(headers.get("Retry-After") or 0)
    except (TypeError, ValueError):
        wait = 0.0
    backoff = min(8.0, 2.0 ** attempt) + random.uniform(0, 0.5)
    return min(30.0, wait) if wait > 0 else backoff


def request(method: str, path: str, key: str | None = None, body: dict | bytes | None = None,
            headers: dict | None = None, timeout: float = 120, safe_to_repeat: bool | None = None,
            tries: int = 4, should_stop=None) -> tuple[int, dict]:
    """Send one request; answer (status, json). A refusal raises MartLLMError.

    Network errors are retried with backoff. A request that may not be sent twice
    (safe_to_repeat=False: it could be made and billed twice) is retried only when it
    never reached MartLLM, or was turned away as too many requests."""
    url = path if path.startswith("http") else BASE_URL + path
    if safe_to_repeat is None:
        safe_to_repeat = method in ("GET", "DELETE")
    # bytes go as they are (an upload, with its own Content-Type in headers); anything else as JSON.
    data = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if data is not None and not isinstance(body, bytes):
        h["Content-Type"] = "application/json"
    if key:
        h["Authorization"] = "Bearer " + key
    h.update(headers or {})
    for attempt in range(tries):
        last = attempt == tries - 1
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            err = _friendly(e.code, e.read(), e.headers.get("X-Request-Id") or "")
            # no_available_provider is MartLLM's final answer after its own retries: say it, don't hammer.
            again = e.code == 429 or (safe_to_repeat and e.code in (502, 503, 504)
                                      and err.code != "no_available_provider")
            if last or not again:
                raise MartLLMError(_scrub(str(err), key), err.status, err.code, err.request_id) from None
            _sleep(_retry_after(e.headers, attempt), should_stop)
        except urllib.error.URLError as e:
            # urllib wraps only failures while connecting or sending: MartLLM never got the request.
            if last:
                raise MartLLMError(_scrub(f"Could not reach MartLLM ({e.reason}). Check your internet "
                                          "connection and run it again.", key)) from None
            _sleep(_retry_after({}, attempt), should_stop)
        except (OSError, http.client.HTTPException, ValueError) as e:
            # The connection broke (or the answer was cut) after the request was sent.
            if last or not safe_to_repeat:
                hint = "" if safe_to_repeat else (" It may still have been made and charged: "
                                                  f"check {ACTIVITY_URL} before running it again.")
                raise MartLLMError(_scrub(f"The connection to MartLLM broke while waiting for the answer "
                                          f"({type(e).__name__}: {e}).{hint}", key)) from None
            _sleep(_retry_after({}, attempt), should_stop)
    raise AssertionError("unreachable")


def _same_host(url: str) -> bool:
    return urllib.parse.urlsplit(url).netloc == urllib.parse.urlsplit(BASE_URL).netloc


def download(url: str, key: str, dest: str, timeout: float = 300, tries: int = 4, should_stop=None) -> str:
    """Download a result file to dest. The key is sent only to MartLLM's own address."""
    if url.startswith("/"):
        url = BASE_URL + url
    h = {"User-Agent": USER_AGENT}
    if _same_host(url):
        h["Authorization"] = "Bearer " + key
    tmp = dest + ".part"
    try:
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r, \
                        open(tmp, "wb") as f:
                    while True:
                        if should_stop:
                            should_stop()
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                os.replace(tmp, dest)
                return dest
            except urllib.error.HTTPError as e:
                err = _friendly(e.code, e.read(), e.headers.get("X-Request-Id") or "")
                if attempt == tries - 1 or e.code not in (429, 502, 503, 504):
                    raise MartLLMError(_scrub(str(err), key), err.status, err.code, err.request_id) from None
                _sleep(_retry_after(e.headers, attempt), should_stop)
            except (OSError, http.client.HTTPException) as e:
                if attempt == tries - 1:
                    raise MartLLMError(_scrub(f"Could not download the result from MartLLM ({e}). "
                                              f"It is kept for a while: see {ACTIVITY_URL}.", key)) from None
                _sleep(_retry_after({}, attempt), should_stop)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    raise AssertionError("unreachable")


def fetch_bytes(url: str, key: str, should_stop=None) -> bytes:
    """A small result (a picture) into memory, with the same retries as download()."""
    with tempfile.TemporaryDirectory() as d:
        with open(download(url, key, os.path.join(d, "file"), timeout=120, should_stop=should_stop), "rb") as f:
            return f.read()


# ---------------------------------------------------------------- what a model takes, files in

SCHEMA_TTL = 300  # seconds a model's settings, read from MartLLM, are used before being read again
_schemas: dict = {}
_uploads: dict = {}  # sha256 of the bytes -> (file id, unix time it stops being kept)
_cache_lock = threading.Lock()


def model_settings(model: str, should_stop=None) -> dict:
    """The settings a model's requests take (GET /v1/models/{id}: parameters.properties), read once
    every 5 minutes. It says which field a video or a recording goes in, and whether it is a list."""
    now = time.monotonic()
    with _cache_lock:
        hit = _schemas.get(model)
        if hit and now - hit[0] < SCHEMA_TTL:
            return hit[1]
    _, info = request("GET", "/v1/models/" + urllib.parse.quote(model, safe="/"), timeout=30, tries=5,
                      should_stop=should_stop)
    props = (info.get("parameters") or {}).get("properties") or {}
    with _cache_lock:
        _schemas[model] = (now, props)
    return props


# The fields a video or a recording can go in, in the order they are looked for: the video a tool
# changes first, then reference videos a new clip follows.
MEDIA_FIELDS = {"video": ("video_url", "reference_video_urls", "video_urls"),
                "audio": ("audio_url", "audio_urls")}


def media_field(settings: dict, kind: str) -> tuple[str, bool, int] | None:
    """Where a model takes a video (kind "video") or a recording ("audio"): (field, is a list, most it
    takes); None when it takes none."""
    for name in MEDIA_FIELDS[kind]:
        spec = settings.get(name)
        if isinstance(spec, dict):
            many = spec.get("type") == "array"
            return name, many, int(spec.get("maxItems") or (99 if many else 1))
    return None


def place_media(model: str, settings: dict, kind: str, count: int) -> tuple[str, bool] | None:
    """The field `count` videos or recordings go in, or a MartLLMError (before anything is uploaded
    or charged) when the model takes none, or fewer."""
    if count <= 0:
        return None
    where = media_field(settings, kind)
    what = "video" if kind == "video" else "recording"
    if where is None:
        raise MartLLMError(f"{model} takes no {what}. Disconnect it, or pick a model that takes one. "
                           "Nothing was charged.")
    name, many, most = where
    if count > most:
        raise MartLLMError(f"{model} takes at most {most} {what}{'' if most == 1 else 's'}; {count} are "
                           "connected. Nothing was charged.")
    return name, many


def upload_file(key: str, data: bytes, filename: str, content_type: str, should_stop=None) -> str:
    """Keep a video or a recording as a file of the account (POST /v1/files, kept 24 hours) and answer
    its id, which any request takes in place of a link. The same bytes are uploaded once."""
    if len(data) > MAX_UPLOAD_BYTES:
        kind = "video" if content_type.startswith("video/") else "recording"
        raise MartLLMError(f"The {kind} is {len(data) / 1048576:.0f} MB; MartLLM takes up to 50 MB. "
                           f"Send a shorter or smaller one. Nothing was charged.")
    digest = hashlib.sha256(data).hexdigest()
    with _cache_lock:
        kept = _uploads.get(digest)
    if kept and kept[1] - time.time() > 3600:  # still kept for an hour or more: a queued job can read it
        return kept[0]
    boundary = "martllm-" + uuid.uuid4().hex
    body = b"".join([
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode(), data, f"\r\n--{boundary}--\r\n".encode()])
    # Safe to send again: a second upload of the same file costs nothing.
    _, f = run_stoppable(lambda: request(
        "POST", FILES_PATH, key, body, headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
        timeout=600, safe_to_repeat=True), should_stop)
    if not str(f.get("id") or "").startswith("file_"):
        raise MartLLMError("MartLLM kept the file but sent no file id. Run it again.")
    with _cache_lock:
        _uploads[digest] = (f["id"], float(f.get("expires_at") or time.time() + 86400))
    print(f"[MartLLM] uploaded {filename} ({len(data) / 1048576:.1f} MB) as {f['id']}")
    return f["id"]


def wav_bytes(pcm16: bytes, channels: int, sample_rate: int) -> bytes:
    """16-bit PCM samples (channels interleaved) as a WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm16)
    return buf.getvalue()


# ---------------------------------------------------------------- request bodies

def _reference_model(model: str) -> bool:
    # ponytail: the model list does not say which picture field a model wants, so the id decides
    # ("…-reference-to-video"). Ceiling: a reference model named otherwise needs image_role set by
    # hand. Upgrade: read anyOf/required from GET /v1/models/{id} once the list carries it.
    return "reference" in model.lower()


def image_payload(model: str, prompt: str, size: str = AUTO, aspect_ratio: str = AUTO, resolution: str = AUTO,
                  n: int = 1, max_cost: float = 0, images: list[str] | None = None) -> dict:
    """Body for /v1/images/generations, or /v1/images/edits when images are given
    (the first is the picture to change, the rest are references)."""
    p: dict = {"model": model, "prompt": prompt, "n": int(n), "response_format": "b64_json"}
    if size != AUTO:
        p["size"] = size
    if aspect_ratio != AUTO:
        p["aspect_ratio"] = aspect_ratio
    if resolution != AUTO:
        p["resolution"] = resolution
    if images:
        p["input_images"] = list(images)
    if max_cost and max_cost > 0:
        p["max_cost"] = round(float(max_cost), 4)
    return p


def video_payload(model: str, prompt: str | None, duration_seconds: int = 0, resolution: str = AUTO,
                  aspect_ratio: str = AUTO, audio: str = AUTO, max_cost: float = 0,
                  images: list[str] | None = None, end_image: str | None = None,
                  image_role: str = AUTO, media: dict | None = None) -> dict:
    """Body for /v1/video/generations. images[0] is the first frame, or every picture is a
    reference when the model (or image_role) says so. 0 seconds and "auto" leave a setting out.
    A prompt of None is left out (a tool such as an upscaler takes none). media: the fields holding
    videos and recordings (see place_media), e.g. {"video_url": "file_..."}."""
    p: dict = {"model": model}
    if prompt is not None:
        p["prompt"] = prompt
    if images:
        as_reference = image_role == "reference" or (image_role == AUTO and _reference_model(model))
        if as_reference:
            p["input_images"] = [{"url": u, "role": "reference"} for u in images[:8]]
        else:
            p["image_url"] = images[0]
    if end_image:
        p["end_image_url"] = end_image
    if duration_seconds and duration_seconds > 0:
        p["duration_seconds"] = int(duration_seconds)
    if resolution != AUTO:
        p["resolution"] = resolution
    if aspect_ratio != AUTO:
        p["aspect_ratio"] = aspect_ratio
    if audio != AUTO:
        p["audio"] = audio == "on"
    if max_cost and max_cost > 0:
        p["max_cost"] = round(float(max_cost), 4)
    p.update(media or {})
    return p


# ---------------------------------------------------------------- price, images, video jobs

def quote(key: str, path: str, payload: dict, should_stop=None) -> dict:
    """What this exact request costs, checked as if it were real. Nothing is made or charged."""
    body = {k: v for k, v in payload.items() if k != "response_format"}
    body["validate"] = True
    _, q = request("POST", path, key, body, timeout=60, safe_to_repeat=True, should_stop=should_stop)
    return q


def money(value) -> str:
    """$0.0042, $0.30, $1.25: up to four decimals, never fewer than two."""
    if value is None:
        return "not known yet"
    text = f"{float(value):.4f}"
    while text.endswith("0") and len(text.split(".")[1]) > 2:
        text = text[:-1]
    return "$" + text


def quote_summary(q: dict) -> str:
    """One plain line for a quote."""
    parts = [f"{q.get('model', 'This model')}: {money(q.get('cost_usd'))} at the listed price"]
    if q.get("units") and q.get("unit"):
        n = q["units"]
        parts.append(f"for {n:g} {q['unit']}{'' if n == 1 else 's'}")
    line = " ".join(parts) + f", at most {money(q.get('max_cost_usd'))}."
    for name, value in (q.get("defaults_applied") or {}).items():
        line += f" Sent with {name} {value}."
    if q.get("within_max_cost") is False:
        line += " That is above your max_cost, so a real run would be refused."
    return line + " Nothing was charged."


def make_images(key: str, path: str, payload: dict, should_stop=None) -> dict:
    # An image request takes no Idempotency-Key, so it is never sent twice once it reached MartLLM.
    _, res = run_stoppable(
        lambda: request("POST", path, key, payload, timeout=300, safe_to_repeat=False), should_stop)
    return res


def submit_video(key: str, payload: dict, should_stop=None) -> dict:
    # One Idempotency-Key per run: a retried connection gets the same job back, never a second paid one.
    _, job = request("POST", VIDEO_PATH, key, payload, headers={"Idempotency-Key": str(uuid.uuid4())},
                     safe_to_repeat=True, should_stop=should_stop)
    if not job.get("id"):
        raise MartLLMError("MartLLM accepted the request but sent no job id. Nothing can be downloaded; "
                           f"see {ACTIVITY_URL}.")
    return job


def cancel_video(key: str, job_id: str) -> None:
    try:
        request("DELETE", f"{VIDEO_PATH}/{job_id}", key, timeout=15, tries=2)
    except MartLLMError:
        pass


def wait_video(key: str, job: dict, on_tick=None, should_stop=None, interval: float = 5,
               timeout: float = 1800) -> dict:
    """Poll a video job until it ends. Cancelled, timed out or crashed here: MartLLM is asked to stop it."""
    job_id = job["id"]
    start = time.monotonic()
    try:
        while True:
            if on_tick:
                on_tick(job, time.monotonic() - start)
            if job.get("status") in TERMINAL:
                break
            if time.monotonic() - start > timeout:
                raise MartLLMError(f"The video took longer than {int(timeout // 60)} minutes, so MartLLM was "
                                   f"asked to stop it. See it at {ACTIVITY_URL} (job {job_id}).")
            _sleep(interval, should_stop)
            try:
                _, job = request("GET", f"{VIDEO_PATH}/{job_id}", key, timeout=30, tries=6,
                                 should_stop=should_stop)
            except MartLLMError as e:
                # No answer about the job (network, busy, 5xx) is not a failed job: the video is still being
                # made and paid for, so keep the last state and ask again until the timeout above.
                if e.status and e.status != 429 and e.status < 500:
                    raise
                print(f"[MartLLM] no answer about video job {job_id} yet, still waiting ({e})")
    except BaseException:
        # A job the provider has already started may still finish and be billed.
        if job.get("status") not in TERMINAL:
            cancel_video(key, job_id)
        raise
    if job["status"] != "succeeded":
        err = job.get("error") or {}
        raise MartLLMError(f"The video was not made ({job['status']}): {err.get('message') or 'no reason given'} "
                           f"A failed, cancelled or expired job costs nothing. (job {job_id})")
    if not (job.get("results") or [{}])[0].get("url"):
        raise MartLLMError(f"MartLLM finished the video but sent no file link. See {ACTIVITY_URL} (job {job_id}).")
    return job


def final_cost(key: str, job: dict, estimated: float | None = None, wait: float = 45,
               should_stop=None) -> tuple[float | None, bool]:
    """The job's charge. The exact charge can land up to ~30 s after the file is ready.
    Answers (cost, exact). Not in within `wait`: the listed price, exact=False."""
    deadline = time.monotonic() + wait
    while True:
        usage = job.get("usage") or {}
        if usage.get("cost_usd") is not None:
            return float(usage["cost_usd"]), True
        if time.monotonic() >= deadline:
            est = job.get("estimated_cost_usd", estimated)
            return (float(est) if est is not None else None), False
        _sleep(5, should_stop)
        try:
            _, job = request("GET", f"{VIDEO_PATH}/{job['id']}", key, timeout=30, should_stop=should_stop)
        except MartLLMError:
            deadline = 0  # the file is already saved: never fail the run over the price line

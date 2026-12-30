"""Checks that need no ComfyUI, no torch and no internet: python3 tests/test_offline.py

ComfyUI-only imports (torch, numpy, PIL, folder_paths, comfy, comfy_api) are replaced by
stubs, and MartLLM by a small server on this machine, so the nodes' own code runs for real:
request bodies, retries, polling, cancel, download and the error texts.
"""
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:  # the real numpy, when this python has it (ComfyUI's does), for the recording check in 10
    import numpy as real_np
except ImportError:
    real_np = None
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "ull_" + "testkey" + "0" * 41  # built, so no file reads like a real key (publish-public.sh scans for one)
TMP = tempfile.mkdtemp()

# ---------------------------------------------------------------- a stand-in MartLLM
calls: list = []        # (method, path, body, headers)
uploads: list = []      # (content type, raw body) of each POST /v1/files
ARR = lambda most: {"type": "array", "items": {"type": "string"}, "maxItems": most}
STR = {"type": "string"}
SETTINGS = {             # GET /v1/models/{id}: parameters.properties, as MartLLM answers them
    "a/upscale": {"model": STR, "video_url": STR, "upscale_factor": {"type": "integer", "enum": [2, 4, 1]}},
    "a/lipsync": {"model": STR, "video_url": STR, "audio_url": STR},
    "a/motion": {"model": STR, "prompt": STR, "image_url": STR, "video_url": STR},
    "a/ref-to-video": {"model": STR, "prompt": STR, "image_url": STR, "input_images": ARR(9),
                       "reference_video_urls": ARR(3), "audio_url": ARR(3)},
    "a/both": {"model": STR, "prompt": STR, "image_url": STR},
    "a/t2v": {"model": STR, "prompt": STR, "audio_url": STR},
}
script: dict = {}       # what the next answers should be

LISTED = [
    {"id": "a/t2v", "type": "video", "endpoints": ["/v1/video/generations"], "input_modalities": ["text"],
     "available": True, "nsfw": False, "pricing": {"resolutions": [{"resolution": "720p"}, {"resolution": "480p"}]}},
    {"id": "a/both", "type": "video", "endpoints": ["/v1/video/generations"], "input_modalities": ["text", "image"],
     "available": True, "nsfw": False, "pricing": {"resolutions": [{"resolution": "4k"}]}},
    {"id": "a/upscale", "type": "video", "endpoints": ["/v1/video/generations"],
     "input_modalities": ["text", "video"], "available": True, "nsfw": False},
    {"id": "a/lipsync", "type": "video", "endpoints": ["/v1/video/generations"],
     "input_modalities": ["text", "video", "audio"], "available": True, "nsfw": False,
     "media_options": {"features": ["lip-sync"]}},
    {"id": "a/motion", "type": "video", "endpoints": ["/v1/video/generations"],
     "input_modalities": ["text", "image", "video"], "available": True, "nsfw": False,
     "media_options": {"features": ["motion-control", "audio"]}},
    {"id": "a/ref-to-video", "type": "video", "endpoints": ["/v1/video/generations"],
     "input_modalities": ["text", "image", "video", "audio"], "available": True, "nsfw": False,
     "media_options": {"features": ["image-to-video", "reference_images"]}},
    {"id": "a/ref-tagged-only", "type": "video", "endpoints": ["/v1/video/generations"],
     "input_modalities": ["text", "image", "video", "audio"], "available": True, "nsfw": False,
     "media_options": {"features": ["reference_videos"]}},
    {"id": "a/t2v-says-video", "type": "video", "endpoints": ["/v1/video/generations"],
     "input_modalities": ["text", "video"], "available": True, "nsfw": False,
     "media_options": {"features": ["text-to-video"]}},
    {"id": "a/extend-my-job", "type": "video", "endpoints": ["/v1/video/generations"],
     "input_modalities": ["text"], "available": True, "nsfw": False, "media_options": {"features": ["follow-up"]}},
    {"id": "b/image", "type": "image", "endpoints": ["/v1/images/generations"], "input_modalities": ["text"],
     "available": True, "nsfw": False, "pricing": {"resolutions": [{"resolution": "2K"}, {"resolution": "1K"}]}},
    {"id": "b/edit", "type": "image", "endpoints": ["/v1/images/edits"], "input_modalities": ["text", "image"],
     "available": True, "nsfw": False},
    {"id": "b/off", "type": "image", "endpoints": ["/v1/images/generations"], "input_modalities": ["text"],
     "available": False, "nsfw": False},
    {"id": "b/adult", "type": "image", "endpoints": ["/v1/images/generations"], "input_modalities": ["text"],
     "available": True, "nsfw": True},
]


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, status, body, headers=None, raw=None):
        data = raw if raw is not None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Request-Id", "req_1")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _handle(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        self._raw = self.rfile.read(n) if n else b""
        body = json.loads(self._raw) if n and self.path != "/v1/files" else None
        calls.append((method, self.path, body, dict(self.headers)))
        if script.get("fail_first", 0) > 0:
            script["fail_first"] -= 1
            return self._send(script.get("fail_status", 503), {"error": {"code": "service_unavailable",
                                                                         "message": "A temporary problem."}})
        if self.headers.get("Authorization") != "Bearer " + KEY and not self.path.startswith("/v1/models"):
            return self._send(401, {"error": {"code": "invalid_api_key",
                                              "message": "Invalid, revoked, or expired API key."}})
        if self.path.startswith("/v1/models?"):
            return self._send(200, {"object": "list", "data": LISTED})
        if self.path == "/v1/models/c/unlisted":
            return self._send(200, {"id": "c/unlisted", "endpoints": ["/v1/video/generations"]})
        if self.path.startswith("/v1/models/") and self.path[len("/v1/models/"):] in SETTINGS:
            props = SETTINGS[self.path[len("/v1/models/"):]]
            return self._send(200, {"id": self.path, "parameters": {"properties": props}})
        if method == "POST" and self.path == "/v1/files":
            uploads.append((self.headers.get("Content-Type"), self._raw))
            return self._send(201, {"id": "file_%032x" % len(uploads), "object": "file",
                                    "expires_at": 4102444800})
        if body and body.get("validate"):
            if body.get("duration_seconds") == 99:
                return self._send(400, {"error": {"code": "invalid_request",
                                                  "message": "This model makes clips of 5 or 10 seconds."}})
            return self._send(200, {"object": "quote", "model": body["model"], "valid": True, "cost_usd": 0.2117,
                                    "max_cost_usd": 0.4235, "unit": "second", "units": 5})
        if method == "POST" and self.path in ("/v1/images/generations", "/v1/images/edits"):
            return self._send(200, {"data": [{"b64_json": "QUJD"}, {"url": "/v1/media/artifacts/img/1"}],
                                    "usage": {"cost_usd": 0.0042}})
        if method == "POST" and self.path == "/v1/video/generations":
            script["polls"] = 0
            return self._send(202, {"id": "job12345678", "status": "queued", "model": body["model"],
                                    "estimated_cost_usd": 0.33, "max_cost_usd": 0.36})
        if method == "GET" and self.path == "/v1/video/generations/job12345678":
            if script.get("poll_down", 0) > 0:  # MartLLM gives no answer about the job for a while
                script["poll_down"] -= 1
                return self._send(503, {"error": {"code": "service_unavailable", "message": "A temporary problem."}})
            script["polls"] = script.get("polls", 0) + 1
            if script.get("never_ends") or script["polls"] < 2:
                return self._send(202, {"id": "job12345678", "status": "running", "progress": 0.5})
            if script.get("job_fails"):
                return self._send(200, {"id": "job12345678", "status": "failed",
                                        "error": {"message": "The prompt was refused by the model."}})
            usage = {"cost_usd": 0.3} if script["polls"] >= 3 else {"cost_usd": None, "cost_pending": True}
            return self._send(200, {"id": "job12345678", "status": "succeeded", "usage": usage,
                                    "results": [{"url": "/v1/media/artifacts/job12345678/0"}]})
        if method == "DELETE":
            return self._send(200, {"id": "job12345678", "status": "canceled"})
        if method == "GET" and self.path.startswith("/v1/media/artifacts/"):
            return self._send(200, None, raw=b"FILEBYTES")
        self._send(404, {"error": {"code": "not_found", "message": "No such thing."}})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_DELETE(self):
        self._handle("DELETE")


server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=server.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{server.server_address[1]}"
other = ThreadingHTTPServer(("127.0.0.1", 0), Fake)  # "someone else's" file host
threading.Thread(target=other.serve_forever, daemon=True).start()

os.environ["MARTLLM_BASE_URL"] = BASE
for name in ("MARTLLM_API_KEY", "UBERLLM_API_KEY", "MARTLLM_MODELS_URL", "UBERLLM_MODELS_URL"):
    os.environ.pop(name, None)
os.environ["MARTLLM_KEY_FILE"] = os.path.join(TMP, "key.txt")

# ---------------------------------------------------------------- stubs for what only ComfyUI has


class Interrupted(Exception):
    pass


state = {"interrupt_after_polls": None, "bar": []}


def stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def throw_if_interrupted():
    limit = state["interrupt_after_polls"]
    if limit is not None and script.get("polls", 0) >= limit:
        raise Interrupted()


class Bar:
    def __init__(self, total):
        pass

    def update_absolute(self, value):
        state["bar"].append(value)


stub("torch")
stub("numpy")
stub("PIL", Image=types.SimpleNamespace(LANCZOS=1))
stub("PIL.Image")
INPUT = os.path.join(TMP, "input")
os.makedirs(INPUT)
stub("folder_paths", get_output_directory=lambda: TMP, get_input_directory=lambda: INPUT)
stub("comfy", model_management=stub("comfy.model_management",
                                    throw_exception_if_processing_interrupted=throw_if_interrupted),
     utils=stub("comfy.utils", ProgressBar=Bar))
stub("comfy_api")
stub("comfy_api.input_impl", VideoFromFile=lambda path: ("VIDEO", path))

spec = importlib.util.spec_from_file_location("comfyui_martllm", os.path.join(ROOT, "__init__.py"),
                                              submodule_search_locations=[ROOT])
pack = importlib.util.module_from_spec(spec)
sys.modules["comfyui_martllm"] = pack
spec.loader.exec_module(pack)
nodes = sys.modules["comfyui_martllm.nodes"]
ull = sys.modules["comfyui_martllm.martllm_client"]
models = sys.modules["comfyui_martllm.martllm_models"]
ull._sleep = lambda seconds, should_stop=None: should_stop() if should_stop else None  # no real waiting
ull._retry_after = lambda headers, attempt: 0.0
nodes._image_uris = lambda image, limit=8: list(image)[:limit]     # a test "IMAGE" is a list of data: URIs
nodes._to_tensor = lambda raw: raw
nodes._batch = lambda tensors: tensors


def refused(fn, *words):
    try:
        fn()
    except ull.MartLLMError as e:
        for w in words:
            assert w in str(e), (w, str(e))
        assert KEY not in str(e)
        return e
    raise AssertionError("no error raised")


# ---------------------------------------------------------------- 1. the node classes
assert set(pack.NODE_CLASS_MAPPINGS) == {"UberLLMImage", "UberLLMImageEdit", "UberLLMTextToVideo",
                                         "UberLLMImageToVideo", "MartLLMPrice", "MartLLMVideoToVideo"}
assert set(pack.NODE_DISPLAY_NAME_MAPPINGS) == set(pack.NODE_CLASS_MAPPINGS)
for node_id, cls in pack.NODE_CLASS_MAPPINGS.items():
    spec_in = cls.INPUT_TYPES()
    assert "required" in spec_in and callable(getattr(cls, cls.FUNCTION)), node_id
    assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES) and cls.CATEGORY == "MartLLM", node_id
    every = {**spec_in["required"], **spec_in.get("optional", {})}
    assert "api_key" not in every, "the key must never be a workflow input"
    for name, definition in every.items():
        kind = definition[0]
        assert isinstance(kind, list) and kind or kind in ("STRING", "INT", "FLOAT", "IMAGE", "VIDEO", "AUDIO"), \
            (node_id, name)
    assert cls.VALIDATE_INPUTS(model="gone/model") is True
    json.dumps(spec_in)  # what ComfyUI sends to the browser must be plain JSON
T2V, I2V = pack.NODE_CLASS_MAPPINGS["UberLLMTextToVideo"], pack.NODE_CLASS_MAPPINGS["UberLLMImageToVideo"]
IMG, EDIT = pack.NODE_CLASS_MAPPINGS["UberLLMImage"], pack.NODE_CLASS_MAPPINGS["UberLLMImageEdit"]
PRICE = pack.NODE_CLASS_MAPPINGS["MartLLMPrice"]
V2V = pack.NODE_CLASS_MAPPINGS["MartLLMVideoToVideo"]
assert T2V.RETURN_TYPES == I2V.RETURN_TYPES == V2V.RETURN_TYPES == ("VIDEO", "STRING", "FLOAT", "STRING")
assert IMG.RETURN_TYPES == EDIT.RETURN_TYPES == ("IMAGE", "FLOAT")
assert PRICE.RETURN_TYPES == ("FLOAT", "FLOAT", "STRING") and PRICE.IS_CHANGED() != PRICE.IS_CHANGED()
# Inputs that existed in 1.0 keep their order, so saved workflows still load.
assert list(T2V.INPUT_TYPES()["required"])[:7] == ["model", "prompt", "duration_seconds", "resolution",
                                                   "aspect_ratio", "audio", "max_cost"]
assert list(IMG.INPUT_TYPES()["required"])[:5] == ["model", "prompt", "size", "n", "max_cost"]
assert list(EDIT.INPUT_TYPES()["required"])[:5] == ["image", "model", "prompt", "n", "max_cost"]
# 1.2 made Image to Video's picture optional and added only optional inputs: its widgets keep their order
# (a saved workflow stores widget values by position), and every new input is a link, not a widget.
widgets_of = lambda cls: [n for sec in ("required", "optional") for n, d in cls.INPUT_TYPES().get(sec, {}).items()
                          if d[0] not in ("IMAGE", "VIDEO", "AUDIO")]
assert widgets_of(I2V) == ["model", "prompt", "duration_seconds", "resolution", "aspect_ratio", "audio",
                           "max_cost", "seed", "image_role"]
assert widgets_of(T2V) == ["model", "prompt", "duration_seconds", "resolution", "aspect_ratio", "audio",
                           "max_cost", "seed"]
assert widgets_of(PRICE)[:-1] == ["model", "prompt", "duration_seconds", "resolution", "aspect_ratio", "audio",
                                  "size", "n"] and widgets_of(PRICE)[-1] == "upscale_factor"
assert I2V.INPUT_TYPES()["optional"]["image"][0] == "IMAGE" and "image" not in I2V.INPUT_TYPES()["required"]

# ---------------------------------------------------------------- 2. the live model list
# text-only first; a text-to-video model whose list says it takes video too stays here
assert T2V.INPUT_TYPES()["required"]["model"][0] == ["a/t2v", "a/t2v-says-video", "a/both", "a/ref-tagged-only",
                                                      "a/ref-to-video"]
# reference-to-video models whose list says they take text, image, video and audio stay here
assert I2V.INPUT_TYPES()["required"]["model"][0] == ["a/both", "a/ref-tagged-only", "a/ref-to-video"]
# a model that changes a given video: by its features, or (no features) because it takes a video;
# a follow-up of an earlier job (source_job) is in no list
assert V2V.INPUT_TYPES()["required"]["model"][0] == ["a/lipsync", "a/motion", "a/upscale"]
assert IMG.INPUT_TYPES()["required"]["model"][0] == ["b/image"]            # off and adult models left out
assert EDIT.INPUT_TYPES()["required"]["model"][0] == ["b/edit"]
assert PRICE.INPUT_TYPES()["required"]["model"][0] == ["a/both", "a/lipsync", "a/motion", "a/ref-tagged-only",
                                                        "a/ref-to-video", "a/t2v",
                                                        "a/t2v-says-video", "a/upscale", "b/edit", "b/image"]
assert T2V.INPUT_TYPES()["required"]["resolution"][0] == ["auto", "480p", "720p", "4k"]
assert IMG.INPUT_TYPES()["required"]["resolution"][0] == ["auto", "1K", "2K"]
list_reads = lambda: sum(1 for c in calls if c[1].startswith("/v1/models?"))
before = list_reads()
T2V.INPUT_TYPES()
assert list_reads() == before, "the list is kept for 5 minutes, not read on every click"
LISTED.append({"id": "a/new", "type": "video", "endpoints": ["/v1/video/generations"],
               "input_modalities": ["text"], "available": True, "nsfw": False})
models._state["read_at"] -= models.TTL + 1                                 # 5 minutes later
assert "a/new" in T2V.INPUT_TYPES()["required"]["model"][0], "a new model shows up on refresh"
models._state["read_at"] -= models.TTL + 1
real_url, models.MODELS_URL = models.MODELS_URL, "http://127.0.0.1:1/none"  # the network goes away
assert "a/new" in models.lists()["t2v"], "offline: the last list read is kept"
models._state.update(lists=None, failed_at=0.0)
shipped = models.lists()                                                   # never read: the shipped list
assert all(shipped[k] for k in models.KINDS) and shipped["video_resolutions"] and shipped["image_resolutions"]
models.MODELS_URL = real_url
models._state.update(lists=None, failed_at=0.0)
assert models.path_for("b/edit") == "/v1/images/edits" and models.path_for("c/unlisted") is None

# ---------------------------------------------------------------- 3. the key
refused(ull.resolve_key, "MARTLLM_API_KEY", "martllm_api_key.txt")
with open(os.environ["MARTLLM_KEY_FILE"], "w") as f:
    f.write("# my key\nMARTLLM_API_KEY=" + KEY + "\n")
assert ull.resolve_key() == KEY
os.environ["UBERLLM_API_KEY"] = "ull_old"       # the name from before the rename still works
assert ull.resolve_key() == "ull_old"
os.environ["MARTLLM_API_KEY"] = "ull_bad"       # and the new name wins
assert ull.resolve_key() == "ull_bad"
e = refused(lambda: IMG().run("b/image", "an apple"), "did not accept the API key", "Invalid, revoked")
assert e.status == 401 and e.code == "invalid_api_key" and "ull_bad" not in str(e)
os.environ.pop("MARTLLM_API_KEY"), os.environ.pop("UBERLLM_API_KEY")

# ---------------------------------------------------------------- 4. request bodies
assert ull.image_payload("b/image", "an apple") == {"model": "b/image", "prompt": "an apple", "n": 1,
                                                    "response_format": "b64_json"}
assert ull.image_payload("b/edit", "x", "1024x768", "16:9", "2K", 2, 0.5, ["data:a", "data:b"]) == {
    "model": "b/edit", "prompt": "x", "n": 2, "response_format": "b64_json", "size": "1024x768",
    "aspect_ratio": "16:9", "resolution": "2K", "input_images": ["data:a", "data:b"], "max_cost": 0.5}
assert ull.video_payload("a/t2v", "a ball") == {"model": "a/t2v", "prompt": "a ball"}
assert ull.video_payload("a/t2v", "a ball", 5, "720p", "9:16", "off", 1.23456) == {
    "model": "a/t2v", "prompt": "a ball", "duration_seconds": 5, "resolution": "720p", "aspect_ratio": "9:16",
    "audio": False, "max_cost": 1.2346}
assert ull.video_payload("a/i2v", "p", images=["data:a", "data:b"], end_image="data:z") == {
    "model": "a/i2v", "prompt": "p", "image_url": "data:a", "end_image_url": "data:z"}
ref = [{"url": "data:a", "role": "reference"}, {"url": "data:b", "role": "reference"}]
assert ull.video_payload("x/y-reference-to-video", "p", images=["data:a", "data:b"])["input_images"] == ref
assert ull.video_payload("a/i2v", "p", images=["data:a", "data:b"], image_role="reference")["input_images"] == ref
assert "image_url" in ull.video_payload("x/y-reference-to-video", "p", images=["data:a"], image_role="first frame")
assert ull.video_payload("a/t2v", "p", audio="on")["audio"] is True

# ---------------------------------------------------------------- 5. pictures
calls.clear()
out, cost = IMG().run("b/image", "an apple", size="1024x768", n=2, max_cost=0.05, seed=7, api_key="ull_inworkflow")
assert out == [b"ABC", b"FILEBYTES"] and cost == 0.0042
posted = [c for c in calls if c[0] == "POST"]
assert len(posted) == 1 and posted[0][1] == "/v1/images/generations"
assert posted[0][2] == {"model": "b/image", "prompt": "an apple", "n": 2, "response_format": "b64_json",
                        "size": "1024x768", "max_cost": 0.05}, "seed and old inputs are never sent"
assert posted[0][3]["Authorization"] == "Bearer " + KEY and "Idempotency-Key" not in posted[0][3]
calls.clear()
EDIT().run(["data:main"], "b/edit", "make it night", reference_image=["data:ref"])
assert calls[0][1] == "/v1/images/edits" and calls[0][2]["input_images"] == ["data:main", "data:ref"]
# A picture request that reached MartLLM is never sent twice (it could be charged twice) ...
calls.clear()
script.update(fail_first=1, fail_status=503)
refused(lambda: IMG().run("b/image", "an apple"), "A temporary problem", "request req_1")
assert len(calls) == 1
# ... but "too many requests" was refused before anything ran, so it is tried again.
calls.clear()
script.update(fail_first=2, fail_status=429)
assert IMG().run("b/image", "an apple")[1] == 0.0042 and len([c for c in calls if c[0] == "POST"]) == 3

# ---------------------------------------------------------------- 6. video: start, poll, download, cost
calls.clear()
state["bar"].clear()
script.update(fail_first=1, fail_status=503)    # a hiccup when the job starts is retried with the same key
res = T2V().run("a/t2v", "a red ball", duration_seconds=5, resolution="720p", aspect_ratio="16:9", audio="off")
video, path, cost, job_id = res["result"]
assert video == ("VIDEO", path) and job_id == "job12345678" and cost == 0.3
assert open(path, "rb").read() == b"FILEBYTES" and not os.path.exists(path + ".part")
assert res["ui"]["images"][0] == {"filename": os.path.basename(path), "subfolder": "martllm", "type": "output"}
starts = [c for c in calls if c[0] == "POST"]
assert len(starts) == 2 and starts[0][3]["Idempotency-Key"] == starts[1][3]["Idempotency-Key"]
assert starts[1][2] == {"model": "a/t2v", "prompt": "a red ball", "duration_seconds": 5, "resolution": "720p",
                        "aspect_ratio": "16:9", "audio": False}
assert state["bar"][-1] == 100 and 50 in state["bar"] and not any(c[0] == "DELETE" for c in calls)
calls.clear()
I2V().run(image=["data:frame"], model="a/both", prompt="push in", end_image=["data:end"])
assert calls[0][2] == {"model": "a/both", "prompt": "push in", "image_url": "data:frame", "end_image_url": "data:end"}
# A job that fails says why, in MartLLM's words, and nothing is cancelled (it has already ended).
calls.clear()
script["job_fails"] = True
refused(lambda: T2V().run("a/t2v", "x"), "The prompt was refused by the model", "costs nothing")
assert not any(c[0] == "DELETE" for c in calls)
script["job_fails"] = False
# No answer about a running job for longer than one poll's retries: keep waiting, never cancel a paid job.
calls.clear()
script["poll_down"] = 14
assert T2V().run("a/t2v", "x")["result"][3] == "job12345678"
assert script["poll_down"] == 0 and not any(c[0] == "DELETE" for c in calls)
# Cancel in ComfyUI: the run stops and MartLLM is asked to stop the job.
calls.clear()
script["never_ends"], state["interrupt_after_polls"] = True, 2
try:
    T2V().run("a/t2v", "x")
    raise AssertionError("a cancelled run must stop")
except Interrupted:
    pass
assert [c[0] for c in calls][-1] == "DELETE" and calls[-1][1] == "/v1/video/generations/job12345678"
state["interrupt_after_polls"] = None
# Too slow: the same, with a message.
calls.clear()
nodes.VIDEO_TIMEOUT = -1
refused(lambda: T2V().run("a/t2v", "x"), "took longer than", "asked to stop")
assert calls[-1][0] == "DELETE"
nodes.VIDEO_TIMEOUT, script["never_ends"] = 1800, False

# ---------------------------------------------------------------- 7. price
calls.clear()
price, most, summary = PRICE().run("a/t2v", "a red ball", duration_seconds=5, resolution="720p")
assert (price, most) == (0.2117, 0.4235)
assert summary == "a/t2v: $0.2117 at the listed price for 5 seconds, at most $0.4235. Nothing was charged."
assert calls[-1][1] == "/v1/video/generations" and calls[-1][2] == {
    "model": "a/t2v", "prompt": "a red ball", "duration_seconds": 5, "resolution": "720p", "validate": True}
PRICE().run("b/edit", "x", image=["data:src"], n=2)
assert calls[-1][1] == "/v1/images/edits" and calls[-1][2] == {"model": "b/edit", "prompt": "x", "n": 2,
                                                               "input_images": ["data:src"], "validate": True}
PRICE().run("c/unlisted", "x")                   # not in the list: MartLLM names the route
assert calls[-1][1] == "/v1/video/generations"
# An option the model does not offer: MartLLM's own words reach the person.
e = refused(lambda: PRICE().run("a/t2v", "x", duration_seconds=99), "This model makes clips of 5 or 10 seconds.")
assert e.code == "invalid_request" and str(e).startswith("MartLLM: ")

# ---------------------------------------------------------------- 8. the key stays with MartLLM
calls.clear()
refused(lambda: ull.fetch_bytes(f"http://127.0.0.1:{other.server_address[1]}/v1/media/artifacts/x/0", KEY))
assert "Authorization" not in calls[-1][3], "the key is never sent to another host"
ull.fetch_bytes("/v1/media/artifacts/x/0", KEY)
assert calls[-1][3]["Authorization"] == "Bearer " + KEY
e = refused(lambda: ull.request("GET", "http://127.0.0.1:1/x", KEY, tries=2), "Could not reach MartLLM")
assert ull._scrub("failed for " + KEY, KEY) == "failed for ull_***"
for text in (ull.money(0.0042), ull.money(0.3), ull.money(1.25), ull.money(None)):
    assert text in ("$0.0042", "$0.30", "$1.25", "not known yet")

# ---------------------------------------------------------------- 9. the example workflows use real nodes
for name in sorted(os.listdir(os.path.join(ROOT, "examples"))):
    if not name.endswith(".json"):
        continue
    flow = json.load(open(os.path.join(ROOT, "examples", name), encoding="utf-8"))
    ours = [n for n in flow["nodes"] if n["type"] in pack.NODE_CLASS_MAPPINGS]
    assert ours, name
    assert KEY[:4] not in json.dumps(flow), "no key in an example"
    for n in ours:
        cls = pack.NODE_CLASS_MAPPINGS[n["type"]]
        assert [o["type"] for o in n["outputs"]] == list(cls.RETURN_TYPES), (name, n["type"])
        spec_in = cls.INPUT_TYPES()
        widgets = []
        for input_name, definition in {**spec_in["required"], **spec_in.get("optional", {})}.items():
            if definition[0] in ("IMAGE", "VIDEO", "AUDIO"):
                continue
            widgets.append(input_name)
            if input_name == "seed":
                widgets.append("control_after_generate")
        assert len(n["widgets_values"]) == len(widgets), (name, n["type"], widgets)
        for input_name, value in zip(widgets, n["widgets_values"]):
            if input_name == "model":
                assert any(value in models._shipped()[k] for k in models.KINDS), (name, value)
    ids = {n["id"] for n in flow["nodes"]}
    for link in flow["links"]:
        assert link[1] in ids and link[3] in ids, (name, link)

# ---------------------------------------------------------------- 10. videos and recordings in
class FakeVideo:  # a ComfyUI VIDEO: save_to writes the file in the container asked for
    def __init__(self, data):
        self.data, self.formats = data, []

    def save_to(self, path, format="auto", **_):
        self.formats.append(format)
        with open(path, "wb") as f:
            f.write(b"\x00\x00\x00\x18ftypisom" + self.data)


def posted_jobs():
    return [c[2] for c in calls if c[0] == "POST" and c[1] == "/v1/video/generations"]


real_recording = nodes._recording_file
nodes._recording_file = lambda audio: b"RIFF-" + audio  # a test "AUDIO" is bytes; the real one is checked below
uploads.clear(), calls.clear()
clip = FakeVideo(b"clip-1")
# An upscaler: the video goes up as a file, its id in video_url; no prompt (it takes none).
V2V().run(video=clip, model="a/upscale", prompt="make it sharp", upscale_factor="4")
assert clip.formats == ["mp4"] and len(uploads) == 1
ctype, raw = uploads[0]
assert ctype.startswith("multipart/form-data; boundary=") and b'name="file"; filename="video.mp4"' in raw
assert b"Content-Type: video/mp4" in raw and b"ftypisomclip-1" in raw
assert posted_jobs()[-1] == {"model": "a/upscale", "video_url": "file_%032x" % 1, "upscale_factor": 4}
assert [c for c in calls if c[1] == "/v1/files"][0][3]["Authorization"] == "Bearer " + KEY
# The same video again: not uploaded twice (an upload is kept 24 hours).
V2V().run(video=FakeVideo(b"clip-1"), model="a/upscale", prompt="")
assert len(uploads) == 1 and posted_jobs()[-1] == {"model": "a/upscale", "video_url": "file_%032x" % 1}
# Lip sync: the video and the recording, each in the field the model's settings name (one each, as text).
V2V().run(video=FakeVideo(b"talk"), model="a/lipsync", prompt="", recording=b"voice")
assert len(uploads) == 3 and b'filename="recording.wav"' in uploads[2][1] and b"Content-Type: audio/wav" in uploads[2][1]
assert posted_jobs()[-1] == {"model": "a/lipsync", "video_url": "file_%032x" % 2, "audio_url": "file_%032x" % 3}
# Motion control: the character picture in image_url, with the prompt and the usual settings.
V2V().run(video=FakeVideo(b"dance"), model="a/motion", prompt="she dances", resolution="720p", max_cost=0.9,
          image=["data:char"])
assert posted_jobs()[-1] == {"model": "a/motion", "prompt": "she dances", "image_url": "data:char",
                             "video_url": "file_%032x" % 4, "resolution": "720p", "max_cost": 0.9}
# A picture, a recording or an upscale the model does not take: refused before any upload or charge.
before = (len(uploads), len(posted_jobs()))
refused(lambda: V2V().run(video=FakeVideo(b"new"), model="a/upscale", prompt="", image=["data:x"]),
        "a/upscale takes no picture", "Nothing was charged")
refused(lambda: V2V().run(video=FakeVideo(b"new"), model="a/upscale", prompt="", recording=b"v"),
        "a/upscale takes no recording")
refused(lambda: V2V().run(video=FakeVideo(b"new"), model="a/motion", prompt="x", upscale_factor="2"),
        "no upscale setting")
refused(lambda: I2V().run(model="a/both", prompt="x", image=["data:a"], reference_video=FakeVideo(b"new")),
        "a/both takes no video")
refused(lambda: I2V().run(model="a/both", prompt="x"), "Connect a picture")
assert (len(uploads), len(posted_jobs())) == before
# Reference to video: videos alone (no picture), in the model's list field, and the recording as a list.
I2V().run(model="a/ref-to-video", prompt="like Video1", duration_seconds=4, reference_video=FakeVideo(b"r1"),
          reference_video_3=FakeVideo(b"r3"), recording=b"beat")
assert posted_jobs()[-1] == {"model": "a/ref-to-video", "prompt": "like Video1", "duration_seconds": 4,
                             "reference_video_urls": ["file_%032x" % 5, "file_%032x" % 6],
                             "audio_url": ["file_%032x" % 7]}
# ... and with reference pictures too.
I2V().run(model="a/ref-to-video", prompt="p", image=["data:a"], image_role="reference",
          reference_video=FakeVideo(b"r1"))
assert posted_jobs()[-1]["input_images"] == [{"url": "data:a", "role": "reference"}]
assert posted_jobs()[-1]["reference_video_urls"] == ["file_%032x" % 5]
# Text to video with a recording the model follows.
T2V().run(model="a/t2v", prompt="p", recording=b"song")
assert posted_jobs()[-1] == {"model": "a/t2v", "prompt": "p", "audio_url": "file_%032x" % 8}
# Price: the video is uploaded (free) so a per-second price can be read; nothing is made.
jobs_before = len(posted_jobs())
PRICE().run("a/upscale", "", video=FakeVideo(b"clip-1"), upscale_factor="2")
assert calls[-1][2] == {"model": "a/upscale", "video_url": "file_%032x" % 1, "upscale_factor": 2, "validate": True}
PRICE().run("a/ref-to-video", "p", duration_seconds=4, video=FakeVideo(b"r1"))
assert calls[-1][2] == {"model": "a/ref-to-video", "prompt": "p", "duration_seconds": 4,
                        "reference_video_urls": ["file_%032x" % 5], "validate": True}
assert all(j.get("validate") for j in posted_jobs()[jobs_before:])
# The model's settings are read once, not on every run.
reads = [c[1] for c in calls if c[1] == "/v1/models/a/upscale"]
assert len(reads) == 1, reads
# Limits and placement, straight from the settings.
assert ull.media_field(SETTINGS["a/ref-to-video"], "video") == ("reference_video_urls", True, 3)
assert ull.media_field(SETTINGS["a/lipsync"], "audio") == ("audio_url", False, 1)
assert ull.media_field(SETTINGS["a/both"], "video") is None
refused(lambda: ull.place_media("m/x", SETTINGS["a/ref-to-video"], "video", 4), "at most 3 videos")
refused(lambda: ull.upload_file(KEY, b"\0" * (50 * 1048576 + 1), "video.mp4", "video/mp4"), "MartLLM takes up to 50 MB")
# A recording as WAV: 16-bit, the channels interleaved, the sample rate kept.
wav = ull.wav_bytes(b"\x01\x00\x02\x00\x03\x00\x04\x00", 2, 24000)
with wave.open(io.BytesIO(wav)) as w:
    assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (2, 2, 24000, 2)
if real_np is not None:  # ComfyUI's python has numpy: the node's own conversion of an AUDIO
    class T:  # a stand-in tensor holding [channels, samples] floats
        def __init__(self, a):
            self.a = a

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.a
    nodes.np = real_np
    wav = real_recording({"waveform": [T(real_np.array([[0.5, -1.5], [0.0, 1.0]], dtype="float32"))],
                          "sample_rate": 44100})
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getnchannels(), w.getframerate()) == (2, 44100)
        assert real_np.frombuffer(w.readframes(2), "<i2").tolist() == [16383, 0, -32767, 32767]
    wav = real_recording({"waveform": [T(real_np.ones((6, 3), dtype="float32") * 0.25)], "sample_rate": 8000})
    with wave.open(io.BytesIO(wav)) as w:  # 5.1 sound: mixed down to one channel
        assert w.getnchannels() == 1 and w.getnframes() == 3
    refused(lambda: real_recording({"waveform": [T(real_np.zeros((1, 0), dtype="float32"))], "sample_rate": 8000}),
            "The recording is empty")
    print("ok: recording to WAV with numpy")
refused(lambda: real_recording(None), "not a recording")
# A video given as text: only a file in ComfyUI's input folder. A web address, an absolute path, a path
# out of the folder or a link out of it is refused before any upload (a prompt can't read the host's files).
with open(os.path.join(INPUT, "clip.mp4"), "wb") as f:
    f.write(b"clip")
os.makedirs(os.path.join(INPUT, "sub"))
with open(os.path.join(INPUT, "sub", "b.mov"), "wb") as f:
    f.write(b"clip")
assert nodes._input_video_path("clip.mp4") == os.path.realpath(os.path.join(INPUT, "clip.mp4"))
assert nodes._input_video_path(" sub/b.mov ") == os.path.realpath(os.path.join(INPUT, "sub", "b.mov"))
with open(os.path.join(TMP, "secret.mp4"), "wb") as f:
    f.write(b"secret")
os.symlink(os.path.join(TMP, "secret.mp4"), os.path.join(INPUT, "link.mp4"))
before = len(uploads)
for bad in ["https://169.254.169.254/latest/meta-data", "file:///etc/passwd", "//host/share/a.mp4",
            os.path.join(TMP, "secret.mp4"), "../secret.mp4", "sub/../../secret.mp4", "link.mp4",
            "missing.mp4", "sub", "", "   "]:
    refused(lambda: nodes._video_file(bad), "ComfyUI's input folder", "Nothing was charged")
    refused(lambda: V2V().run(video=bad, model="a/upscale", prompt=""), "ComfyUI's input folder")
assert len(uploads) == before
print("ok: nodes, live model list, key, request bodies, pictures, video jobs, cancel, price, examples, "
      "videos and recordings in, text videos kept to the input folder")

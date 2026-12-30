"""ComfyUI nodes for MartLLM: image, image edit, text to video, image to video, video to video and price."""
from __future__ import annotations

import base64
import io
import os
import tempfile
import time

import numpy as np
import torch
from PIL import Image

import folder_paths
import comfy.model_management
import comfy.utils

from . import martllm_client as ull
from . import martllm_models as models

try:  # the VIDEO type (ComfyUI 0.3.31+)
    from comfy_api.input_impl import VideoFromFile
except ImportError:  # pragma: no cover
    VideoFromFile = None
try:
    from comfy_api.util import VideoContainer
    MP4 = VideoContainer.MP4
except ImportError:  # pragma: no cover
    MP4 = "mp4"

CATEGORY = "MartLLM"
SUBFOLDER = "martllm"
AUTO = ull.AUTO
VIDEO_TIMEOUT = float(os.environ.get("MARTLLM_VIDEO_TIMEOUT_MINUTES") or 30) * 60
ASPECT_RATIOS = [AUTO, "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "4:5", "5:4", "21:9", "9:21"]
SIZES = [AUTO, "1024x1024", "1024x768", "768x1024", "1536x1024", "1024x1536"]
NOT_SUPPORTED = " A choice the model does not offer is refused before any charge, with the ones it does."

MAX_COST_INPUT = ("FLOAT", {
    "default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.01,
    "tooltip": "Most this may cost in US dollars; 0 = no limit. Above it, nothing is made or charged.",
})
SEED_INPUT = ("INT", {
    "default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
    "tooltip": "Change it to make a new result with the same settings (ComfyUI reuses the last "
               "result while nothing changes). It is not sent to the model.",
})


def _stop():
    """Raises when the run was cancelled in ComfyUI."""
    comfy.model_management.throw_exception_if_processing_interrupted()


def _model_input(kind: str, preferred: str, extra: str = ""):
    ids = models.lists()[kind]
    return (ids, {"default": preferred if preferred in ids else ids[0],
                  "tooltip": "Read live from MartLLM's model list. Press R to refresh it." + extra})


def _resolution_input(family: str):
    return ([AUTO] + models.lists()[family + "_resolutions"],
            {"default": AUTO, "tooltip": "auto = the model's default." + NOT_SUPPORTED})


def _aspect_input():
    return (ASPECT_RATIOS, {"default": AUTO, "tooltip": "Shape. auto = the model's default "
                            "(an image-to-video model then follows the picture)." + NOT_SUPPORTED})


# ---------------------------------------------------------------- pictures in and out

def _encode(pil, budget: int) -> str:
    """One picture as a data: URI of at most about `budget` bytes."""
    while True:
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        mime = "image/png"
        if buf.tell() > budget:
            buf = io.BytesIO()
            pil.convert("RGB").save(buf, format="JPEG", quality=92)
            mime = "image/jpeg"
        if buf.tell() <= budget or min(pil.size) <= 256:
            return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()
        pil = pil.resize((max(1, pil.width * 3 // 4), max(1, pil.height * 3 // 4)), Image.LANCZOS)


def _image_uris(image, limit: int = 8) -> list[str]:
    """A ComfyUI IMAGE batch ([B,H,W,C] floats 0..1) as data: URIs, at most `limit` pictures."""
    count = min(int(image.shape[0]), limit)
    budget = 6 * 1024 * 1024 // count  # all pictures together stay well under the 10 MB request limit
    uris = []
    for i in range(count):
        arr = (image[i].cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
        uris.append(_encode(Image.fromarray(arr), budget))
    return uris


def _to_tensor(raw: bytes):
    pil = Image.open(io.BytesIO(raw)).convert("RGB")
    return torch.from_numpy(np.array(pil).astype(np.float32) / 255.0).unsqueeze(0)


def _batch(tensors: list):
    # A batch needs one size; pictures of another size are fitted to the first.
    h, w = tensors[0].shape[1:3]
    return torch.cat([t if tuple(t.shape[1:3]) == (h, w) else
                      torch.nn.functional.interpolate(t.movedim(-1, 1), size=(h, w), mode="bilinear").movedim(1, -1)
                      for t in tensors], 0)


# ---------------------------------------------------------------- videos and recordings in

def _input_video_path(name: str) -> str:
    """A video given as text, as a file in ComfyUI's input folder. A web address, an absolute path or a
    path that leaves the input folder (../, a link out of it) is refused, so a prompt can't make the
    server read another file on this machine or fetch an address and get the result back."""
    refuse = ull.MartLLMError("A video given as text must be the name of a file in ComfyUI's input folder. "
                              "Load it with a Load Video node instead. Nothing was charged.")
    name = name.strip()
    if not name or "://" in name or name.startswith(("\\\\", "//")) or os.path.isabs(name):
        raise refuse
    root = os.path.realpath(folder_paths.get_input_directory())
    path = os.path.realpath(os.path.join(root, name))
    try:
        inside = os.path.commonpath([root, path]) == root
    except ValueError:  # another drive on Windows
        inside = False
    if not inside or not os.path.isfile(path):
        raise refuse
    return path


def _video_file(video) -> bytes:
    """A ComfyUI VIDEO (a loaded file, or frames made in the workflow) as MP4 bytes. A file that is
    already MP4 or MOV is copied into an MP4 box as it is; anything else (WebM, frames) is encoded."""
    if isinstance(video, str):  # some nodes, and API prompts, pass a file name as text
        from comfy_api.input_impl import VideoFromFile as _FromFile  # noqa: N813 (ComfyUI's own class)
        video = _FromFile(_input_video_path(video))
    if not hasattr(video, "save_to"):
        raise ull.MartLLMError("The video input is not a video. Connect a Load Video node, or any node "
                               "whose output is VIDEO.")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "video.mp4")
        video.save_to(path, format=MP4)
        with open(path, "rb") as f:
            return f.read()


def _recording_file(audio) -> bytes:
    """A ComfyUI AUDIO ({"waveform": [batch, channels, samples] floats -1..1, "sample_rate"}) as a
    16-bit WAV file: the first in a batch; more than two channels are mixed down to one."""
    try:
        wave_t, rate = audio["waveform"], int(audio["sample_rate"])
    except (TypeError, KeyError):
        raise ull.MartLLMError("The recording input is not a recording. Connect a Load Audio node, or any "
                               "node whose output is AUDIO.") from None
    arr = wave_t[0].float().cpu().numpy() if hasattr(wave_t[0], "float") else np.asarray(wave_t[0])
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] == 0:
        raise ull.MartLLMError("The recording is empty.")
    if arr.shape[0] > 2:
        arr = arr.mean(axis=0, keepdims=True)
    pcm = (np.clip(arr.T, -1.0, 1.0) * 32767).astype("<i2")
    data = ull.wav_bytes(pcm.tobytes(), pcm.shape[1], rate)
    if len(data) > ull.MAX_UPLOAD_BYTES and pcm.shape[1] == 2:  # a long stereo recording: mono halves it
        data = ull.wav_bytes(pcm.mean(axis=1).astype("<i2").tobytes(), 1, rate)
    return data


def _media(key: str, model: str, videos=(), recording=None, picture=None, upscale_factor=AUTO) -> dict:
    """The fields for inputs only the model's own settings can place: videos, a recording, a picture for a
    model that changes a video, and the upscale factor. All are checked against the model before anything
    is uploaded, so a model that takes none of one is refused before any upload or charge."""
    videos = [v for v in videos if v is not None]
    if not videos and recording is None and picture is None and upscale_factor == AUTO:
        return {}
    settings = ull.model_settings(model, should_stop=_stop)
    to_video = ull.place_media(model, settings, "video", len(videos))
    to_audio = ull.place_media(model, settings, "audio", 0 if recording is None else 1)
    fields: dict = {}
    if picture is not None:
        uris = _image_uris(picture)
        if "image_url" in settings:
            fields["image_url"] = uris[0]
        elif "input_images" in settings:
            fields["input_images"] = uris
        else:
            raise ull.MartLLMError(f"{model} takes no picture. Disconnect it, or pick a model that takes one. "
                                   "Nothing was charged.")
    if upscale_factor != AUTO:
        if "upscale_factor" not in settings:
            raise ull.MartLLMError(f"{model} has no upscale setting; set upscale_factor to auto. "
                                   "Nothing was charged.")
        fields["upscale_factor"] = int(upscale_factor)
    if to_video:
        ids = [ull.upload_file(key, _video_file(v), "video.mp4", "video/mp4", _stop) for v in videos]
        fields[to_video[0]] = ids if to_video[1] else ids[0]
    if to_audio:
        fid = ull.upload_file(key, _recording_file(recording), "recording.wav", "audio/wav", _stop)
        fields[to_audio[0]] = [fid] if to_audio[1] else fid
    return fields


def _tool_prompt(model: str, prompt: str):
    """The prompt for a model that changes a video: left out when empty, or when the model takes none
    (an upscaler, a lip sync)."""
    if not prompt.strip():
        return None
    if "prompt" not in ull.model_settings(model, should_stop=_stop):
        print(f"[MartLLM] {model} takes no prompt; it was not sent")
        return None
    return prompt


# ---------------------------------------------------------------- runs

def _run_image(path: str, payload: dict):
    key = ull.resolve_key()
    res = ull.make_images(key, path, payload, should_stop=_stop)
    tensors = []
    for item in res.get("data") or []:
        if item.get("b64_json"):
            tensors.append(_to_tensor(base64.b64decode(item["b64_json"])))
        elif item.get("url"):
            tensors.append(_to_tensor(ull.fetch_bytes(item["url"], key, should_stop=_stop)))
    if not tensors:
        raise ull.MartLLMError("MartLLM answered without a picture. Run it again; "
                               f"what it cost, if anything, is at {ull.ACTIVITY_URL}.")
    cost = (res.get("usage") or {}).get("cost_usd")
    print(f"[MartLLM] {len(tensors)} picture(s) from {res.get('model') or payload['model']}; cost {ull.money(cost)}")
    return (_batch(tensors), float(cost or 0.0))


def _run_video(payload: dict, key: str | None = None):
    key = key or ull.resolve_key()
    bar = comfy.utils.ProgressBar(100)  # made before the job starts: nothing after may fail before polling
    job = ull.submit_video(key, payload, should_stop=_stop)
    estimated = job.get("estimated_cost_usd")
    print(f"[MartLLM] video job {job['id']} started on {job.get('model')}; listed price "
          f"{ull.money(estimated)}, most it can cost {ull.money(job.get('max_cost_usd'))}")

    def tick(j, elapsed):
        p = j.get("progress")
        # The model reports progress on some jobs; otherwise show time against a 3-minute guess.
        bar.update_absolute(int(p * 100) if isinstance(p, (int, float)) and p > 0
                            else min(95, int(elapsed / 180 * 100)))

    job = ull.wait_video(key, job, on_tick=tick, should_stop=_stop, timeout=VIDEO_TIMEOUT)
    out_dir = os.path.join(folder_paths.get_output_directory(), SUBFOLDER)
    os.makedirs(out_dir, exist_ok=True)
    filename = f"martllm_{time.strftime('%Y%m%d-%H%M%S')}_{job['id'][:8]}.mp4"
    path = ull.download(job["results"][0]["url"], key, os.path.join(out_dir, filename), should_stop=_stop)
    bar.update_absolute(100)
    cost, exact = ull.final_cost(key, job, estimated, should_stop=_stop)
    print(f"[MartLLM] video saved to {path}; cost {ull.money(cost)}"
          + ("" if exact else " (listed price; the final charge is not in yet)"))
    video = VideoFromFile(path) if VideoFromFile else None
    return {
        "ui": {"images": [{"filename": filename, "subfolder": SUBFOLDER, "type": "output"}], "animated": (True,)},
        "result": (video, path, float(cost or 0.0), job["id"]),
    }


class _Node:
    CATEGORY = CATEGORY
    FUNCTION = "run"

    @classmethod
    def VALIDATE_INPUTS(cls, model=None, resolution=None, aspect_ratio=None, size=None):
        # These four skip ComfyUI's "value not in list" check on purpose: a workflow saved with a
        # model or option that has since left the list still runs, and MartLLM says what is wrong.
        return True


VIDEO_OUTPUTS = ("VIDEO", "STRING", "FLOAT", "STRING")
VIDEO_OUTPUT_NAMES = ("video", "file_path", "cost_usd", "job_id")


def _video_options():
    return {
        "duration_seconds": ("INT", {"default": 0, "min": 0, "max": 120,
                                     "tooltip": "Clip length. 0 = the model's shortest." + NOT_SUPPORTED}),
        "resolution": _resolution_input("video"),
        "aspect_ratio": _aspect_input(),
        "audio": ([AUTO, "on", "off"], {"default": AUTO,
                                        "tooltip": "Sound track, where the model offers it. Sound often costs more."}),
        "max_cost": MAX_COST_INPUT,
        "seed": SEED_INPUT,
    }


RECORDING_INPUT = ("AUDIO", {"tooltip": "A recording (Load Audio): the voice a talking-avatar or lip-sync model "
                                         "speaks, or sound a reference-to-video model follows. Sent as a WAV file."})


def _video_input(tooltip: str):
    return ("VIDEO", {"tooltip": tooltip + " MP4 or MOV is sent as it is; any other video is turned into MP4. "
                                           "Up to 50 MB."})


class MartLLMTextToVideo(_Node):
    DESCRIPTION = "Makes a video from a prompt (Veo, Kling, Seedance, Wan and more) on your MartLLM key."
    RETURN_TYPES = VIDEO_OUTPUTS
    RETURN_NAMES = VIDEO_OUTPUT_NAMES
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": _model_input("t2v", "vidu/viduq3-turbo-text-to-video", " Models that work from text alone "
                                      "come first; the ones after them may need a picture (use MartLLM Image to "
                                      "Video)."),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                **_video_options(),
            },
            "optional": {"recording": RECORDING_INPUT},
        }

    def run(self, model, prompt, duration_seconds=0, resolution=AUTO, aspect_ratio=AUTO, audio=AUTO,
            max_cost=0.0, seed=0, recording=None, **_old_inputs):
        key = ull.resolve_key()
        return _run_video(ull.video_payload(model, prompt, duration_seconds, resolution, aspect_ratio, audio,
                                            max_cost, media=_media(key, model, recording=recording)), key)


class MartLLMImageToVideo(_Node):
    DESCRIPTION = ("Makes a video that starts from a picture, or follows reference pictures, videos and "
                   "recordings (Seedance 2.0, Wan 3.0 and Kling reference-to-video), on your MartLLM key.")
    RETURN_TYPES = VIDEO_OUTPUTS
    RETURN_NAMES = VIDEO_OUTPUT_NAMES
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": _model_input("i2v", "minimax/hailuo-02-standard-image-to-video"),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                **_video_options(),
            },
            "optional": {
                # Optional since 1.2 (a reference-to-video model can follow videos alone); a workflow saved
                # with it connected keeps it.
                "image": ("IMAGE", {"tooltip": "The first frame. For a reference-to-video model: the reference "
                                               "pictures (a batch of up to 8)."}),
                "end_image": ("IMAGE", {"tooltip": "Last frame, for models that blend two pictures."}),
                "image_role": ([AUTO, "first frame", "reference"], {
                    "default": AUTO, "tooltip": "auto = reference for a reference-to-video model, "
                                                "first frame for every other model."}),
                "reference_video": _video_input("A video the clip follows (motion, camera, subject), for a "
                                                "reference-to-video model. Its length can add to the price; "
                                                "MartLLM Price shows it."),
                "reference_video_2": _video_input("A second reference video."),
                "reference_video_3": _video_input("A third reference video."),
                "recording": RECORDING_INPUT,
            },
        }

    def run(self, model, prompt, duration_seconds=0, resolution=AUTO, aspect_ratio=AUTO, audio=AUTO,
            max_cost=0.0, seed=0, image=None, end_image=None, image_role=AUTO, reference_video=None,
            reference_video_2=None, reference_video_3=None, recording=None, **_old_inputs):
        videos = [reference_video, reference_video_2, reference_video_3]
        if image is None and recording is None and all(v is None for v in videos):
            raise ull.MartLLMError("Connect a picture (image), or for a reference-to-video model a reference "
                                   "video or a recording. Nothing was charged.")
        key = ull.resolve_key()
        end = _image_uris(end_image, 1)[0] if end_image is not None else None
        media = _media(key, model, videos, recording)
        return _run_video(ull.video_payload(model, prompt, duration_seconds, resolution, aspect_ratio, audio,
                                            max_cost, images=_image_uris(image) if image is not None else None,
                                            end_image=end, image_role=image_role, media=media), key)


UPSCALE_INPUT = ([AUTO, "1", "2", "4"], {"default": AUTO, "tooltip": "Upscalers only: how many times larger "
                                         "the video comes back (1 keeps the size and only cleans it up). "
                                         "auto = the model's default."})


class MartLLMVideoToVideo(_Node):
    DESCRIPTION = ("Changes a video you give it: edit or restyle it from a prompt, extend it, move a character "
                   "the way the video moves (motion control), make a mouth follow a recording (lip sync), or "
                   "upscale it. On your MartLLM key.")
    RETURN_TYPES = VIDEO_OUTPUTS
    RETURN_NAMES = VIDEO_OUTPUT_NAMES
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": _video_input("The video to change (Load Video, or any node whose output is VIDEO). "
                                      "Most models bill per second of it."),
                "model": _model_input("v2v", "wan/wan-2-7-video-to-video", " Every model here changes a video: "
                                      "edit, extend, video to video, motion control, lip sync, upscale."),
                "prompt": ("STRING", {"multiline": True, "default": "",
                                      "tooltip": "What to change. Upscalers and lip sync take none: leave it "
                                                 "empty."}),
                **_video_options(),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Motion control: the character that moves like the video. "
                                               "Other models that take a picture: a reference."}),
                "recording": RECORDING_INPUT,
                "upscale_factor": UPSCALE_INPUT,
            },
        }

    def run(self, video, model, prompt, duration_seconds=0, resolution=AUTO, aspect_ratio=AUTO, audio=AUTO,
            max_cost=0.0, seed=0, image=None, recording=None, upscale_factor=AUTO, **_old_inputs):
        key = ull.resolve_key()
        media = _media(key, model, [video], recording, picture=image, upscale_factor=upscale_factor)
        return _run_video(ull.video_payload(model, _tool_prompt(model, prompt), duration_seconds, resolution,
                                            aspect_ratio, audio, max_cost, media=media), key)


def _image_options(size_first: bool):
    # Inputs that existed before 1.1 keep their place, so workflows saved with 1.0 still load.
    size = {"size": (SIZES, {"default": AUTO, "tooltip": "Width x height. auto = the model's default."
                             + NOT_SUPPORTED})}
    return {
        **(size if size_first else {}),
        "n": ("INT", {"default": 1, "min": 1, "max": 10, "tooltip": "How many pictures."}),
        "max_cost": MAX_COST_INPUT,
        "seed": SEED_INPUT,
        **({} if size_first else size),
        "aspect_ratio": _aspect_input(),
        "resolution": _resolution_input("image"),
    }


class MartLLMImage(_Node):
    DESCRIPTION = "Makes pictures from a prompt (Flux, Seedream, Nano Banana and more) on your MartLLM key."
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("image", "cost_usd")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": _model_input("image", "venice/z-image-turbo"),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            **_image_options(size_first=True),
        }}

    def run(self, model, prompt, size=AUTO, aspect_ratio=AUTO, resolution=AUTO, n=1, max_cost=0.0, seed=0,
            **_old_inputs):
        return _run_image(ull.IMAGE_PATH, ull.image_payload(model, prompt, size, aspect_ratio, resolution,
                                                            n, max_cost))


class MartLLMImageEdit(_Node):
    DESCRIPTION = "Changes a picture from a prompt (Nano Banana, Flux, Seedream edit models) on your MartLLM key."
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("image", "cost_usd")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The picture to change. In a batch, the first is changed "
                                               "and the rest are references."}),
                "model": _model_input("image_edit", "google/nano-banana-2-edit"),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                **_image_options(size_first=False),
            },
            "optional": {
                "reference_image": ("IMAGE", {"tooltip": "Extra pictures the model can borrow from."}),
            },
        }

    def run(self, image, model, prompt, size=AUTO, aspect_ratio=AUTO, resolution=AUTO, n=1, max_cost=0.0,
            seed=0, reference_image=None, **_old_inputs):
        images = _image_uris(image)
        if reference_image is not None:
            images = (images + _image_uris(reference_image))[:8]
        return _run_image(ull.EDIT_PATH, ull.image_payload(model, prompt, size, aspect_ratio, resolution,
                                                           n, max_cost, images=images))


class MartLLMPrice(_Node):
    DESCRIPTION = ("Asks MartLLM what a picture or video would cost with these settings, before you make it. "
                   "Nothing is made or charged. Connect summary to a Preview as Text node to read it.")
    RETURN_TYPES = ("FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("price_usd", "max_cost_usd", "summary")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        current = models.lists()
        ids = sorted(set().union(*(current[k] for k in models.KINDS)))
        res = [AUTO] + current["video_resolutions"] + [r for r in current["image_resolutions"]
                                                       if r not in current["video_resolutions"]]
        return {
            "required": {
                "model": (ids, {"default": "venice/z-image-turbo" if "venice/z-image-turbo" in ids else ids[0],
                                "tooltip": "Any image or video model. Press R to refresh the list."}),
                "prompt": ("STRING", {"multiline": True, "default": "",
                                      "tooltip": "The prompt you will send. The price does not depend on "
                                                 "its wording, but an empty prompt is refused."}),
                "duration_seconds": ("INT", {"default": 0, "min": 0, "max": 120,
                                             "tooltip": "Video only. 0 = the model's shortest."}),
                "resolution": (res, {"default": AUTO}),
                "aspect_ratio": _aspect_input(),
                "audio": ([AUTO, "on", "off"], {"default": AUTO, "tooltip": "Video only."}),
                "size": (SIZES, {"default": AUTO, "tooltip": "Pictures only."}),
                "n": ("INT", {"default": 1, "min": 1, "max": 10, "tooltip": "Pictures only: how many."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "The source picture, for an edit or image-to-video model. "
                                               "MartLLM checks the request as if it were real, so such a "
                                               "model needs one to be priced."}),
                "video": _video_input("The video, for a model that changes one or follows a reference video. "
                                      "Many bill per second of it, so it is needed for the price; it is "
                                      "uploaded (free), nothing is made."),
                "recording": RECORDING_INPUT,
                "upscale_factor": UPSCALE_INPUT,
            },
        }

    @classmethod
    def IS_CHANGED(cls, **_inputs):
        return float("nan")  # prices move with the market: ask again on every run (it is free)

    def run(self, model, prompt, duration_seconds=0, resolution=AUTO, aspect_ratio=AUTO, audio=AUTO,
            size=AUTO, n=1, image=None, video=None, recording=None, upscale_factor=AUTO):
        key = ull.resolve_key()
        path = models.path_for(model)
        if path is None:  # not in the list: ask MartLLM, which names the route or says there is no such model
            _, info = ull.request("GET", "/v1/models/" + model, key, should_stop=_stop)
            path = (info.get("endpoints") or [ull.IMAGE_PATH])[0]
        if model in models.lists()["v2v"]:  # a model that changes a video: as MartLLM Video to Video sends it
            media = _media(key, model, [video], recording, picture=image, upscale_factor=upscale_factor)
            payload = ull.video_payload(model, _tool_prompt(model, prompt), duration_seconds, resolution,
                                        aspect_ratio, audio, media=media)
        elif path == ull.VIDEO_PATH:
            media = _media(key, model, [video], recording, upscale_factor=upscale_factor)
            payload = ull.video_payload(model, prompt, duration_seconds, resolution, aspect_ratio, audio,
                                        images=_image_uris(image) if image is not None else None, media=media)
        else:
            payload = ull.image_payload(model, prompt, size, aspect_ratio, resolution, n,
                                        images=_image_uris(image) if image is not None else None)
        q = ull.quote(key, path, payload, should_stop=_stop)
        summary = ull.quote_summary(q)
        print("[MartLLM] " + summary)
        return (float(q.get("cost_usd") or 0.0), float(q.get("max_cost_usd") or 0.0), summary)


# The four first nodes keep their ids from before the rename (MartLLM was UberLLM), so saved
# workflows keep loading. Only the names shown in ComfyUI changed.
NODE_CLASS_MAPPINGS = {
    "UberLLMImage": MartLLMImage,
    "UberLLMImageEdit": MartLLMImageEdit,
    "UberLLMTextToVideo": MartLLMTextToVideo,
    "UberLLMImageToVideo": MartLLMImageToVideo,
    "MartLLMPrice": MartLLMPrice,
    "MartLLMVideoToVideo": MartLLMVideoToVideo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "UberLLMImage": "MartLLM Image",
    "UberLLMImageEdit": "MartLLM Image Edit",
    "UberLLMTextToVideo": "MartLLM Text to Video",
    "UberLLMImageToVideo": "MartLLM Image to Video",
    "MartLLMPrice": "MartLLM Price",
    "MartLLMVideoToVideo": "MartLLM Video to Video",
}

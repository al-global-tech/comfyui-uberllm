# comfyui-martllm

ComfyUI nodes that make pictures and videos with your own [MartLLM](https://martllm.com) API key.
MartLLM is an open market where many sellers offer the same models (Veo, Kling, Seedance, Wan,
Hailuo, Vidu, Flux, Seedream, Nano Banana and more), so one key and one prepaid balance cover all of
them. No GPU needed.

> MartLLM was called UberLLM until November 2026 and this pack was `comfyui-uberllm`. Workflows saved
> with it keep loading, and the `UBERLLM_API_KEY` variable still works.

## Nodes

| Node | What it does | Outputs |
|---|---|---|
| **MartLLM Image** | Pictures from a prompt | `IMAGE`, cost in USD |
| **MartLLM Image Edit** | Changes a picture from a prompt; extra pictures are references | `IMAGE`, cost in USD |
| **MartLLM Text to Video** | A video from a prompt | `VIDEO`, file path, cost in USD, job id |
| **MartLLM Image to Video** | A video that starts from a picture (optional last frame), or follows reference pictures (up to 8), reference videos (up to 3) and a recording | `VIDEO`, file path, cost in USD, job id |
| **MartLLM Video to Video** | Changes a video you give it: edit or restyle it from a prompt, extend it, motion control (a picture of a character moves like the video), lip sync (with a recording), upscale | `VIDEO`, file path, cost in USD, job id |
| **MartLLM Price** | What a picture or video would cost with these settings, including a video or recording you connect. Nothing is made or charged | price in USD, most it can cost, a one-line summary |

How they behave:

- **The model list is live.** It is read from MartLLM's model list, kept for 5 minutes, and read again
  when you press `R` (Refresh node definitions) or reload ComfyUI. New models show up without updating
  the pack. With no internet, the last list read is used (or the one shipped with the pack).
- **`auto` leaves a setting to the model** (so does a length of 0). Each model makes only certain
  lengths, sizes and shapes. Pick one it does not make and MartLLM refuses the request before anything
  is charged, and the node shows MartLLM's own message, which lists the ones the model does make.
- **Price before, cost after.** Put a **MartLLM Price** node next to a generator with the same settings
  and connect `summary` to a **Preview as Text** node. Each generator also prints the listed price and
  the most the job can cost when it starts, and gives the real charge on `cost_usd` when it ends.
- **`max_cost`** (US dollars, 0 = no limit): if the request can cost more, nothing is made or charged.
- **`seed`** is not sent to the model. ComfyUI reuses the last result while nothing changes; a new seed
  makes it run again.
- **Videos** are saved to `ComfyUI/output/martllm/` and shown on the node. Connect `video` to any node
  that takes `VIDEO`. MartLLM keeps the file for about 3 hours, so the local copy is the one to keep.
- **Text to Video** lists the models that work from a prompt alone first. The models after them also
  take a picture, and some of those need one: MartLLM then says so before any charge.
- **Videos and recordings in.** Connect a `VIDEO` (Load Video, or any node that outputs one) or an
  `AUDIO` (Load Audio) to the `video`, `reference_video` or `recording` inputs. Before anything is sent,
  the node reads the model's own settings from MartLLM and puts each one in the field that model takes;
  a model that takes no video, no recording or no picture is refused right there, before any upload or
  charge. Each file is then uploaded to your account as a file (free, kept 24 hours, the same file is
  not uploaded twice) and the job gets its id, so a video is never squeezed into the request.
  - Videos: MP4 or MOV goes as it is; any other video (WebM, frames made in the workflow) is turned
    into MP4 first. Up to 50 MB.
  - Recordings: sent as a 16-bit WAV (a long stereo one is mixed to mono to stay under 50 MB).
  - Most video tools bill per second of the video you give them. On a reference-to-video model the
    reference videos' length can add to the price: Seedance 2.0 and 2.5 bill their seconds with the
    clip's, at the model's lower with-video rate; Wan 3.0, Kling 4.0, HappyWan and MiniMax H3 measure
    them before any charge and the quote includes them. Seedance 2.0 takes up to 3 reference videos of
    2 to 15 seconds each, 15 seconds in all; each model's page lists its own limits, and MartLLM says
    so before any charge when one is passed.
  - Put a **MartLLM Price** node on the same video to see the exact price first.
- **Video to Video** lists every model that changes a given video. Leave `prompt` empty for an upscaler
  or a lip sync (they take none). `image` is the character for motion control; `recording` is the voice
  for lip sync; `upscale_factor` is for upscalers.
- **Cancel** in ComfyUI stops the run and asks MartLLM to stop the video job. A job the seller has
  already finished is still billed. A failed, cancelled or expired job costs nothing.
- **Network trouble** is retried with a growing pause. A video job is started with a one-time id, so a
  retry never starts a second paid job. A picture request that already reached MartLLM is never sent
  twice.

## Install

**ComfyUI-Manager:** open *Custom Nodes Manager*, search for `MartLLM`, install, restart ComfyUI.

**By hand:**

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/al-global-tech/comfyui-uberllm comfyui-martllm
```

Restart ComfyUI. The pack needs nothing beyond what ComfyUI already has (Python standard library,
torch, numpy, Pillow). ComfyUI 0.3.31 or newer.

## Your API key

The key is never typed into a node, so it is never saved in a workflow file or in the pictures and
videos ComfyUI makes. You can share both safely.

1. Sign in at [martllm.com](https://martllm.com), add credit, and make a key under
   [Dashboard → API keys](https://martllm.com/dashboard/keys).
2. Give it to ComfyUI in one of these ways. The first one found is used.

   | Where | How |
   |---|---|
   | Environment variable | `export MARTLLM_API_KEY=ull_...` (Windows: `set MARTLLM_API_KEY=ull_...`), then start ComfyUI |
   | A file in your home folder | Save the key as one line in `~/.martllm/api_key` (Windows: `C:\Users\<you>\.martllm\api_key`) |
   | A file in the pack folder | Save the key as one line in `ComfyUI/custom_nodes/comfyui-martllm/martllm_api_key.txt` |
   | A file anywhere | Set `MARTLLM_KEY_FILE` to its path |

   A key file is read on every run, so you can change it without restarting ComfyUI. The file in the
   pack folder is ignored by git and is never part of a published copy of the pack.

## Example workflows

Drag a file from [`examples/`](examples) onto the ComfyUI canvas (they are also listed in ComfyUI under
Templates once the pack is installed).

| Workflow | What it shows |
|---|---|
| [`price_then_text_to_video.json`](examples/price_then_text_to_video.json) | **MartLLM Price** → **Preview as Text** to read the price for free, then **MartLLM Text to Video** with the same settings (Vidu Q3 Turbo, 4 s, 540p, 16:9, `max_cost` $0.50) |
| [`reference_video_to_video.json`](examples/reference_video_to_video.json) | **Load Video** → **MartLLM Price** (free) and **MartLLM Image to Video** with Seedance 2.0 Mini reference-to-video: a 4 s, 480p clip that moves the way your reference video moves, `max_cost` $0.20. Pick your own clip in Load Video |
| [`image_then_video.json`](examples/image_then_video.json) | **MartLLM Image** (Z-Image Turbo, 1024x768) → **Preview Image**, and the same picture as the first frame of **MartLLM Image to Video** (Hailuo 02 Standard, 6 s) |

Listed on 2026-11-25: Z-Image Turbo $0.0042 a picture, Hailuo 02 Standard image to video from $0.0154 a
second. On 2026-12-14 a 4 s 480p Seedance 2.0 Mini clip following a 3 s reference video cost $0.109, and
upscaling a 3 s video to 1080p cost $0.0153. Prices move with the market; the Price node and each model's page at
[martllm.com](https://martllm.com/?type=video#models) show today's.

## What you pay

- What the seller charged for what was made, never more than the most-it-can-cost shown when the job
  starts. Every request is in [Dashboard → Activity](https://martllm.com/dashboard/activity).
- Nothing for a request that is refused, or for a video job that fails, is cancelled or expires.
- A video's exact charge can arrive up to about 30 seconds after the file. The node waits for it; if
  it is not in after 45 seconds, `cost_usd` is the listed price and the console says so.

API details: [martllm.com/docs/media](https://martllm.com/docs/media).

## Settings

| Environment variable | Default | Use |
|---|---|---|
| `MARTLLM_API_KEY` | (none) | Your key |
| `MARTLLM_KEY_FILE` | (none) | Path of a file that holds the key |
| `MARTLLM_VIDEO_TIMEOUT_MINUTES` | `30` | How long to wait for a video before asking MartLLM to stop it |
| `MARTLLM_BASE_URL` | `https://api.martllm.com` | API address |
| `MARTLLM_MODELS_URL` | `<API address>/v1/models?type=image,video` | Where the model list is read from |

## For developers

- `python3 tests/test_offline.py` runs the nodes' own code against a stand-in MartLLM on your machine,
  with stubs for ComfyUI, torch, numpy and Pillow: inputs and outputs, request bodies, retries, polling,
  cancel, download, price, error texts and the example workflows. No key, no internet, no charge.
- `python3 martllm_models.py --write-cache` refreshes `models_cache.json`, the list used when MartLLM
  cannot be reached the first time.
- Node ids `UberLLMImage`, `UberLLMImageEdit`, `UberLLMTextToVideo` and `UberLLMImageToVideo` are kept
  from before the rename so saved workflows keep loading. `MartLLMPrice` is new in 1.1.0,
  `MartLLMVideoToVideo` in 1.2.0.
- 1.2.1: a video given as text (some nodes and API prompts pass a file name) is read only from
  ComfyUI's input folder. A web address, an absolute path or a path that leaves the folder is refused
  before anything is uploaded or charged; connect a **Load Video** node for any other video.
- 1.2.0 made **Image to Video**'s `image` optional (a reference-to-video model can follow videos alone)
  and added only optional inputs at the end, so workflows saved with 1.1 load with their links and
  settings as they were.
- 1.1.0 removed the `api_key` input the 1.0 nodes had. A workflow saved with a key typed there still
  loads; the key in it is ignored, so set it up as above.

### Publishing

The pack is published to the [Comfy Registry](https://registry.comfy.org), which feeds ComfyUI-Manager.
`pyproject.toml` names the publisher `martllm`; that publisher has to exist on the registry first.

1. Sign in at [registry.comfy.org](https://registry.comfy.org) and create the publisher with id `martllm`
   (it can't be changed later; if that id is taken, put the one you get in `[tool.comfy] PublisherId`).
2. On the registry, open the publisher and create an API key. Copy it; it is shown once.
3. Either run `pip install comfy-cli && comfy node publish` in this folder and paste the key, or publish
   from GitHub Actions: move `.github/publish_action.yml` to `.github/workflows/publish_action.yml`
   (pushing a workflow file needs a GitHub login with the `workflow` permission), add the key as the
   Actions secret `REGISTRY_ACCESS_TOKEN`, and run *Publish to Comfy registry*.
4. For a new release, raise `version` in `pyproject.toml` and in `martllm_client.py`, then push.

## License

MIT

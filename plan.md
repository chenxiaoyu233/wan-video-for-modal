# wani2v.py — Plan

## 1. Goal

A single-file Python CLI (`wani2v.py`) that runs the
[Wan-AI/Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B)
image-to-video model on Modal's serverless GPU infrastructure.

```
$ python wani2v.py --image cat.jpg --prompt "a cat surfing" \
    --size 1280*720 --frames 81 --fps 16 --out cat.mp4
```

- **Input:** local image path, text prompt, plus optional size / frame count
  / framerate / seed / output path.
- **Output:** an `.mp4` written to the local filesystem.
- **Where it runs:** Image upload, model download, and inference all happen
  on Modal; only argument parsing and final file write happen locally.

## 2. Facts that shape the design

Confirmed from the model card and the
[Wan2.2 repo](https://github.com/Wan-Video/Wan2.2):

| Fact | Implication |
|------|-------------|
| Inference is driven by `generate.py` in the Wan2.2 repo, not by `diffusers`. | The Modal image must `git clone` Wan2.2 and `pip install -r requirements.txt`. We invoke `generate.py` as a subprocess (simplest, matches upstream). |
| 14B model, minimum **80 GB VRAM** for single-GPU with `--offload_model True --convert_model_dtype`. | Use `gpu="H100"` (80 GB) or `gpu="A100-80GB"`. Smaller GPUs will OOM. |
| Weights live under one HF repo (`Wan-AI/Wan2.2-I2V-A14B`), referenced as a single `--ckpt_dir`. Several tens of GB. | Cache once in a Modal **Volume** mounted at `/weights`. Subsequent runs reuse it — no re-download. |
| Supported sizes: `1280*720`, `720*1280`, `832*480`, `480*832` (i.e. 720P / 480P at portrait or landscape). | Validate `--size` against this set. Default `832*480` for cheaper test runs. |
| Native output fps is 16 for I2V-A14B; duration is controlled by `--frame_num`. | Expose `--frames` (passed through) and `--fps` (post-process with ffmpeg if user wants a different playback fps). |
| `generate.py` writes its result to a path passed via `--save_file`. | We give it a temp path inside the container, read the bytes back, and the local CLI writes them to `--out`. |
| `flash_attn` is in `requirements.txt` and is fragile to install. | Install it in its own `pip_install` step after torch is present, allow `pip install` to skip on failure only as a last resort. |

## 3. Architecture

```
┌─ local: wani2v.py ──────────────┐        ┌─ Modal cloud ──────────────────┐
│  argparse → read image bytes    │        │  Volume /weights (persistent)  │
│  modal run / .remote() call ────┼──────► │  ┌──────────────────────────┐  │
│                                 │        │  │ ensure_weights()         │  │
│                                 │        │  │   huggingface-cli dl     │  │
│                                 │        │  └──────────────────────────┘  │
│                                 │        │  ┌──────────────────────────┐  │
│                                 │        │  │ @app.function(gpu="H100")│  │
│                                 │        │  │ generate(img_bytes,...): │  │
│                                 │        │  │   write img to /tmp      │  │
│                                 │        │  │   subprocess generate.py │  │
│                                 │        │  │   return mp4 bytes       │  │
│                                 │        │  └──────────────────────────┘  │
│  receive bytes → write --out    │ ◄──────┼────────────────────────────────│
└─────────────────────────────────┘        └────────────────────────────────┘
```

Everything lives in `wani2v.py`. Two Modal entities: one Volume, one Function
(plus a small helper Function to seed the volume).

## 4. Step-by-step build plan

### Step 1 — Skeleton & imports
- Top of file: `import argparse, pathlib, sys, modal`.
- `APP_NAME = "wani2v"`, `MODEL_REPO = "Wan-AI/Wan2.2-I2V-A14B"`,
  `WEIGHTS_DIR = "/weights/Wan2.2-I2V-A14B"`, `WAN_REPO_DIR = "/opt/Wan2.2"`.
- `app = modal.App(APP_NAME)`.

### Step 2 — Build the Modal image
Build it as one expression so caching works:

```python
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch>=2.4.0", "huggingface_hub[cli]")
    .run_commands(
        f"git clone https://github.com/Wan-Video/Wan2.2.git {WAN_REPO_DIR}",
        f"pip install -r {WAN_REPO_DIR}/requirements.txt",
    )
)
```

Notes:
- `ffmpeg` is needed for the optional `--fps` post-process and for video
  muxing inside `generate.py`.
- If `flash_attn` fails in `requirements.txt`, split it into a separate
  `.pip_install("flash-attn", extra_options="--no-build-isolation")` step
  after the rest succeeds.

### Step 3 — Persistent Volume for weights
```python
weights_vol = modal.Volume.from_name("wani2v-weights", create_if_missing=True)
```
Mount it on every function at `/weights`.

### Step 4 — `ensure_weights()` function
A CPU-only Modal function that:
1. Checks for a sentinel file like `/weights/Wan2.2-I2V-A14B/.ok`.
2. If missing, runs
   `huggingface-cli download Wan-AI/Wan2.2-I2V-A14B --local-dir /weights/Wan2.2-I2V-A14B`.
3. Touches the sentinel and calls `weights_vol.commit()`.

Signature:
```python
@app.function(image=image, volumes={"/weights": weights_vol}, timeout=60*60)
def ensure_weights() -> None: ...
```
Called once at the start of every CLI invocation; the sentinel check makes
it a no-op after the first run.

### Step 5 — `generate()` function (the GPU one)
```python
@app.function(
    image=image,
    gpu="H100",                     # 80 GB; fall back to "A100-80GB"
    volumes={"/weights": weights_vol},
    timeout=60*60,
)
def generate(
    image_bytes: bytes,
    image_suffix: str,
    prompt: str,
    size: str,
    frames: int,
    seed: int | None,
) -> bytes: ...
```

Body:
1. Write `image_bytes` to `/tmp/input{image_suffix}`.
2. Choose output path `/tmp/out.mp4`.
3. Build the command:
   ```
   python generate.py
     --task i2v-A14B
     --ckpt_dir /weights/Wan2.2-I2V-A14B
     --size {size}
     --frame_num {frames}
     --image /tmp/input{image_suffix}
     --prompt "{prompt}"
     --offload_model True
     --convert_model_dtype
     --save_file /tmp/out.mp4
     [--base_seed {seed}]
   ```
4. `subprocess.run(..., cwd=WAN_REPO_DIR, check=True)`. Stream stdout/stderr
   so the user sees progress in the local terminal (Modal forwards logs).
5. Read `/tmp/out.mp4` and return the bytes.

### Step 6 — Optional fps re-mux
If the caller passes `--fps` and it differs from the model's native 16 fps,
either:
- (simple) re-encode in `generate()` with
  `ffmpeg -i out.mp4 -filter:v "fps={fps}" out_fps.mp4`, **or**
- (better quality) interpolate, but that adds a second model — skip for v1.

For v1, do the simple `ffmpeg fps=` filter. Document that this only changes
playback rate, not motion smoothness.

### Step 7 — Local CLI entry point
At the bottom of the file:

```python
@app.local_entrypoint()
def main(
    image: str,
    prompt: str,
    size: str = "832*480",
    frames: int = 81,        # ≈ 5 s at 16 fps
    fps: int = 16,
    seed: int = -1,
    out: str = "out.mp4",
) -> None:
    img_path = pathlib.Path(image)
    img_bytes = img_path.read_bytes()
    ensure_weights.remote()
    video_bytes = generate.remote(
        image_bytes=img_bytes,
        image_suffix=img_path.suffix or ".jpg",
        prompt=prompt,
        size=size,
        frames=frames,
        seed=None if seed < 0 else seed,
    )
    pathlib.Path(out).write_bytes(video_bytes)
    print(f"wrote {out} ({len(video_bytes)/1e6:.1f} MB)")
```

Modal's `local_entrypoint` already wires kwargs to `argparse` — no manual
argparse needed. Users run:

```
modal run wani2v.py --image cat.jpg --prompt "a cat surfing"
```

If the user explicitly wants `python wani2v.py ...` instead of
`modal run ...`, add a tiny `if __name__ == "__main__":` block that invokes
`modal.runner.run_app` or just shells out to `modal run`. **Decision for
v1: stick with `modal run`** — it's the idiomatic Modal CLI and avoids
re-implementing the runner.

### Step 8 — Input validation
Before calling `.remote()`:
- `size` must be one of `{"1280*720", "720*1280", "832*480", "480*832"}`.
- `frames` should be of the form `4n+1` (Wan2.2 expects this); round up
  with a warning if not.
- `image` path must exist and have a supported suffix (`.jpg/.jpeg/.png`).

### Step 9 — Manual verification
1. `modal run wani2v.py::ensure_weights` once; confirm volume gets ~30 GB.
2. Smoke test with the smallest config: `--size 832*480 --frames 41`
   (~2.5 s, fastest run).
3. Full test at `--size 1280*720 --frames 81`.
4. Re-run the smoke test to confirm weights are cached (no re-download).
5. Open the resulting mp4 locally; check resolution, duration, and that
   the first frame resembles the input image.

## 5. Defaults

| Flag | Default | Why |
|------|---------|-----|
| `--size` | `832*480` | Cheapest. Bump to 720P explicitly when needed. |
| `--frames` | `81` | ≈ 5 s at the model's native 16 fps; matches upstream examples. |
| `--fps` | `16` | Model's native rate; no re-mux needed. |
| `--seed` | `-1` | Sentinel for "random"; `generate()` translates to no `--base_seed`. |
| `--out` | `out.mp4` | Simple. |

## 6. Open questions / explicit non-goals

- **Prompt extension** (`--use_prompt_extend`) needs a DashScope API key and
  is out of scope for v1.
- **Multi-GPU FSDP/Ulysses** is out of scope; v1 is single-H100.
- **Audio**: I2V-A14B produces silent video. No audio handling.
- **Streaming progress**: Modal already streams subprocess logs to the
  local terminal, so no extra progress bar.
- **Caching of generated videos**: not needed; outputs are cheap to store
  locally and rarely re-requested with identical inputs.

## 7. Done criteria

`wani2v.py` is one file that:
1. Builds a Modal image with Wan2.2 + its deps.
2. Lazily downloads the model weights into a persistent Volume.
3. Accepts an image path, prompt, and basic params from the CLI.
4. Returns an mp4 written to the user's chosen `--out` path.
5. Re-runs in < 5 min for the default 480P / 41-frame smoke test once
   weights are cached.

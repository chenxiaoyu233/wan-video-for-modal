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
| Weights live under one HF repo (`Wan-AI/Wan2.2-I2V-A14B`), referenced as a single `--ckpt_dir`. Several tens of GB. | Cache once in a Modal **Volume** mounted at `/weights`, populated by `Image.run_function(...)` at image-build time. Modal only re-runs the download when the build function's source changes; otherwise the weights persist in the Volume forever. No sentinel files, no per-invocation "is it there?" check. |
| Supported sizes: `1280*720`, `720*1280`, `832*480`, `480*832` (i.e. 720P / 480P at portrait or landscape). | Validate `--size` against this set. Default `832*480`. **Caveat:** the upstream argparse help says *"the area (width\*height) of the generated video. For the I2V task, the aspect ratio of the output video will follow that of the input image."* — i.e. `--size` is an *area target*; Wan2.2 derives the output aspect from the input image and resizes internally. So `1280*720` and `720*1280` are equivalent for any given image. No client-side resize on our end. |
| Native output fps is 16 for I2V-A14B; duration is controlled by `--frame_num`. | Expose `--frames` (passed through) and `--fps` (post-process with ffmpeg if user wants a different playback fps). |
| `generate.py` writes its result to a path passed via `--save_file`. | We give it a temp path inside the container, read the bytes back, and the local CLI writes them to `--out`. |
| `flash_attn` is in `requirements.txt` and is fragile to install. | Install it in its own `pip_install` step after torch is present, allow `pip install` to skip on failure only as a last resort. |

## 3. Architecture

```
┌─ local: wani2v.py ──────────────┐        ┌─ Modal cloud ──────────────────────┐
│  argparse → read image bytes    │        │  Volume "wani2v-weights"           │
│                                 │        │  populated ONCE at image-build by  │
│                                 │        │  Image.run_function(_download_…)   │
│  modal run / .remote() call ────┼──────► │  ┌──────────────────────────────┐  │
│                                 │        │  │ @app.function(gpu="H100",    │  │
│                                 │        │  │   volumes={"/weights": vol}) │  │
│                                 │        │  │ generate(img_bytes, ...):    │  │
│                                 │        │  │   write img to /tmp          │  │
│                                 │        │  │   subprocess generate.py     │  │
│                                 │        │  │     --ckpt_dir /weights/...  │  │
│                                 │        │  │   return mp4 bytes           │  │
│                                 │        │  └──────────────────────────────┘  │
│  receive bytes → write --out    │ ◄──────┼────────────────────────────────────│
└─────────────────────────────────┘        └────────────────────────────────────┘
```

Everything lives in `wani2v.py`. Two Modal entities: one Volume, and one GPU
Function. The weights download is not a runtime function at all — it's an
image-build step.

## 4. Step-by-step build plan

### Step 1 — Skeleton & imports
- Top of file: `import argparse, pathlib, sys, modal`.
- `APP_NAME = "wani2v"`, `MODEL_REPO = "Wan-AI/Wan2.2-I2V-A14B"`,
  `WEIGHTS_DIR = "/weights/Wan2.2-I2V-A14B"`, `WAN_REPO_DIR = "/opt/Wan2.2"`.
- `app = modal.App(APP_NAME)`.

### Step 2 — Persistent Volume for weights
```python
weights_vol = modal.Volume.from_name("wani2v-weights", create_if_missing=True)
```
The Volume is the **only** mechanism we use for persistence. It lives across
runs, across image rebuilds, across deploys.

### Step 3 — Build the Modal image (and bake the weights download into it)

```python
def _download_weights():
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="Wan-AI/Wan2.2-I2V-A14B",
        local_dir="/weights/Wan2.2-I2V-A14B",
    )

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch>=2.4.0", "huggingface_hub")
    .run_commands(
        f"git clone https://github.com/Wan-Video/Wan2.2.git {WAN_REPO_DIR}",
        f"pip install -r {WAN_REPO_DIR}/requirements.txt",
    )
    .run_function(_download_weights, volumes={"/weights": weights_vol})
)
```

Why this is the right shape:
- `Image.run_function` executes **once**, at image-build time, with the
  Volume mounted. Modal caches the image by the hash of `_download_weights`'s
  source — change the function body and it re-runs; otherwise it never runs
  again.
- `snapshot_download` is idempotent: on any subsequent re-run, it sees the
  files already in the Volume and skips them. So even a forced rebuild is
  cheap.
- The GPU function below mounts the same Volume read-only and just *uses*
  the weights. No per-invocation download, no sentinel file, no
  `ensure_weights()` step in the CLI.

Notes:
- `ffmpeg` is for the optional `--fps` post-process and for any muxing
  inside `generate.py`.
- If `flash_attn` fails inside `requirements.txt`, split it into a separate
  `.pip_install("flash-attn", extra_options="--no-build-isolation")` step
  after the rest succeeds.

### Step 4 — `generate()` function (the GPU one)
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

### Step 5 — Optional fps re-mux (runs locally)
If the caller's `--fps` differs from the model's native 16 fps, re-mux on
the **local** machine after the bytes arrive — no point spending GPU-minute
$ on a CPU-bound transcode. Pseudocode at the tail of `main()`:

```python
if args.fps != 16:
    import shutil, subprocess, tempfile
    if not shutil.which("ffmpeg"):
        sys.exit("--fps requires ffmpeg on PATH")
    with tempfile.NamedTemporaryFile(suffix=".mp4") as src:
        src.write(video_bytes); src.flush()
        subprocess.run(
            ["ffmpeg", "-y", "-i", src.name,
             "-filter:v", f"fps={args.fps}", args.out],
            check=True,
        )
else:
    pathlib.Path(args.out).write_bytes(video_bytes)
```

Document that this only changes playback rate, not motion smoothness —
true interpolation would need a separate model and is out of scope.

### Step 6 — Local CLI entry point (with shell completion)

We deliberately **don't** use `@app.local_entrypoint()`. Reason: it forces
the user to invoke `modal run wani2v.py …`, which is Modal's CLI, not ours
— we can't attach shell completion to it. Owning an argparse parser lets
us declare `choices=…` for every enumerable flag, which is what zsh / bash
read when offering completions.

```python
#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
import argparse, pathlib, modal

ALLOWED_SIZES = ["832*480", "480*832", "1280*720", "720*1280"]
ALLOWED_GPUS  = ["H100", "A100-80GB", "H200", "B200"]

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wani2v")
    img = p.add_argument("--image",  required=True, help="path to input image")
    p.add_argument("--prompt",  required=True)
    p.add_argument("--size",    default="832*480", choices=ALLOWED_SIZES)
    p.add_argument("--frames",  type=int, default=81)
    p.add_argument("--fps",     type=int, default=16)
    p.add_argument("--seed",    type=int, default=-1)
    p.add_argument("--gpu",     default="H100", choices=ALLOWED_GPUS)
    p.add_argument("--out",     default="out.mp4")
    # Hint argcomplete to complete image-file paths only:
    try:
        from argcomplete.completers import FilesCompleter
        img.completer = FilesCompleter(["jpg", "jpeg", "png"])
    except ImportError:
        pass
    return p

if __name__ == "__main__":
    parser = _build_parser()
    try:
        import argcomplete
        argcomplete.autocomplete(parser)   # no-op unless invoked by the shell
    except ImportError:
        pass
    args = parser.parse_args()

    img_path = pathlib.Path(args.image)
    img_bytes = img_path.read_bytes()
    with app.run():
        fn = generate.with_options(gpu=args.gpu)
        video_bytes = fn.remote(
            image_bytes=img_bytes,
            image_suffix=img_path.suffix or ".jpg",
            prompt=args.prompt,
            size=args.size,
            frames=args.frames,
            seed=None if args.seed < 0 else args.seed,
        )
    pathlib.Path(args.out).write_bytes(video_bytes)
    print(f"wrote {args.out} ({len(video_bytes)/1e6:.1f} MB)")
```

Users now run:

```
python wani2v.py --image cat.jpg --prompt "a cat surfing"
# or, after `chmod +x wani2v.py`:
./wani2v.py --image cat.jpg --prompt "a cat surfing"
```

**Enabling completion (one-time setup on the user's machine):**

`argcomplete` is the smallest, most portable option — it works for bash and
zsh from one Python hook, driven by the parser we already wrote.

```
pip install argcomplete

# Option A: per-script (recommended; no global side effects)
#   bash → ~/.bashrc, zsh → ~/.zshrc
eval "$(register-python-argcomplete wani2v.py)"

# Option B: enable for every PYTHON_ARGCOMPLETE_OK script on the system
activate-global-python-argcomplete
```

After this, `./wani2v.py --<TAB>` lists flags, `--size <TAB>` cycles
through `832*480 / 480*832 / 1280*720 / 720*1280`, `--gpu <TAB>` cycles
through the GPU list, and `--image <TAB>` completes only `.jpg / .jpeg /
.png` files in the current directory.

If we ever want a self-contained completion script (no `argcomplete`
runtime dep on the user's machine), we can also expose
`--print-completion {bash,zsh,fish}` later. Out of scope for v1.

### Step 7 — Input validation

`argparse` `choices=` already handles `--size` and `--gpu` — the shell
won't even let invalid values be tab-completed, and argparse rejects them
at parse time. Remaining manual checks:

- `frames` must satisfy `frames % 4 == 1` (Wan2.2 requirement). If not,
  round **up** to the next valid value and `print(f"warning: --frames
  rounded {orig} → {rounded}", file=sys.stderr)`. Don't error — get out of
  the user's way.
- `image` path must exist (`pathlib.Path(args.image).is_file()`); we
  already constrain the suffix via the completer hint, but argparse can't
  enforce file existence with `choices=`, so do it in code.
- If `--fps != 16`, check `shutil.which("ffmpeg")` before sending the call
  to Modal — fail fast locally rather than after a 5-minute GPU run.

### Step 8 — Manual verification
1. **First run (cold).** `./wani2v.py --image cat.jpg --prompt "..."
   --size 832*480 --frames 41`. Modal will build the image, which triggers
   `_download_weights` and populates the Volume (~30 GB, several minutes).
   Then inference runs.
2. **Second run (warm).** Same command again. The image is cached, so no
   download happens — just inference. Confirm the cold→warm gap is visible
   in the logs.
3. **Full-quality run.** `--size 1280*720 --frames 81`.
4. **Completion check.** After running
   `eval "$(register-python-argcomplete wani2v.py)"`, type
   `./wani2v.py --gpu <TAB>` and confirm the four GPU options appear.
5. Open the resulting mp4 locally; check resolution, duration, and that
   the first frame resembles the input image.

## 5. Defaults

| Flag | Default | Why |
|------|---------|-----|
| `--size` | `832*480` | Cheapest. Bump to 720P explicitly when needed. |
| `--frames` | `81` | ≈ 5 s at the model's native 16 fps; matches upstream examples. |
| `--fps` | `16` | Model's native rate; no re-mux needed. |
| `--seed` | `-1` | Sentinel for "random"; `generate()` translates to no `--base_seed`. |
| `--gpu` | `H100` | 80 GB, widely available. Valid: `H100`, `A100-80GB`, `H200`, `B200`. Anything <80 GB will OOM. |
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
2. Downloads the model weights **exactly once**, at image-build time, into
   a persistent Modal Volume. Subsequent runs reuse the cached weights with
   zero download.
3. Accepts an image path, prompt, and basic params from the CLI.
4. Returns an mp4 written to the user's chosen `--out` path.
5. Re-runs (warm) in < 5 min for the default 480P / 41-frame smoke test.

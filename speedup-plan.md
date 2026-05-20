# Wan2.2 I2V Speedup Plan

## 1. Goal

Add a **fast generation path** to `wani2v.py` without disturbing the existing,
already-working base-model path. The fast path should reduce wall-clock latency
by roughly an order of magnitude per video, paid for by a small quality cost
that we accept in exchange.

Concretely, the goal is to be able to invoke the existing CLI with one new
flag, e.g.

```
$ python wani2v.py --image cat.jpg --prompt "a cat surfing" \
    --size 1280x720 --frames 81 --mode lightning --out cat.mp4
```

…and have it produce a comparable video using ~4 sampling steps instead of the
upstream default ~40, while leaving every other behaviour (Modal app, volume
layout, GPU selection, ffmpeg FPS remux, output file naming) unchanged.

Out of scope for this plan:
- Multi-GPU / FSDP / Ulysses sharding.
- Replacing the subprocess invocation of `generate.py` with an in-process
  pipeline.
- VAE caching / latent caching across calls.

Those are listed under **Later Optimizations** at the end of the document.

## 2. Background and why this works

The current implementation runs `Wan-AI/Wan2.2-I2V-A14B` through the upstream
`generate.py` from the Wan2.2 GitHub repo. With no extra flags, that script
uses the project's default of **40 sampling steps** per video. On a single
H100, that means a typical 81-frame, 720p clip takes several minutes per call.

`lightx2v/Wan2.2-Lightning` is a community **distilled-step LoRA** for Wan2.2.
The Lightning team trained low-rank adapters that, when fused on top of the
base I2V-A14B weights, allow the sampler to converge in **4 steps** instead of
40 — roughly a 10× reduction in diffusion compute, plus a smaller secondary
reduction in scheduler / CFG overhead.

Two facts shape the design:

1. **Lightning is a LoRA, not a standalone model.** The 4-step weights cannot
   replace the base checkpoint; they must be loaded *on top of* it via
   `--lora_dir` so the base model still provides the bulk of the parameters.
   This is why both the base repo and the Lightning repo must be cached.
2. **4-step sampling only works with the distilled adapter.** Setting
   `--sample_steps 4` against the raw base model produces unusable output. So
   the steps count and the LoRA must be selected together — they're really one
   single "mode," not two orthogonal flags.

That coupling is why this plan exposes a single `--mode {base,lightning}` flag
rather than a generic `--steps` flag.

## 3. Phase 1 — Mode switch (CLI surface)

### 3.1. New CLI flag

Add exactly one new flag to `_build_parser()` in [wani2v.py](wani2v.py):

```
--mode {base, lightning}    default: base
```

- `base` — current behaviour. Does not pass `--lora_dir` or `--sample_steps`;
  lets upstream `generate.py` use its built-in defaults (40 steps, no LoRA).
- `lightning` — appends `--lora_dir <LIGHTNING_I2V_LORA_DIR>` and
  `--sample_steps 4` to the subprocess invocation.

### 3.2. What we deliberately do NOT add

- **No generic `--steps` flag.** Steps and the LoRA are coupled (see §2).
  Exposing `--steps` would invite users to set `--steps 4` without the LoRA,
  which silently produces bad video.
- **No `--lora_dir` flag.** Users should not be picking LoRA paths from the
  CLI; the mode does that for them.
- **No `--cfg_scale` override yet.** Lightning has its own preferred CFG
  range; if we expose it later, we'll expose it with a default per mode rather
  than as a global flag.

### 3.3. Behaviours that stay unchanged

- `--gpu`, `--size`, `--frames`, `--fps`, `--seed`, `--out` keep current
  semantics.
- The 4n+1 frame rounding done by `_round_up_to_4n_plus_1` still applies in
  both modes.
- Local FFmpeg FPS remux (when `--fps != 16`) still runs after the Modal call.
- Default `--mode base` means existing scripts that don't pass `--mode`
  continue to work bit-for-bit identically.

## 4. Phase 2 — Lightning mode (Modal-side wiring)

### 4.1. New module-level constants

Add next to the existing `MODEL_REPO` / `WEIGHTS_DIR` block in
[wani2v.py](wani2v.py):

```python
LIGHTNING_REPO         = "lightx2v/Wan2.2-Lightning"
LIGHTNING_DIR          = "/weights/Wan2.2-Lightning"
LIGHTNING_I2V_LORA_DIR = (
    "/weights/Wan2.2-Lightning/"
    "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
)
```

Notes on the path:
- The Lightning HF repo contains multiple subdirectories (T2V, I2V, different
  ranks, different Seko versions). `Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1`
  is the **I2V** variant at rank 64, which matches the base I2V-A14B model and
  is the recommended pairing on the model card.
- All paths stay under `/weights` so they live inside the existing
  `wani2v-weights` Modal Volume; no new volume is needed.

### 4.2. Extend `_download_weights()`

The current helper only pulls the base repo:

```python
def _download_weights() -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_REPO, local_dir=WEIGHTS_DIR)
    weights_vol.commit()
```

Change it to pull **both** repos and commit **once** at the end:

```python
def _download_weights() -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_REPO,     local_dir=WEIGHTS_DIR)
    snapshot_download(repo_id=LIGHTNING_REPO, local_dir=LIGHTNING_DIR)
    weights_vol.commit()
```

Rationale:
- One `commit()` at the end keeps the volume's update atomic from the volume's
  perspective and avoids an interleaved half-populated state if the second
  download fails on the first build.
- The Lightning repo is small (LoRA shards + a few JSONs) compared to the base
  weights, so the marginal cost is negligible.
- Because this is invoked via `Image.run_function(...)` at image-build time
  (see [wani2v.py:101](wani2v.py:101)), the download only re-runs when the
  function's source bytes change. Adding the new `snapshot_download` line *is*
  such a change, so the next deploy will rebuild the image once, then never
  again until the function is touched.

### 4.3. Extend `generate(...)` to honour the mode

The current subprocess command is built in `generate(...)` around
[wani2v.py:121-134](wani2v.py:121). The change is purely additive: when
`mode == "lightning"`, append two extra args:

```python
cmd = [
    "python", "generate.py",
    "--task", "i2v-A14B",
    "--ckpt_dir", WEIGHTS_DIR,
    "--size", size,
    "--frame_num", str(frames),
    "--image", str(in_path),
    "--prompt", prompt,
    "--offload_model", "True",
    "--convert_model_dtype",
    "--save_file", str(out_path),
]
if mode == "lightning":
    cmd += [
        "--lora_dir",     LIGHTNING_I2V_LORA_DIR,
        "--sample_steps", "4",
    ]
if seed is not None:
    cmd += ["--base_seed", str(seed)]
```

Notes:
- `--offload_model True` and `--convert_model_dtype` stay on in both modes.
  They control VRAM behaviour, not sampling quality, and removing them in
  Lightning mode would risk OOM even though the per-step compute is lower —
  the model state in memory is the same size.
- `--base_seed` placement is unchanged so deterministic seeds keep working in
  both modes.
- The function signature gets one new parameter, `mode: str`, threaded from
  `main()` → `fn.remote(...)`.

### 4.4. Wiring in `main()`

In `main()` (around [wani2v.py:268-276](wani2v.py:268)), pass the new
parameter through:

```python
video_bytes = fn.remote(
    image_bytes=img_bytes,
    image_suffix=img_path.suffix or ".jpg",
    prompt=args.prompt,
    size=args.size,
    frames=args.frames,
    seed=None if args.seed < 0 else args.seed,
    mode=args.mode,
)
```

No other changes are needed in `main()`; the GPU selection logic
(`_generate_function_for_gpu`) is orthogonal to mode.

### 4.5. Backwards compatibility

Because `--mode` defaults to `base` and the new code path only appends
arguments when `mode == "lightning"`, every existing invocation of
`wani2v.py` produces a byte-identical subprocess command line as before. No
flag rename, no behavioural change in base mode.

## 5. Phase 3 — Test script profiles

### 5.1. Make `run_test.sh` use the fast path by default

Once Lightning has been smoke-tested and the team is happy with the output
quality, update [run_test.sh](run_test.sh) to pass `--mode lightning`. The
change is one new line in the `exec` block:

```bash
exec "$PYTHON" -u wani2v.py \
  --image "$IMAGE" \
  --prompt "$PROMPT" \
  --size 720x1280 \
  --frames 81 \
  --fps 16 \
  --seed 42 \
  --gpu H100 \
  --mode lightning \
  --out "$OUT"
```

### 5.2. Keep size and frame count as shell constants

`SIZE` and `FRAMES` stay as ordinary script variables — no new env-var
plumbing. If somebody wants to vary them, edit the script:

```bash
SIZE="720x1280"
FRAMES="81"
```

### 5.3. Running the base path for comparison

There is intentionally **no** `--mode` switch added to `run_test.sh`. For a
base-path comparison run, invoke `wani2v.py` directly with `--mode base`
rather than building a second shell-level toggle, e.g.:

```bash
./venv/bin/python wani2v.py \
  --image kokkoro.jpg \
  --prompt "$PROMPT" \
  --size 720x1280 \
  --frames 81 \
  --fps 16 \
  --seed 42 \
  --gpu H100 \
  --mode base \
  --out kokkoro_base_baseline.mp4
```

Reason: `run_test.sh` is a *smoke-test convenience*, not a configuration
matrix. Two shells are easier to read than one shell with a hidden mode flag.

## 6. Verification

### 6.1. Local static checks

Cheap and fast; should pass before any remote run is scheduled:

```bash
venv/bin/python -m compileall -q wani2v.py
venv/bin/python -m unittest discover -s tests -p "test_*.py"
bash -n run_test.sh
```

Expectations:
- `compileall` succeeds (no syntax errors introduced).
- The unit-test suite still passes — the existing tests are CLI-parsing and
  argument-validation tests that should continue to hold after adding
  `--mode`.
- `bash -n run_test.sh` succeeds (no shell syntax error from the new flag).

### 6.2. Remote smoke tests

Two complementary runs, same input image and prompt:

1. **Base comparison run** (baseline for quality and timing):
   ```bash
   ./venv/bin/python wani2v.py --mode base \
       --image kokkoro.jpg --prompt "$PROMPT" \
       --size 720x1280 --frames 81 --fps 16 --seed 42 \
       --gpu H100 --out kokkoro_base.mp4
   ```
2. **Fast path** (the thing we're shipping):
   ```bash
   ./run_test.sh   # which now passes --mode lightning
   ```

### 6.3. What to compare

For each run, capture and compare:

| Metric              | How to measure                                                                 |
|---------------------|--------------------------------------------------------------------------------|
| Wall-clock runtime  | The Modal CLI prints per-call timing; also grep `time` from stdout.            |
| Output resolution   | `ffprobe -v error -select_streams v:0 -show_entries stream=width,height …`     |
| Frame count         | `ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames …` |
| Visual quality      | Side-by-side playback — focus on face identity, clothing detail, hair motion, and camera-orbit smoothness. |

Acceptance bar for Lightning mode:
- Resolution and frame count must match base mode exactly.
- Wall-clock per call should drop by a factor of ~5–10× (rough — depends on
  GPU and VAE cost which is amortized differently).
- Visual quality should be obviously usable: identity preserved, no severe
  step-count artefacts (banding, flicker, "boiling" textures). Subtle loss of
  fine detail is expected and acceptable.

## 7. Risks and rollback

### 7.1. Risks

- **LoRA path typo.** Hard to detect from a unit test; `generate.py` will
  print an error and exit. Mitigation: verify the directory exists once after
  the first deploy by shelling into a Modal sandbox and listing
  `LIGHTNING_I2V_LORA_DIR`.
- **Image rebuild on deploy.** Editing `_download_weights()` is a source
  change, so Modal will rebuild the image and re-run the download. Expect a
  one-time slowdown of the first deploy after this change lands.
- **Volume bloat.** The Lightning repo is small enough that this is not a
  meaningful concern; the base I2V-A14B weights dwarf it.
- **CFG / scheduler mismatch.** If the Lightning model card recommends a
  specific CFG or scheduler that `generate.py` doesn't default to, video
  quality could be noticeably worse than expected. Mitigation: check the
  model card before the first smoke test; add per-mode CFG handling only if
  the smoke test shows visible artefacts.

### 7.2. Rollback

Because the change is gated entirely behind `--mode lightning` and the
default is `base`, rolling back is just "stop passing `--mode lightning`."
There is no schema migration, no on-disk format change, no API surface to
deprecate.

If we want to fully revert the code change, the diff is:

- Revert the two extra lines in `generate()`.
- Revert the new constants block.
- Revert the second `snapshot_download` line in `_download_weights()` (the
  cached Lightning weights in the volume can be left in place; they cost
  nothing once the code stops referencing them).
- Revert the `--mode` flag in `_build_parser()`.

## 8. Later optimizations

Listed in roughly increasing order of effort and risk; do **not** start any of
these before Lightning mode is shipped and stable.

1. **Collapse the GPU-specific Modal functions.** Today
   [wani2v.py:154-165](wani2v.py:154) defines one Modal function per GPU
   (`generate`, `generate_a100_80gb`, `generate_h200`, `generate_b200`)
   selected by a dict lookup. If we no longer need exact GPU pinning, this
   could become a single function with Modal's GPU fallback list. Saves a
   little boilerplate, no runtime impact.
2. **Long-lived Modal service.** The current invocation is one subprocess
   per CLI call, which reloads the full 14B model from disk into VRAM each
   time. Converting `generate` into a class-style Modal service that loads
   the model once per warm container and serves multiple calls would
   eliminate the largest fixed cost in steady state. This is a bigger
   refactor — needs the in-process inference path (no more subprocess).
3. **`scaledown_window` / deployed functions.** Only useful *after* the
   long-lived service exists. Without model reuse, keeping a container warm
   still pays the full reload cost per call, so warmth alone buys little.
4. **Multi-GPU FSDP / Ulysses.** Strictly slower-per-GPU-hour but
   faster-per-clip; only makes sense after Lightning mode, because Lightning
   already gives most of the speedup at a fraction of the engineering cost
   and complexity. Multi-GPU also changes the execution model (process
   group setup, NCCL, etc.) and increases the surface area for failure.

## 9. References

- Wan2.2 upstream `generate.py`:
  https://github.com/Wan-Video/Wan2.2/blob/main/generate.py
- Wan2.2-Lightning model card:
  https://huggingface.co/lightx2v/Wan2.2-Lightning
- Base I2V model card:
  https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B

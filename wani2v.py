#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Image-to-video CLI backed by Wan2.2-I2V-A14B on Modal."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

import modal

APP_NAME      = "wani2v"
MODEL_REPO    = "Wan-AI/Wan2.2-I2V-A14B"
WEIGHTS_ROOT  = "/weights"
WEIGHTS_DIR   = f"{WEIGHTS_ROOT}/Wan2.2-I2V-A14B"
WAN_REPO_DIR  = "/opt/Wan2.2"
WAN_GIT_URL   = "https://github.com/Wan-Video/Wan2.2.git"
NATIVE_FPS    = 16

ALLOWED_SIZES = ["832*480", "480*832", "1280*720", "720*1280"]


def _norm_size(s: str) -> str:
    """Accept WxH or W*H; return Wan2.2's canonical W*H. Unquoted '*' is a zsh glob trap."""
    return s.replace("x", "*").replace("X", "*")
ALLOWED_GPUS  = ["H100", "A100-80GB", "H200", "B200"]
ALLOWED_IMG_SUFFIXES = {".jpg", ".jpeg", ".png"}

app = modal.App(APP_NAME)
weights_vol = modal.Volume.from_name("wani2v-weights", create_if_missing=True)


def _download_weights() -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_REPO, local_dir=WEIGHTS_DIR)


# CUDA devel base — flash_attn (in Wan2.2's requirements.txt) needs nvcc to build.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "ffmpeg")
    .pip_install("huggingface_hub")
    .run_commands(
        f"git clone --depth 1 {WAN_GIT_URL} {WAN_REPO_DIR}",
        f"pip install -r {WAN_REPO_DIR}/requirements.txt",
    )
    .run_function(_download_weights, volumes={WEIGHTS_ROOT: weights_vol})
)


@app.function(
    image=image,
    gpu="H100",
    volumes={WEIGHTS_ROOT: weights_vol},
    timeout=60 * 60,
)
def generate(
    image_bytes: bytes,
    image_suffix: str,
    prompt: str,
    size: str,
    frames: int,
    seed: int | None,
) -> bytes:
    import subprocess as sp
    from pathlib import Path

    suffix = image_suffix if image_suffix.startswith(".") else f".{image_suffix}"
    in_path = Path("/tmp/input" + suffix)
    out_path = Path("/tmp/out.mp4")
    in_path.write_bytes(image_bytes)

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
    if seed is not None:
        cmd += ["--base_seed", str(seed)]

    print("running:", " ".join(cmd), flush=True)
    sp.run(cmd, cwd=WAN_REPO_DIR, check=True)
    return out_path.read_bytes()


def _round_up_to_4n_plus_1(n: int) -> int:
    if n < 1:
        return 1
    rem = (n - 1) % 4
    return n if rem == 0 else n + (4 - rem)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wani2v",
        description="Run Wan2.2-I2V-A14B image-to-video on Modal.",
    )
    img = p.add_argument("--image",  required=True,
                         help="path to input image (.jpg/.jpeg/.png)")
    p.add_argument("--prompt",  required=True, help="text prompt")
    p.add_argument("--size",    default="832*480", type=_norm_size,
                   choices=ALLOWED_SIZES,
                   help=("target output AREA, not exact dimensions: Wan2.2 sets "
                         "output aspect ratio from the input image and resizes "
                         "to match this pixel count. So 1280x720 and 720x1280 "
                         "are equivalent for a given image. Use 'x' as separator "
                         "— '*' is a zsh glob. (default: %(default)s)"))
    p.add_argument("--frames",  type=int, default=81,
                   help="frame count; must be 4n+1, rounded up if not. "
                        "(default: %(default)s ≈ 5s @ 16fps)")
    p.add_argument("--fps",     type=int, default=NATIVE_FPS,
                   help="playback fps; values other than the native 16 trigger a "
                        "local ffmpeg re-mux. (default: %(default)s)")
    p.add_argument("--seed",    type=int, default=-1,
                   help="random seed; -1 picks one randomly. (default: %(default)s)")
    p.add_argument("--gpu",     default="H100", choices=ALLOWED_GPUS,
                   help="Modal GPU type (all options have ≥80 GB VRAM). "
                        "(default: %(default)s)")
    p.add_argument("--out",     default="out.mp4",
                   help="local output path. (default: %(default)s)")

    try:
        from argcomplete.completers import FilesCompleter
        img.completer = FilesCompleter(["jpg", "jpeg", "png"])  # type: ignore[attr-defined]
    except ImportError:
        pass
    return p


def _validate(args: argparse.Namespace) -> None:
    img_path = pathlib.Path(args.image)
    if not img_path.is_file():
        sys.exit(f"error: --image not found: {args.image}")
    if img_path.suffix.lower() not in ALLOWED_IMG_SUFFIXES:
        sys.exit(
            f"error: --image must be one of {sorted(ALLOWED_IMG_SUFFIXES)}; "
            f"got {img_path.suffix}"
        )

    rounded = _round_up_to_4n_plus_1(args.frames)
    if rounded != args.frames:
        print(
            f"warning: --frames rounded {args.frames} → {rounded} (Wan2.2 needs 4n+1)",
            file=sys.stderr,
        )
        args.frames = rounded

    if args.fps != NATIVE_FPS and not shutil.which("ffmpeg"):
        sys.exit(f"error: --fps {args.fps} ≠ native {NATIVE_FPS} requires ffmpeg on PATH")


def main() -> None:
    parser = _build_parser()
    try:
        import argcomplete
        argcomplete.autocomplete(parser)
    except ImportError:
        pass
    args = parser.parse_args()
    _validate(args)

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

    out_path = pathlib.Path(args.out)
    if args.fps == NATIVE_FPS:
        out_path.write_bytes(video_bytes)
    else:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as src:
            src.write(video_bytes)
            src_path = src.name
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", src_path,
                 "-filter:v", f"fps={args.fps}", str(out_path)],
                check=True,
            )
        finally:
            pathlib.Path(src_path).unlink(missing_ok=True)

    print(f"wrote {out_path} ({len(video_bytes)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()

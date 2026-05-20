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
from typing import Any

import modal

APP_NAME      = "wani2v"
MODEL_REPO    = "Wan-AI/Wan2.2-I2V-A14B"
LIGHTNING_REPO = "lightx2v/Wan2.2-Lightning"
WEIGHTS_ROOT  = "/weights"
WEIGHTS_DIR   = f"{WEIGHTS_ROOT}/Wan2.2-I2V-A14B"
LIGHTNING_DIR = f"{WEIGHTS_ROOT}/Wan2.2-Lightning"
LIGHTNING_I2V_LORA_DIR = (
    f"{LIGHTNING_DIR}/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
)
WAN_REPO_DIR  = "/opt/Wan2.2"
LIGHTNING_REPO_DIR = "/opt/Wan2.2-Lightning"
WAN_GIT_URL   = "https://github.com/Wan-Video/Wan2.2.git"
LIGHTNING_GIT_URL = "https://github.com/ModelTC/Wan2.2-Lightning.git"
NATIVE_FPS    = 16

ALLOWED_SIZES = ["832*480", "480*832", "1280*720", "720*1280"]
ALLOWED_GPUS  = ["H100", "A100-80GB", "H200", "B200"]
ALLOWED_MODES = ["base", "lightning"]
ALLOWED_IMG_SUFFIXES = {".jpg", ".jpeg", ".png"}

TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu124"
TORCH_PACKAGES = [
    "torch==2.5.1",
    "torchvision==0.20.1",
    "torchaudio==2.5.1",
]
FLASH_ATTN_PACKAGE = "flash_attn==2.8.3"
WAN_REQUIREMENTS_NO_FLASH_ATTN = [
    "opencv-python>=4.9.0.80",
    "diffusers>=0.31.0",
    "transformers>=4.49.0,<=4.51.3",
    "tokenizers>=0.20.3",
    "accelerate>=1.1.1",
    "tqdm",
    "imageio[ffmpeg]",
    "easydict",
    "ftfy",
    "dashscope",
    "imageio-ffmpeg",
    "numpy>=1.23.5,<2",
    # Wan imports S2V/Animate modules unconditionally from wan/__init__.py,
    # even when the selected task is only i2v-A14B.
    "decord",
    "librosa",
    "peft",
    "regex",
    "safetensors",
]


def _norm_size(s: str) -> str:
    """Accept WxH or W*H; return Wan2.2's canonical W*H. Unquoted '*' is a zsh glob trap."""
    return s.replace("x", "*").replace("X", "*")


app = modal.App(APP_NAME)
weights_vol = modal.Volume.from_name("wani2v-weights", create_if_missing=True)


def _download_weights() -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_REPO, local_dir=WEIGHTS_DIR)
    snapshot_download(repo_id=LIGHTNING_REPO, local_dir=LIGHTNING_DIR)
    weights_vol.commit()


# CUDA devel base — flash_attn (in Wan2.2's requirements.txt) needs nvcc to build.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "ffmpeg", "build-essential")
    .pip_install(
        *TORCH_PACKAGES,
        index_url=TORCH_INDEX_URL,
    )
    .pip_install(
        "huggingface_hub",
        "ninja",
        "packaging",
        "wheel",
    )
    .run_commands(
        f"git clone --depth 1 {WAN_GIT_URL} {WAN_REPO_DIR}",
        f"git clone --depth 1 {LIGHTNING_GIT_URL} {LIGHTNING_REPO_DIR}",
    )
    .pip_install(*WAN_REQUIREMENTS_NO_FLASH_ATTN)
    .pip_install(
        FLASH_ATTN_PACKAGE,
        extra_options="--no-build-isolation",
        env={"CC": "gcc", "CXX": "g++", "MAX_JOBS": "4"},
    )
    .run_commands(
        "python -c 'import decord, librosa, peft, regex, safetensors; "
        "print(\"wan optional imports ok\")'"
    )
    .run_function(_download_weights, volumes={WEIGHTS_ROOT: weights_vol})
)


def _build_generate_command(
    *,
    mode: str,
    in_path: pathlib.Path,
    out_path: pathlib.Path,
    lightning_out_dir: pathlib.Path,
    size: str,
    frames: int,
    prompt: str,
    seed: int | None,
) -> tuple[list[str], str]:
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
    ]
    if mode == "base":
        cmd += ["--save_file", str(out_path)]
        cwd = WAN_REPO_DIR
    elif mode == "lightning":
        cmd += [
            "--save_dir", str(lightning_out_dir),
            "--lora_dir", LIGHTNING_I2V_LORA_DIR,
            "--sample_steps", "4",
            "--sample_solver", "euler",
        ]
        cwd = LIGHTNING_REPO_DIR
    else:
        raise ValueError(f"unsupported mode: {mode}")

    if seed is not None:
        cmd += ["--base_seed", str(seed)]

    return cmd, cwd


def _read_lightning_output(lightning_out_dir: pathlib.Path) -> bytes:
    videos = sorted(lightning_out_dir.glob("*.mp4"))
    if len(videos) != 1:
        raise RuntimeError(
            f"expected exactly one Lightning output mp4 in {lightning_out_dir}, "
            f"found {len(videos)}"
        )
    return videos[0].read_bytes()


def generate(
    image_bytes: bytes,
    image_suffix: str,
    prompt: str,
    size: str,
    frames: int,
    seed: int | None,
    mode: str,
) -> bytes:
    import subprocess as sp
    from pathlib import Path

    suffix = image_suffix if image_suffix.startswith(".") else f".{image_suffix}"
    in_path = Path("/tmp/input" + suffix)
    out_path = Path("/tmp/out.mp4")
    lightning_out_dir = Path("/tmp/lightning_out")
    in_path.write_bytes(image_bytes)

    if mode == "lightning":
        shutil.rmtree(lightning_out_dir, ignore_errors=True)
        lightning_out_dir.mkdir(parents=True, exist_ok=True)

    cmd, cwd = _build_generate_command(
        mode=mode,
        in_path=in_path,
        out_path=out_path,
        lightning_out_dir=lightning_out_dir,
        size=size,
        frames=frames,
        prompt=prompt,
        seed=seed,
    )

    print("running:", " ".join(cmd), flush=True)
    sp.run(cmd, cwd=cwd, check=True)
    if mode == "lightning":
        return _read_lightning_output(lightning_out_dir)
    return out_path.read_bytes()


_raw_generate = generate


def _register_generate_function(gpu: str, name: str) -> Any:
    return app.function(
        image=image,
        gpu=gpu,
        volumes={WEIGHTS_ROOT: weights_vol},
        timeout=60 * 60,
        name=name,
    )(_raw_generate)


generate = _register_generate_function("H100", "generate")
generate_a100_80gb = _register_generate_function("A100-80GB", "generate_a100_80gb")
generate_h200 = _register_generate_function("H200", "generate_h200")
generate_b200 = _register_generate_function("B200", "generate_b200")


GPU_GENERATE_FUNCTIONS: dict[str, Any] = {
    "H100": generate,
    "A100-80GB": generate_a100_80gb,
    "H200": generate_h200,
    "B200": generate_b200,
}


def _generate_function_for_gpu(gpu: str) -> Any:
    try:
        return GPU_GENERATE_FUNCTIONS[gpu]
    except KeyError as exc:
        raise ValueError(f"unsupported GPU: {gpu}") from exc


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
    p.add_argument("--mode",    default="base", choices=ALLOWED_MODES,
                   help="generation mode: base uses upstream defaults; lightning "
                        "uses the 4-step LightX2V LoRA. (default: %(default)s)")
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

    if args.frames < 1:
        sys.exit("error: --frames must be positive")
    rounded = _round_up_to_4n_plus_1(args.frames)
    if rounded != args.frames:
        print(
            f"warning: --frames rounded {args.frames} → {rounded} (Wan2.2 needs 4n+1)",
            file=sys.stderr,
        )
        args.frames = rounded

    if args.fps < 1:
        sys.exit("error: --fps must be positive")
    if args.fps != NATIVE_FPS and not shutil.which("ffmpeg"):
        sys.exit(f"error: --fps {args.fps} ≠ native {NATIVE_FPS} requires ffmpeg on PATH")

    out_parent = pathlib.Path(args.out).parent
    if out_parent != pathlib.Path("."):
        try:
            out_parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            sys.exit(f"error: cannot create --out directory {out_parent}: {exc}")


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

    print(
        f"starting Modal run on {args.gpu} in {args.mode} mode; "
        "output will stream below...",
        flush=True,
    )
    with modal.enable_output():
        with app.run():
            fn = _generate_function_for_gpu(args.gpu)
            video_bytes = fn.remote(
                image_bytes=img_bytes,
                image_suffix=img_path.suffix or ".jpg",
                prompt=args.prompt,
                size=args.size,
                frames=args.frames,
                seed=None if args.seed < 0 else args.seed,
                mode=args.mode,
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

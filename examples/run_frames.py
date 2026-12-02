"""Fly TinyRealm-45M for N frames with ONNX Runtime and save each frame as a PNG.

    pip install onnxruntime numpy pillow huggingface_hub
    python run_frames.py --world 1 --frames 64 --out frames/

By default the model and the world's starting memory are downloaded from Hugging Face
(udgamlabs/TinyRealm-45M). Pass --local DIR to read them from a folder instead.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)  # hide constant-folding notes about fp16 nodes
from PIL import Image

REPO = "udgamlabs/TinyRealm-45M"
MODEL_FILE = "pocketworld_s1_4worlds_256_fp16.onnx"
WORLDS = ["Red-Rock Canyon", "Neon Skyway", "Aurora Fjord", "Volcanic Trench"]
KV_SHAPE = (12, 1, 8, 1040, 64)  # layers, batch, heads, 16 frames x 65 tokens, head dim


def fetch(name: str, local: str | None) -> str:
    if local:
        return str(Path(local) / name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, name)


def action_at(i: int, mode: str) -> list[float]:
    """[steer, pitch, throttle, boost, strafe]. Throttle stays 0.85, as in training and the web player."""
    if mode == "straight":
        return [0.0, 0.0, 0.85, 0.0, 0.0]
    # "weave": the web player's auto-steer pattern (gentle S-curves, a short boost every 60 frames)
    return [math.sin(i * 0.18) * 0.38, -math.sin(i * 0.15) * 0.18, 0.85, 1.0 if i % 60 >= 50 else 0.0, 0.0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", type=int, default=1, choices=range(4), help="0 Canyon, 1 Neon, 2 Fjord, 3 Volcanic")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--steer", choices=["weave", "straight"], default="weave")
    p.add_argument("--seed", type=int, default=0, help="random seed for the per-frame noise")
    p.add_argument("--out", default="frames")
    p.add_argument("--local", default=None, help="folder that already holds the model and seed files")
    a = p.parse_args()

    sess = ort.InferenceSession(fetch(MODEL_FILE, a.local), providers=ort.get_available_providers())
    kv = np.fromfile(fetch(f"seed_s1_b{a.world}_kv.f16", a.local), dtype=np.float16)
    half = kv.size // 2
    k = kv[:half].reshape(KV_SHAPE)  # keys first,
    v = kv[half:].reshape(KV_SHAPE)  # then values

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{WORLDS[a.world]}: {a.frames} frames on {sess.get_providers()[0]}")
    for i in range(a.frames):
        rgb, k, v = sess.run(None, {
            "noise": rng.standard_normal((1, 32, 16, 16)).astype(np.float16),
            "action": np.array([action_at(i, a.steer)], dtype=np.float16),
            "k_cache": k,
            "v_cache": v,
        })
        img = rgb[0].astype(np.float32).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)  # 3x256x256 -> 256x256x3
        Image.fromarray(img).save(out / f"frame_{i:04d}.png")
    print(f"saved {a.frames} PNGs to {out}/")


if __name__ == "__main__":
    main()

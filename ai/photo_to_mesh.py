"""One photo to a coloured 3D mesh with TripoSR. Runs in ai/env, works offline.

photo_to_mesh.py photo.jpg out.ply [--cutout cutout.png]
"""
import argparse
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
os.environ["U2NET_HOME"] = str(MODELS / "rembg")
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [str(HERE), str(HERE / "TripoSR")]

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
import torch


def cut_out(path):
    """RGBA picture of the subject alone."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    im.thumbnail((1600, 1600))
    if (np.asarray(im)[..., 3] < 128).mean() < 0.02:
        import rembg
        im = rembg.remove(im, session=rembg.new_session("u2net", providers=["CPUExecutionProvider"]))
    a = np.array(im)
    lab, n = ndimage.label(a[..., 3] > 128)
    if n:                            # only the subject, not leftovers of the background
        size = np.bincount(lab.ravel())[1:]
        near = ndimage.binary_dilation(np.isin(lab, np.flatnonzero(size > size.max() * 0.05) + 1), iterations=2)
        a[..., 3][~near] = 0
    if (a[..., 3] > 128).mean() < 0.01:
        sys.exit("NOSUBJECT")
    return Image.fromarray(a)


def frame(im, ratio=0.85):
    """Subject centred on a grey square, the way the model was trained."""
    a = np.asarray(im, np.float32) / 255
    ys, xs = np.nonzero(a[..., 3] > 0.5)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape[:2]
    n = int(max(h, w) / ratio)
    out = np.full((n, n, 3), 0.5, np.float32)
    y, x = (n - h) // 2, (n - w) // 2
    out[y:y + h, x:x + w] = a[..., :3] * a[..., 3:] + 0.5 * (1 - a[..., 3:])
    return Image.fromarray((out * 255).astype(np.uint8))


def load_model():
    import tsr.models.tokenizers.image as tok
    tok.hf_hub_download = lambda **k: str(MODELS / "triposr" / "dino_config.json")
    from omegaconf import OmegaConf
    from tsr.system import TSR
    cfg = OmegaConf.load(MODELS / "triposr" / "config.yaml")
    OmegaConf.resolve(cfg)
    m = TSR(cfg)
    # weights_only: never run code hidden in a downloaded checkpoint
    m.load_state_dict(torch.load(MODELS / "triposr" / "model.ckpt", map_location="cpu", weights_only=True))
    return m.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("photo")
    p.add_argument("out")
    p.add_argument("--cutout")
    p.add_argument("--resolution", type=int, default=192)
    a = p.parse_args()
    t = time.time()
    im = cut_out(a.photo)
    if a.cutout:
        im.save(a.cutout)
    print(f"cut out {time.time() - t:.1f}s", flush=True)
    model = load_model()
    print(f"loaded {time.time() - t:.1f}s", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    while True:
        try:
            model.to(dev)
            model.renderer.set_chunk_size(8192)
            with torch.no_grad():
                codes = model([frame(im)], device=dev)
                mesh = model.extract_mesh(codes, True, resolution=a.resolution)[0]
            break
        except torch.cuda.OutOfMemoryError:
            print("graphics card is out of memory, using the processor", flush=True)
            torch.cuda.empty_cache()
            dev = "cpu"
    if not len(mesh.faces):
        sys.exit("NOSUBJECT")
    mesh.export(a.out)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0
    print(f"done {time.time() - t:.1f}s on {dev}, {len(mesh.faces)} faces, {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()

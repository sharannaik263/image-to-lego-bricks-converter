"""Downloads the photo model into this folder: its own Python, PyTorch, the TripoSR code
and the model files. Safe to run again: finished parts are skipped. Windows only.

    .venv\\Scripts\\python.exe ai\\install.py
"""
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
PY = HERE / "env" / "Scripts" / "python.exe"
CODE = "107cefdc244c39106fa830359024f6a2f1c78871"
WEIGHTS = "5b521936b01fbe1890f6f9baed0254ab6351c04a"
DINO = "f205d5d8e640a89a2b8ef0369670dfc37cc07fc2"
HF = "https://huggingface.co"
FILES = [   # where it goes, where it comes from, SHA-256
    ("models/triposr/config.yaml", f"{HF}/stabilityai/TripoSR/resolve/{WEIGHTS}/config.yaml",
     "74ca708ce086bf68e97709ea6b3d91f14717921c04691e84043f0eb8fcc68e62"),
    ("models/triposr/dino_config.json", f"{HF}/facebook/dino-vitb16/resolve/{DINO}/config.json",
     "b87c0270b97db085fd82cf114a761fd0f62ae7914fbd407c752a2260646b689c"),
    ("models/rembg/u2net.onnx", "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
     "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"),
    ("models/triposr/model.ckpt", f"{HF}/stabilityai/TripoSR/resolve/{WEIGHTS}/model.ckpt",
     "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"),
]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(target, url, digest):
    """Download one file, carrying on from where an earlier try stopped."""
    if target.is_file() and sha(target) == digest:
        print(f"  {target.name}: already here")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                have = 0
            total = have + int(r.headers.get("Content-Length") or 0)
            shown = -1
            with open(part, "ab" if have else "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
                    have += len(block)
                    pct = have * 100 // total if total else 0
                    if pct // 5 != shown:
                        shown = pct // 5
                        print(f"  {target.name}: {pct}% of {total / 1e6:.1f} MB", flush=True)
    except urllib.error.HTTPError as e:
        if e.code != 416:        # 416: the whole file was already there
            raise
    if sha(part) != digest:
        part.unlink()
        sys.exit(f"{target.name} did not arrive intact. Run this again.")
    part.replace(target)


def code():
    tsr = HERE / "TripoSR" / "tsr"
    if tsr.is_dir():
        print("  already here")
        return
    with urllib.request.urlopen(f"https://codeload.github.com/VAST-AI-Research/TripoSR/zip/{CODE}", timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    tmp = HERE / "TripoSR.part"
    shutil.rmtree(tmp, ignore_errors=True)
    z.extractall(tmp)
    (tmp / f"TripoSR-{CODE}").replace(HERE / "TripoSR")
    tmp.rmdir()


def uv(*args):
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(HERE / "python"))
    subprocess.run([sys.executable, "-m", "uv", *map(str, args)], check=True, env=env)


def main():
    if sys.platform != "win32":
        sys.exit("The photo model is only set up for Windows. 3D files and flat figures work without it.")
    if not PY.is_file() and shutil.disk_usage(HERE).free < 9e9:
        sys.exit("Not enough free space: about 9 GB is needed.")
    print("1/4 Python 3.11")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    if not PY.is_file():
        uv("python", "install", "3.11", "--no-bin", "--no-registry")
        uv("venv", HERE / "env", "--python", "3.11", "--managed-python")
    print("2/4 PyTorch and the other packages")
    uv("pip", "install", "--python", PY, "-r", HERE / "requirements.txt")
    print("3/4 TripoSR code")
    code()
    print("4/4 Model files")
    for name, url, digest in FILES:
        fetch(HERE / name, url, digest)
    subprocess.run([str(PY), "-c", "import torch, rembg; g = torch.cuda.is_available(); print('Ready. It will use the',"
                    " 'graphics card.' if g else 'processor, which is slow: no suitable NVIDIA card was found.')"], check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"A step failed: {e}")
    except OSError as e:
        sys.exit(f"Download or disk problem: {e}\nRun this again to carry on.")

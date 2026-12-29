"""Download the three pretrained models. All are free and need no account or key."""
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

FOLDER = Path("models")
GGUF = {  # open-weight models published on Docker Hub: file name -> (repository, tag)
    "embeddinggemma.gguf": ("ai/embeddinggemma", "latest"),
    "qwen3-4b-instruct.gguf": ("ai/qwen3", "4b-instruct-2507-q4_K_M"),
}
BERT = "https://s3.amazonaws.com/models.huggingface.co/bert/"


def fetch(url, path, headers=None):
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(path)


def fetch_gguf(repository, tag, path):
    auth = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repository}:pull"
    headers = {"Authorization": "Bearer " + json.load(urllib.request.urlopen(auth))["token"],
               "Accept": "application/vnd.oci.image.manifest.v1+json"}
    base = f"https://registry-1.docker.io/v2/{repository}"
    manifest = json.load(urllib.request.urlopen(urllib.request.Request(f"{base}/manifests/{tag}", headers=headers)))
    weights = max(manifest["layers"], key=lambda layer: layer["size"])
    fetch(f"{base}/blobs/{weights['digest']}", path, headers)


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for name, (repository, tag) in GGUF.items():
        if not (FOLDER / name).exists():
            print("downloading", name, flush=True)
            fetch_gguf(repository, tag, FOLDER / name)
    bert = FOLDER / "bert-base-cased"
    if not (bert / "vocab.txt").exists():
        print("downloading bert-base-cased", flush=True)
        bert.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bert.tar.gz"
            fetch(BERT + "bert-base-cased.tar.gz", archive)
            with tarfile.open(archive) as tar:
                tar.extractall(bert, filter="data")
        fetch(BERT + "bert-base-cased-vocab.txt", bert / "vocab.txt")

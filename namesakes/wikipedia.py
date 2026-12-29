"""Step 1. Stream English Wikipedia and keep short biographies of people who have died.

Source: the 2023-06-01 dump prepared by TensorFlow Datasets (text is CC BY-SA).
Only people with a birth and a death year in the first lines are kept, so the
dataset contains no living people. Nothing but the matching articles hits the disk.
"""
import argparse
import gzip
import json
import re
import struct
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BASE = "https://storage.googleapis.com/tfds-data/datasets/wikipedia/20230601.en/1.0.0"
SHARDS = 256
LIFESPAN = re.compile(r"\([^()]{0,160}?\b(1[0-9]{3}|20[0-2][0-9])\b[^()]{0,60}?[–—-][^()]{0,60}?\b(1[0-9]{3}|20[0-2][0-9])\b[^()]{0,60}?\)")
NAME = re.compile(r"^[A-Z][\w.'’-]+(?: [A-Z][\w.'’-]*){1,3}$")


def varint(buf, i):
    shift = value = 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, i
        shift += 7


def fields(buf):
    """Yield (field number, bytes) for the length-delimited fields of a protobuf message."""
    i = 0
    while i < len(buf):
        tag, i = varint(buf, i)
        if tag & 7 != 2:
            raise ValueError("unexpected wire type")
        size, i = varint(buf, i)
        yield tag >> 3, buf[i:i + size]
        i += size


def parse_example(buf):
    """Decode a tf.train.Example that holds only byte strings."""
    out = {}
    for _, features in fields(buf):
        for _, entry in fields(features):
            pair = dict(fields(entry))
            byte_list = dict(fields(pair[2]))[1]
            out[pair[1].decode()] = dict(fields(byte_list))[1].decode("utf-8", "replace")
    return out


def read_exact(stream, n):
    chunks = []
    while n:
        chunk = stream.read(n)
        if not chunk:
            break
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def records(stream):
    while len(head := read_exact(stream, 12)) == 12:
        size = struct.unpack("<Q", head[:8])[0]
        yield read_exact(stream, size)
        read_exact(stream, 4)


def base_name(title):
    return re.sub(r"\s*\([^)]*\)$", "", title).strip()


def biography(article):
    title, text = article["title"], article["text"]
    name = base_name(title)
    if not NAME.match(name) or name.startswith(("List of", "The ")):
        return None
    span = LIFESPAN.search(text[:400])
    if not span or span.start() > 90 or "\n" in text[:span.end()]:
        return None
    born, died = int(span[1]), int(span[2])
    if not 15 <= died - born <= 110:
        return None
    if name.split()[-1] not in text[:span.start()]:
        return None
    return {"name": name, "title": title, "born": born, "died": died, "text": text[:12000]}


def scan(args):
    shard, out = args
    path = out / f"{shard:05d}.jsonl.gz"
    if path.exists():
        return shard, None
    tmp = path.with_suffix(".tmp")
    url = f"{BASE}/wikipedia-train.tfrecord-{shard:05d}-of-{SHARDS:05d}"
    kept = 0
    with urllib.request.urlopen(url, timeout=120) as stream, gzip.open(tmp, "wt") as f:
        for record in records(stream):
            bio = biography(parse_example(record))
            if bio:
                f.write(json.dumps(bio, ensure_ascii=False) + "\n")
                kept += 1
    tmp.rename(path)
    return shard, kept


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/biographies"))
    p.add_argument("--shards", type=int, default=SHARDS)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for shard, kept in pool.map(scan, [(s, a.out) for s in range(a.shards)]):
            print(shard, kept, flush=True)

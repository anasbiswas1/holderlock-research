"""Content-addressed cache. Keys include the model revision, the prompt hash, the configuration hash and the state
hash, so a changed prompt or state is never served an old answer. Stored outside the repository (config.CACHE_DIR)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class Cache:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.mem: dict = {}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.mem[d["k"]] = d["v"]

    def get(self, k: str):
        return self.mem.get(k)

    def put(self, k: str, v) -> None:
        if k in self.mem:
            return
        self.mem[k] = v
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps({"k": k, "v": v}) + "\n")

    def __len__(self) -> int:
        return len(self.mem)

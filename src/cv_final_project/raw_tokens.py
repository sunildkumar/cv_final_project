"""Single-clip forecasting on frozen, position-aware encoder tokens."""

from collections import Counter
from functools import lru_cache
import hashlib
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

HORIZON = 64


class Block(nn.Module):
    """Pre-normalized self-attention and GELU feed-forward residuals."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, x):
        z = self.norm(x)
        x = x + self.drop(self.attention(z, z, z, need_weights=False)[0])
        return x + self.ff(x)


class TokenHead(nn.Module):
    def __init__(self, auxiliary=False, width=1024, heads=16, dropout=.1, depth=2, outputs=1):
        super().__init__()
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.cls, std=.02)
        self.blocks = nn.Sequential(*(Block(width, heads, dropout) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, outputs)
        # Construct last so adding the auxiliary task never changes shared initialization.
        self.delta = nn.Linear(width, width) if auxiliary else None

    def forward(self, x):
        sequence = torch.cat((self.cls.expand(len(x), -1, -1), x), dim=1)
        z = self.norm(self.blocks(sequence))
        logits = self.classifier(z[:, 0]).squeeze(-1)
        future = None if self.delta is None else x + self.delta(z[:, 1:])
        return logits, future

    def probe(self):
        return self.blocks[0]


class PooledHead(nn.Module):
    def __init__(self, width=1024, hidden=4528, dropout=.1, depth=2):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.extend((nn.Linear(width if i == 0 else hidden, hidden), nn.GELU(), nn.Dropout(dropout)))
        self.layers = nn.Sequential(*layers, nn.Linear(hidden, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1), None

    def probe(self):
        return self.layers[0]


def shared_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith("delta."):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def examples(rows, horizon=HORIZON):
    """One record per active clip. Classification and auxiliary masks are explicit."""
    if horizon not in (16, 32, 64, 96):
        raise ValueError("unsupported horizon")
    offset = horizon // 16
    result = []
    for row in rows:
        n, onset = row["frames"], row["onset_frame"]
        for i, f in enumerate(range(15, n - 1, 16)):
            valid = f + horizon < n
            result.append(dict(episode_id=row["episode_id"], cutoff_frame=f, index=i,
                               label=int(onset is not None and f + horizon >= onset),
                               before=onset is None or f < onset, valid=valid,
                               offset=offset, pair=valid and i + offset < n // 16))
    return result


def weights(records):
    """Unit mean over observed clips. Equal class mass, equal episodes within class."""
    counts = Counter((r["label"], r["episode_id"]) for r in records if r["valid"])
    episodes = Counter(label for label, _ in counts)
    if set(episodes) != {0, 1}:
        raise ValueError("both classes required")
    n = sum(counts.values())
    return np.asarray([n / (2 * episodes[r["label"]] * counts[r["label"], r["episode_id"]])
                       if r["valid"] else 0. for r in records], dtype=np.float32)


@lru_cache(maxsize=128)
def mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def release_pages(path):
    """Best-effort Linux hint for disposable local pages, preserving the shared base cache."""
    if hasattr(os, "posix_fadvise"):
        with open(path, "rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


class Clips(Dataset):
    def __init__(self, rows, records, arm, shape, means=None):
        self.rows = {row["episode_id"]: row for row in rows}
        self.records, self.arm = records, arm
        self.weights = weights(records)
        self.means = {}
        for episode in sorted({r["episode_id"] for r in records}):
            row = self.rows[episode]
            if means is not None:
                value = means[episode]
                if (arm != "pooled" or value.shape != (row["frames"] // 16, shape[1])
                        or value.dtype != np.float32 or not np.isfinite(value).all()):
                    raise ValueError(f"invalid staged means for {episode}")
                self.means[episode] = value
                continue
            array = mapped(row["path"])
            if array.shape != (row["frames"] // 16, *shape) or array.dtype != np.float16:
                raise ValueError(f"invalid raw token cache for {episode}")
            if arm == "pooled":
                self.means[episode] = array.mean(axis=1, dtype=np.float32)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        e, i = r["episode_id"], r["index"]
        row = self.rows[e]
        local = row.get("local_extra", False) and self.arm != "pooled"
        if local:
            array = np.load(row["path"], mmap_mode="r", allow_pickle=False)
        else:
            array = self.means[e] if self.arm == "pooled" else mapped(row["path"])
        item = dict(index=index, x=torch.from_numpy(array[i].copy()), label=float(r["label"]),
                    weight=self.weights[index], pair=r["pair"])
        if self.arm == "aux":
            item["future"] = torch.from_numpy(array[i + r["offset"] if r["pair"] else i].copy())
        if local:
            del array
            release_pages(row["path"])
        return item

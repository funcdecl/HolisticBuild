"""RPLAN preprocessing and shared model input representation."""
from pathlib import Path
import random
import numpy as np

from PIL import Image
from scipy import ndimage as ndi
import torch
from torch.utils.data import Dataset

from .plan import (CANVAS, N, O, line, opening, partition, conditions,
                   read_json, save_json, supports, topology)


def wall_spans(ids, room):
    """Maximal axis-aligned exterior runs for an instance."""
    runs = []
    for axis in (0, 1):
        for sign in (-1, 1):
            outside = np.roll(ids, -sign, axis=axis) == 0
            touch = (ids == room) & outside
            if axis == 1:
                touch = touch.T
            for row in np.where(touch.any(1))[0]:
                cols = np.flatnonzero(touch[row])
                for seq in np.split(cols, np.where(np.diff(cols) > 1)[0]+1):
                    if len(seq) >= 10:
                        runs.append((axis, row, int(seq[0]), int(seq[-1]), sign))
    return sorted(runs, key=lambda r: r[3]-r[2], reverse=True)


def augment_stair(ids, types, rng):
    candidates = []
    for i, kind in enumerate(types, 1):
        if kind not in (1, 4):
            continue
        for axis, row, start, end, sign in wall_spans(ids, i):
            for width, depth in [(32, 42), (42, 32), (24, 32)]:
                for a in range(start, end - width + 2, 8):
                    b = row - sign * (depth - 1)
                    if b < 0 or b >= 256:
                        continue
                    idx = (slice(min(b, row), max(b, row)+1), slice(a, a+width))
                    idx = idx[::-1] if axis else idx
                    if np.all(ids[idx] == i) and (ids == i).sum() > width * depth * 1.6:
                        candidates.append(idx)
    if not candidates or len(types) >= N:
        raise ValueError("no free exterior stair rectangle or slot")
    ids = np.where(ids, ids+1, 0).astype(np.uint8)
    ids[rng.choice(candidates)] = 1
    return ids, [6, *types]


# Minimum, maximum, wall limit, allowed fractions of the contacting edge (Table 3).
POLICY = {1: (0, 4, 2, [.37, .60]), 4: (0, 4, 2, [.37]),
          2: (1, 2, 2, [.37]), 3: (0, 1, 1, [.23]),
          5: (1, 1, 1, [.60]), 6: (0, 2, 2, [.37])}


def augment_windows(ids, types, door, rng):
    inside = (ids > 0).astype(np.uint8)
    ops = [opening(door, inside, "door")]
    taken = line(door, 7)
    for i, kind in enumerate(types, 1):
        low, high, cap, sizes = POLICY[kind]
        count = rng.randint(low, high)
        runs = wall_spans(ids, i)
        if kind == 5:
            runs = runs[:1]
        else:
            rng.shuffle(runs)
        added = 0
        for axis, row, start, end, _ in runs:
            if added == count:
                break
            n = min(cap, count - added, max(1, (end - start) // 22))
            for j in range(n):
                center = start + (j + .5) * (end - start) / n
                radius = min((end-start) * rng.choice(sizes) / 2, (end-start) * .42 / n)
                seg = np.array([[center-radius, row], [center+radius, row]])
                if axis:
                    seg = seg[:, ::-1]
                if np.any(line(seg) & taken):
                    continue
                taken |= line(seg, 5)
                ops.append(opening(seg, inside))
                added += 1
        if added < low:
            raise ValueError(f"room {i} lacks exterior window space")
    if len(ops) > O:
        raise ValueError("opening capacity exceeded")
    return ops


def rplan(path, multi, rng):
    # Raw RPLAN PNG, read without alpha compositing or channel conversion.
    raw = np.asarray(Image.open(path))
    if raw.shape != (256, 256, 4):
        raise ValueError("expected a raw 256x256 RGBA plan")
    outline, category, instance, alpha = raw.transpose(2, 0, 1)
    inside = (alpha > 0) | (outline > 0)
    y, x = np.where(outline == 255)
    if not len(x):
        raise ValueError("missing exterior door")
    if np.ptp(x) >= np.ptp(y):
        door = [[x.min(), y.mean()], [x.max(), y.mean()]]
    else:
        door = [[x.mean(), y.min()], [x.mean(), y.max()]]
    types, seeds = [], np.zeros(CANVAS, np.uint8)
    for kind, cats in [(1, [0, 4, 10, 11, 12]), (2, [2]), (3, [3]), (4, [1, 5, 6, 7, 8]), (5, [9])]:
        selected = inside & np.isin(category, cats)
        groups = [selected] if kind == 1 else [selected & (instance == j) for j in np.unique(instance[selected])]
        for region in groups:
            if region.sum() >= 40:
                types.append(kind)
                seeds[region] = len(types)
    if not types or len(types) > N:
        raise ValueError("room capacity or empty plan")
    ids = partition(seeds, inside)
    if multi:
        ids, types = augment_stair(ids, types, rng)
    ops = augment_windows(ids, types, door, rng)
    return ids, types, ops


def prepare(src, dst, multi=False, seed=42, holdout=3000):
    paths = sorted(Path(src).rglob("*.png"))
    if len(paths) <= 2 * holdout:
        raise ValueError("Need more images than both holdouts. Set --holdout for a smaller corpus.")
    random.Random(seed).shuffle(paths)
    dst = Path(dst)
    dst.mkdir(exist_ok=True, parents=True)
    split = {"train": [], "val": [], "test": [], "excluded": []}
    for i, file in enumerate(paths):
        try:
            ids, types, ops = rplan(file, multi, random.Random(seed + i))
        except ValueError as exc:
            split["excluded"].append([file.relative_to(src).as_posix(), str(exc)])
            continue
        if len(split["val"]) < holdout:
            subset = "val"
        elif len(split["test"]) < holdout:
            subset = "test"
        else:
            subset = "train"
        name = f"{i:06d}.npz"
        np.savez_compressed(dst / name, ids=ids, types=types)
        split[subset].append(dict(file=name, source=file.relative_to(src).as_posix(), openings=ops))
    save_json(dst / "splits.json", dict(multi=multi, seed=seed, **split))
    if not split["train"]:
        raise ValueError("No eligible training examples after holdouts. Inspect splits.json.")


def observed(inside, ops):
    feat = np.zeros((O, 10), np.float32)
    for i, op in enumerate(ops):
        a, b = np.array(op["segment"]) / 255
        feat[i] = [*((a+b)/2), *a, *b, *op["inward"], np.linalg.norm(b-a), float(op["kind"] == "door")]
    return dict(I=conditions(inside, ops), P=feat, valid=np.arange(O) < len(ops))


def targets(ids, types, ops):
    data = observed((ids > 0).astype(np.uint8), ops)
    rr, incidence = topology(ids, ops)
    owners = np.where(data["valid"], 2 + incidence.argmax(1), 0)
    rooms = (ids[None] == np.arange(1, N+1)[:, None, None])
    data.update(T=np.pad(np.asarray(types, np.int64), (0, N-len(types))),
                A=np.r_[rr[np.triu_indices(N, 1)], owners], support=supports(ops),
                incidence=incidence, masks=rooms, Z=(ids == 1)[None] if types[0] == 6
                else np.zeros((1, *CANVAS), bool))
    return data


class Plans(Dataset):
    def __init__(self, root, split="train"):
        self.root = Path(root)
        manifest = read_json(self.root / "splits.json")
        self.rows, self.multi = manifest[split], manifest["multi"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with np.load(self.root / row["file"]) as sample:
            return targets(sample["ids"], sample["types"].tolist(), row["openings"])


def channels(x):
    return torch.nn.functional.pad(x.float(), (0, 0, 0, 0, 0, 4-x.shape[-3]))


def visual(batch, key):
    if key in "IZX":
        return channels(batch[key])
    masks = batch["masks"].float()
    if key == "S":
        small = torch.nn.functional.avg_pool2d(masks, 16)
        return channels(torch.nn.functional.interpolate(small, scale_factor=16)[:, :, None])
    r = torch.linspace(0, 1, 256, device=masks.device)
    if key == "C":
        from .model import centers
        xy = centers(masks)
        dx = r - xy[:, :, 0, None]
        dy = r - xy[:, :, 1, None]
        masks = ((dx[:, :, None, :]**2 + dy[..., None]**2) <= (8/255)**2).float()
        masks *= (batch["T"] != 0)[..., None, None]
    return torch.stack([masks, masks*r, masks*r[:, None], masks*batch["T"][..., None, None]/6], 2)

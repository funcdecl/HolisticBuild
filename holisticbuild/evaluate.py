"""Per-floor opening metrics (equations 3-6) and supplementary comparisons."""
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .plan import N, TYPES, read_json, supports, walls


def opening_types(floor):
    owners = floor.get("predicted_opening_room_ids", floor["opening_room_ids"])
    return np.array([floor["rooms"][k-1]["type"] for k in owners])


def matched(ref, pred, ref_ids, pred_ids):
    def attributes(floor, ids):
        masks = ids[None] == np.arange(1, N+1)[:, None, None]
        types = [TYPES.index(room["type"]) for room in floor["rooms"]]
        t = np.eye(len(TYPES))[np.pad(types, (0, N-len(types)))]
        a = np.array(floor.get("predicted_adjacency", floor["adjacency"]))
        return masks, t, np.pad(a, (0, N-len(types)))
    r, rt, ra = attributes(ref, ref_ids)
    p, pt, pa = attributes(pred, pred_ids)
    overlap = r.reshape(N, -1).astype(float) @ p.reshape(N, -1).T
    _, idx = linear_sum_assignment(-overlap)
    area = lambda x: x.mean((1, 2))
    return dict(type_onehot_mse=float(np.mean((rt-pt[idx])**2)),
                fractional_area_mse=float(np.mean((area(r)-area(p)[idx])**2)),
                adjacency_mse=float(np.mean((ra-pa[np.ix_(idx, idx)])**2)))


def compare(ref_dir, pred_dir):
    ref = read_json(ref_dir / "building.json")
    pred = read_json(pred_dir / "building.json")
    if ref["id"] != pred["id"] or len(ref["floors"]) != len(pred["floors"]):
        raise ValueError("Building or floor mismatch")
    for r, p in zip(ref["floors"], pred["floors"]):
        if r["openings"] != p["openings"] or r["polygon"] != p["polygon"]:
            raise ValueError("Evaluation requires identical facade conditions in the same order")
        name = r["directory"]
        gt = np.array(Image.open(ref_dir / name / "instances.png"))
        sample = np.array(Image.open(pred_dir / name / "instances.png"))
        k = len(r["openings"])
        row = dict(building=ref["id"], floor=name, openings=k, **matched(r, p, gt, sample))
        if k:
            hit = (supports(r["openings"])[:k] * walls(sample)).any((1, 2))
            row["OOR"] = float(hit.mean())
            row["OTE"] = float((opening_types(p) != opening_types(r)).mean())
        yield row


def distribution(pairs):
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    if len(pairs) < 2:
        raise ValueError("Distribution metrics require at least two plans")
    fid = FrechetInceptionDistance()
    kid = KernelInceptionDistance(subset_size=min(1000, len(pairs)))
    for pair in pairs:
        for index, file in enumerate(pair):
            tensor = torch.from_numpy(np.array(Image.open(file).convert("RGB"))).permute(2, 0, 1)[None]
            fid.update(tensor, real=index == 0)
            kid.update(tensor, real=index == 0)
    return dict(FID=float(fid.compute()), KID=float(kid.compute()[0]))


def evaluate(dataset, predictions, include_distribution):
    rows, pairs = [], []
    for entry in read_json(dataset / "index.json"):
        src, dst = dataset / entry["id"], predictions / entry["id"]
        for row in compare(src, dst):
            rows.append(row)
            pairs.append(tuple(p / row["floor"] / "layout.png" for p in (src, dst)))
    metrics = {}
    for key in ("OOR", "OTE", "type_onehot_mse", "fractional_area_mse", "adjacency_mse"):
        values = [r[key] for r in rows if key in r]
        metrics[key] = float(np.mean(values)) if values else None
    if include_distribution:
        metrics.update(distribution(pairs))
    return dict(means=metrics, floors=rows)

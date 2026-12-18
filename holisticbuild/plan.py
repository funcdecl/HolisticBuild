"""Shared coordinate system, raster operations and layout targets."""
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SIZE, N, O = 256, 8, 20
TYPES = ("pad", "living", "kitchen", "bathroom", "bedroom", "balcony", "stair")
COLORS = np.array([[255, 255, 255], [244, 242, 229], [234, 216, 214],
                   [205, 233, 252], [253, 244, 171], [208, 216, 135],
                   [249, 222, 189]], np.uint8)
CANVAS = (SIZE, SIZE)


@dataclass
class Frame:
    origin: list
    pixel_size: float

    @classmethod
    def fit(cls, contours, margin=12):
        p = np.vstack(contours)
        unit = float(np.ptp(p, axis=0).max() / (SIZE - 1 - 2 * margin))
        center = (p.min(0) + p.max(0)) / 2
        return cls((center - (SIZE - 1) / 2 * unit).tolist(), unit)

    def pixels(self, xz):
        return (np.asarray(xz) - self.origin) / self.pixel_size

    def world(self, xy):
        return np.asarray(xy) * self.pixel_size + self.origin


def save_json(file, obj):
    Path(file).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def read_json(file):
    return json.loads(Path(file).read_text(encoding="utf8"))


def save_png(file, a):
    Image.fromarray(a.astype(np.uint8)).save(file)


def raster(poly):
    return cv2.fillPoly(np.zeros(CANVAS, np.uint8), [np.rint(poly).astype(np.int32)], 1)


def contours(mask, epsilon=1.0):
    curves, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, epsilon, True)[:, 0] for c in
            sorted(curves, key=cv2.contourArea, reverse=True) if cv2.contourArea(c) > 2]


def boundary(inside):
    return inside.astype(bool) & ~ndi.binary_erosion(inside)


def line(segment, thickness=2):
    a, b = np.rint(segment).astype(int)
    return cv2.line(np.zeros(CANVAS, np.uint8), tuple(a), tuple(b), 1, thickness)


def opening(segment, interior, kind="window"):
    a, b = np.asarray(segment, float)
    v = b - a
    normal = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    seg = np.array([a, b])
    if (interior * line(seg + 4 * normal)).sum() < (interior * line(seg - 4 * normal)).sum():
        normal *= -1
    return dict(kind=kind, segment=seg.round(2).tolist(), inward=normal.round(6).tolist())


def supports(openings, delta=4):
    planes = np.zeros((O, *CANVAS), np.uint8)
    for i, op in enumerate(openings):
        planes[i] = line(np.array(op["segment"]) + delta * np.array(op["inward"]))
    return planes


def conditions(inside, openings):
    return np.stack([boundary(inside), supports(openings, 0).max(0), inside]).astype(np.uint8)


def aggregate(floors):
    inside = np.min([f[2] for f in floors], axis=0)
    return np.stack([boundary(inside), np.max([f[1] for f in floors], axis=0), inside])


def partition(seeds, inside):
    """Extend assigned instances through wall pixels, clipped to the footprint."""
    if not np.any(seeds):
        raise ValueError("Empty room assignment")
    nearest = ndi.distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
    return np.where(inside, seeds[tuple(nearest)], 0).astype(np.uint8)


def edges(ids):
    """Pixel interfaces along the two grid axes. Exterior interfaces are excluded."""
    for axis in (0, 1):
        a, b = (ids[:-1], ids[1:]) if axis == 0 else (ids[:, :-1], ids[:, 1:])
        y, x = np.where((a > 0) & (b > 0) & (a != b))
        yield axis, y, x, a[y, x], b[y, x]


def walls(ids):
    mask = np.zeros_like(ids)
    for axis, y, x, _, _ in edges(ids):
        mask[y, x] = 1
        mask[y + (axis == 0), x + (axis == 1)] = 1
    return mask


def topology(ids, openings):
    rr = np.zeros((N, N), np.int64)
    for _, _, _, a, b in edges(ids):
        np.add.at(rr, (a - 1, b - 1), 1)
        np.add.at(rr, (b - 1, a - 1), 1)
    incidence = np.zeros((O, N), np.int64)
    for i, mask in enumerate(supports(openings)[:len(openings)]):
        votes = np.bincount(ids[mask > 0], minlength=N + 1)[1:]
        if not votes.any():
            d = ndi.distance_transform_edt(~mask.astype(bool))
            votes[ids.flat[np.argmin(np.where(ids, d, np.inf))] - 1] = 1
        incidence[i, votes.argmax()] = 1
    return (rr >= 4).astype(int), incidence


def describe(ids, types, openings):
    rooms = []
    for i, category in enumerate(types, 1):
        mask = ids == i
        if not mask.any():
            raise ValueError(f"Room {i} has no pixels")
        y, x = np.where(mask)
        rooms.append(dict(id=i, type=TYPES[category], center=[float(x.mean()), float(y.mean())],
                          area_px=len(x), polygons=[c.tolist() for c in contours(mask)]))
    rr, incidence = topology(ids, openings)
    return dict(rooms=rooms, adjacency=rr[:len(types), :len(types)].tolist(),
                opening_room_ids=(incidence[:len(openings)].argmax(1) + 1).tolist())


def paint(ids, types, openings):
    rgb = COLORS[np.asarray([0, *types])[ids]]
    rgb[boundary(ids) | walls(ids).astype(bool)] = [65, 65, 65]
    for op in openings:
        rgb[line(op["segment"]) > 0] = [226, 139, 20] if op["kind"] == "door" else [51, 149, 174]
    return rgb


def write_floor(root, floor, ids=None, types=None):
    out = Path(root) / floor["directory"]
    out.mkdir(parents=True, exist_ok=True)
    ops = floor["openings"]
    condition = conditions(raster(floor["polygon"]), ops)
    for name, a in zip(("boundary", "openings", "inside"), condition):
        save_png(out / f"{name}.png", a * 255)
    if ids is not None:
        floor.update(describe(ids, types, ops))
        save_png(out / "instances.png", ids)
        save_png(out / "layout.png", paint(ids, types, ops))
        save_png(out / "stair.png", (np.asarray([0, *types])[ids] == 6) * 255)

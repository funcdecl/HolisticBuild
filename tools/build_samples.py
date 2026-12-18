"""Rebuild the figure subset from the original TRELLIS directory."""
import argparse
from dataclasses import asdict
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy import ndimage as ndi

from holisticbuild.assembly import assemble, export_openings
from holisticbuild.plan import (Frame, CANVAS, COLORS, N, O, contours, raster, opening,
                               read_json, save_json, write_floor, partition, save_png)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = read_json(Path(__file__).with_name("sources.json"))


def vertices(path):
    verts = PlyData.read(path, known_list_len={"face": {"vertex_indices": 3}})["vertex"]
    xyz = np.stack([verts[k] for k in "xyz"], axis=1)
    rgb = np.stack([verts[k] for k in ("red", "green", "blue")], axis=1)
    return xyz, rgb


def section(folder, height):
    stem = f"slice_y{height:.2f}"
    meta = read_json(folder / (stem + ".meta.json"))
    image = np.asarray(Image.open(folder / (stem + ".png")).convert("RGB"))
    a, b = np.array([meta["xlim"], meta["ylim"]]).T
    scale = (b - a) / [meta["width"], meta["height"]]
    ink = (image.min(2) < 225).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    outline = contours(ink, 1.0)[0]
    return a + (outline + .5) * scale


def project_marks(poly, segments, ground):
    """Snap annotated spans to their nearest side on the simplified cut."""
    inside = raster(poly)
    a, b = poly.astype(float), np.roll(poly.astype(float), -1, axis=0)
    v = b - a
    ops = []
    for i, mark in enumerate(segments):
        ends = np.array(mark).reshape(2, 2)
        t = ((ends[:, None] - a) * v).sum(2) / np.maximum((v * v).sum(1), 1e-8)
        p = a + np.clip(t[..., None], 0, 1) * v
        j = np.linalg.norm(p - ends[:, None], axis=2).sum(0).argmin()
        ops.append(opening(p[:, j], inside, "door" if ground and i == 0 else "window"))
    return ops


def surface(path, frame, height):
    xyz, rgb = vertices(path)
    if path.name == "fail_case_gt.ply":
        keep = np.abs(xyz[:, 1] - height) < .015
        xyz, rgb = xyz[keep], rgb[keep]
    xy = np.rint(frame.pixels(xyz[:, [0, 2]])).astype(int)
    seeds = np.zeros(CANVAS, np.uint8)
    for label, color in enumerate(COLORS[1:], 1):
        pts = xy[(rgb == color).all(1)]
        pts = pts[((pts >= 0) & (pts < CANVAS[0])).all(1)]
        seeds[pts[:, 1], pts[:, 0]] = label
    return seeds


def components(semantic):
    seeds = np.zeros(CANVAS, np.uint8)
    types = []
    for k in range(1, 7):
        labels, count = ndi.label(ndi.binary_opening(semantic == k, iterations=1))
        for i in range(1, count + 1):
            mask = labels == i
            if mask.sum() >= 60:
                types.append(k)
                seeds[mask] = len(types)
    return seeds, types


def inventory(src, case):
    folder = src / (case["masks"] + "_final")
    for rel in [case["facade"], case["shell"], *case["plans"],
                case["masks"] + "/mesh_windows_3d_cleaned_expand.ply"]:
        if rel != "trace" and not (src / rel).is_file():
            raise FileNotFoundError(rel)
    slices = [section(folder, h) for h in case["cuts"]]
    return Frame.fit(slices), slices


def reference(src, case, i, frame):
    ref = case["plans"][i]
    fig = case["figure"]
    if ref == "trace":
        # Figure 5, second building, upper level in the common canvas.
        sem = np.ones(CANVAS, np.uint8)
        sem[:80, :95] = 4
        sem[80:142, :85] = 6
        sem[142:, :95] = 4
        sem[:52, 95:161] = 3
        sem[:129, 161:] = 4
        sem[207:, 95:161] = 2
        sem[207:, 161:] = 0
        return sem
    sem = surface(src / ref, frame, case["levels"][i])
    # Restore divisions thinner than one pixel on the common canvas.
    if fig == "04b":
        sem[148:, 86] = 0
    if fig == "05a" and i == 1:
        sem[152:, 130] = 0
    if fig == "10":
        # The stair flight is a separate object in the floor mesh cutout.
        sem[84:136, 19:74] = 6
    return sem


def build(src, case, dest):
    name = "fig" + case["figure"]
    out = dest / name
    out.mkdir(exist_ok=True, parents=True)
    frame, sections = inventory(src, case)
    xyz, rgb = vertices(src / case["masks"] / "mesh_windows_3d_cleaned_expand.ply")
    marked = xyz[rgb[:, 0] == 255]
    floors, regions, interiors = [], [], []
    for i, raw in enumerate(sections):
        ring = frame.pixels(raw).astype(np.float32)
        poly = cv2.approxPolyDP(ring, 3, True)[:, 0].round(2)
        inside = raster(poly)
        ops = project_marks(poly, case["segments"][i], i == 0)
        source = case["plans"][i]
        regions.append(reference(src, case, i, frame))
        interiors.append(inside)
        floors.append(dict(directory=f"floor_{i+1}", base_y=case["levels"][i],
                           top_y=case["levels"][i+1], cut_y=case["cuts"][i],
                           slice_xz=raw.round(6).tolist(), polygon=poly.astype(float).round(2).tolist(),
                           openings=ops, reference="figure_trace" if source == "trace" else "mesh_projection",
                           source=source))
    shared = np.zeros(CANVAS, bool)
    if len(floors) > 1:
        shared = np.logical_and.reduce([a == 6 for a in regions] + interiors)
        if not shared.any():
            raise ValueError(f"{name} lacks a common stair")
    for floor, sem, inside in zip(floors, regions, interiors):
        sem[sem == 6] = 0
        sem[inside == 0] = 0
        sem[shared] = 6
        seeds, types = components(sem)
        if not types or len(types) > N or len(floor["openings"]) > O:
            raise ValueError((name, types))
        ids = partition(seeds, inside)
        if shared.any():
            stair = types.index(6) + 1
            seeds[seeds == stair] = 0
            ids = partition(seeds, inside)
            ids[shared] = stair
        write_floor(out, floor, ids, types)
    save_png(out / "stair.png", shared * 255)
    with Image.open(src / case["facade"]) as im:
        im.convert("RGB").save(out / "facade.png")
    shutil.copyfile(src / case["shell"], out / "shell.glb")
    export_openings(out / "openings.ply", frame, floors, marked)
    building = dict(id=name, figure=case["figure"], frame=asdict(frame), floors=floors,
                    source_shell=case["shell"], source_facade=case["facade"])
    save_json(out / "building.json", building)
    assemble(out, building)
    return dict(id=name, floors=len(floors), path=f"{name}/building.json",
                reference=[f["reference"] for f in floors])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", type=Path)
    mode.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()
    if args.inventory:
        for record in SOURCES:
            print(record["figure"], len(inventory(args.inventory, record)[1]))
    else:
        rows = []
        for record in SOURCES:
            rows.append(build(args.source, record, args.output))
            print(rows[-1], flush=True)
        save_json(args.output / "index.json", rows)

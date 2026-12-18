"""Lift XZ floor plans into the Y-up shell coordinate system."""
from pathlib import Path
from collections import defaultdict

import numpy as np
import trimesh
from PIL import Image
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import nearest_points, unary_union

from .plan import COLORS, Frame, TYPES, contours, edges, read_json


def export_openings(path, frame, floors, points):
    """Extrude attributed spans to Y intervals inferred from nearby positive vertices."""
    vertices, faces, colors = [], [], []
    for floor in floors:
        lo, hi = floor["base_y"], floor["top_y"]
        height = hi - lo
        level = points[(points[:, 1] >= lo) & (points[:, 1] <= hi)]
        for op in floor["openings"]:
            a, b = frame.world(op["segment"])
            v = b - a
            d = level[:, [0, 2]] - a
            t = np.clip(d @ v / (v @ v), 0, 1)
            y = level[np.linalg.norm(d - t[:, None] * v, axis=1) < 5 * frame.pixel_size, 1]
            door = op["kind"] == "door"
            if len(y) >= 5 and np.ptp(y) > height * .12:
                bottom, top = np.quantile(y, [.03, .97])
                op["height_source"] = "vertices"
            else:
                bottom, top = lo + height * .34, lo + height * .79
                op["height_source"] = "estimated"
            if door:
                bottom = lo
                top = max(top, lo + .7 * height)
            op["y"] = [round(float(bottom), 6), round(float(top), 6)]
            i = len(vertices)
            vertices.extend([[x, y, z] for y in (bottom, top) for x, z in [a, b]])
            faces.extend([[i, i+1, i+2], [i+1, i+3, i+2]])
            colors.extend([[243, 140, 20] if door else [40, 160, 226]] * 4)
    if vertices:
        trimesh.Trimesh(vertices, faces, vertex_colors=colors, process=False).export(path)


def polygons(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    else:
        for g in getattr(geom, "geoms", []):
            yield from polygons(g)


def extrude(scene, name, geometry, base, height, color):
    parts = []
    for poly in polygons(geometry):
        if poly.area < 1e-7:
            continue
        mesh = trimesh.creation.extrude_polygon(poly, height, engine="earcut")
        # Mapping (x, z, elevation) to (x, elevation, z) changes handedness.
        mesh.apply_transform([[1, 0, 0, 0], [0, 0, 1, base], [0, 1, 0, 0], [0, 0, 0, 1]])
        parts.append(mesh)
    if parts:
        full = trimesh.util.concatenate(parts)
        full.visual.vertex_colors = np.array([*color, 255], np.uint8)
        scene.add_geometry(full, geom_name=name, node_name=name)


def partitions(ids, frame, footprint, adjacent):
    """Merge contiguous grid interfaces. Extend wall ends to the original cut."""
    groups = defaultdict(list)
    for axis, ys, xs, a, b in edges(ids):
        for y, x, first, second in zip(ys, xs, a, b):
            pair = tuple(sorted((int(first), int(second))))
            fixed, along = (y, x) if axis == 0 else (x, y)
            groups[pair, axis, fixed].append(along)
    lines, doors = [], {}
    for (pair, axis, fixed), coords in groups.items():
        for run in np.split(coords, np.where(np.diff(coords) > 1)[0] + 1):
            points = np.array([[run[0] - .5, fixed + .5], [run[-1] + .5, fixed + .5]])
            ends = frame.world(points[:, ::-1] if axis else points)
            for p in ends:
                if footprint.boundary.distance(Point(p)) < 5 * frame.pixel_size:
                    p[:] = nearest_points(footprint.boundary, Point(p))[0].coords[0]
            segment = LineString(ends)
            lines.append(segment)
            i, j = pair
            if adjacent[i-1][j-1] and len(run) >= 12 and len(run) > doors.get(pair, (0,))[0]:
                doors[pair] = (len(run), segment.centroid)
    w = frame.pixel_size
    solid = unary_union(lines).buffer(1.55 * w, cap_style=3, join_style=2).intersection(footprint)
    cut = unary_union([p.buffer(min(7, n * .32) * w) for n, p in doors.values()])
    return solid, cut


def staircase(scene, key, region, low, high):
    """Two opposite flights and a half-level landing inside the shared shaft."""
    x, z, x1, z1 = region.bounds
    swap = z1 - z > x1 - x
    length, width = sorted([x1 - x, z1 - z], reverse=True)
    step = length * .78 / 8
    rise = (high - low) / 17

    def tread(i, a, b, c, d):
        points = np.array([[a, c], [b, c], [b, d], [a, d]])
        points = points[:, ::-1] if swap else points
        shape = Polygon(points + [x, z]).intersection(region)
        extrude(scene, f"{key}_step_{i}", shape, low + i * rise, rise, [164, 158, 150])

    for i in range(8):
        tread(i, step * i, step * (i+1), 0, width/2)
        tread(16-i, step * i, step * (i+1), width/2, width)
    tread(8, step * 8, length, 0, width)


def assemble(root, building=None, shell=None):
    root = Path(root)
    data = building or read_json(root / "building.json")
    frame = Frame(**data["frame"])
    scene = trimesh.load_scene(shell or root / "shell.glb", process=False)
    floors = data["floors"]
    w = frame.pixel_size
    for i, floor in enumerate(floors):
        key = floor["directory"]
        ids = np.asarray(Image.open(root / key / "instances.png"))
        base = floor["base_y"]
        height = floor["top_y"] - base
        footprint = Polygon(floor["slice_xz"]).buffer(0)
        stair = Polygon()
        for room in floor["rooms"]:
            polys = []
            for curve in contours(ids == room["id"], .9):
                if len(curve) >= 3:
                    polys.append(Polygon(frame.world(curve)).buffer(0))
            region = unary_union(polys).intersection(footprint)
            if room["type"] == "stair":
                stair = region
                continue
            # Separate colored surfaces retain interior room holes.
            others = (ids > 0) & (ids != room["id"])
            holes = [Polygon(frame.world(c)).buffer(0) for c in contours(others, .9)
                     if len(c) >= 3 and region.contains(Point(frame.world(c[0])))]
            region = region.difference(unary_union(holes))
            extrude(scene, f"{key}_{room['type']}_{room['id']}", region, base, .22*w,
                    COLORS[TYPES.index(room["type"])])
        slab = footprint.difference(stair) if i else footprint
        extrude(scene, key + "_slab", slab, base - 1.5*w, 1.5*w, COLORS[1])
        links = floor.get("predicted_adjacency", floor["adjacency"])
        wall, holes = partitions(ids, frame, footprint, links)
        extrude(scene, key + "_walls", wall.difference(holes), base, height, [90, 86, 82])
        extrude(scene, key + "_lintels", wall.intersection(holes), base+.72*height,
                .28*height, [90, 86, 82])
        if i + 1 < len(floors) and not stair.is_empty:
            staircase(scene, key, stair, base, floors[i+1]["base_y"])
    scene.export(root / "building.glb")

"""Frozen image-to-shell reconstruction and multiview opening localization."""
from dataclasses import asdict
import os

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import LineString, Point
import trimesh

from .assembly import export_openings
from .plan import Frame, O, contours, opening, raster, save_json, write_floor


@torch.no_grad()
def reconstruct(image, out, seed):
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils
    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    outputs = pipeline.run(image, seed=seed)
    mesh = postprocessing_utils.to_glb(outputs["gaussian"][0], outputs["mesh"][0],
                                       simplify=.2, texture_size=1024)
    mesh.export(out)


def shell_views(scene, size=1024):
    """Orthographic RGB and the first surface position at each image pixel."""
    if os.name == "posix" and "DISPLAY" not in os.environ:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    model = pyrender.Scene.from_trimesh_scene(scene, ambient_light=[.9, .9, .9],
                                              bg_color=[1., 1., 1., 1.])
    center = scene.bounds.mean(axis=0)
    radius = np.linalg.norm(scene.extents)
    half = radius * .55
    camera = pyrender.OrthographicCamera(xmag=half, ymag=half, znear=radius*.01, zfar=radius*4)
    node = model.add(camera)
    renderer = pyrender.OffscreenRenderer(size, size)
    y, x = np.indices((size, size))
    u = ((x+.5)/size*2-1) * half
    v = (1-(y+.5)/size*2) * half
    try:
        for i in range(4):
            pose = trimesh.transformations.rotation_matrix(i*np.pi/2, [0, 1, 0])
            pose[:3, 3] = center + 2*radius*pose[:3, 2]
            model.set_pose(node, pose)
            color, depth = renderer.render(model, flags=pyrender.RenderFlags.FLAT)
            # pyrender linearizes its depth buffer as perspective even for ortho.
            near, far = camera.znear, camera.zfar
            nz = (far+near-2*near*far/np.maximum(depth, 1e-8))/(far-near)
            distance = near + (nz+1)*.5*(far-near)
            points = np.stack([u, v, -distance], -1) @ pose[:3, :3].T + pose[:3, 3]
            yield Image.fromarray(color[:, :, :3]), points, depth > 0
    finally:
        renderer.delete()


@torch.no_grad()
def detect(scene):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    name = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(name)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(name).cuda().eval()
    predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
    detections = []
    for image, xyz, valid in shell_views(scene):
        batch = processor(images=image, text="door. window.", return_tensors="pt").to("cuda")
        objects = processor.post_process_grounded_object_detection(
            detector(**batch), batch.input_ids, threshold=.3, text_threshold=.25,
            target_sizes=[image.size[::-1]]
        )[0]
        xyxy = objects["boxes"].cpu().numpy()
        if not len(xyxy):
            continue
        predictor.set_image(np.asarray(image))
        masks, _, _ = predictor.predict(box=xyxy, multimask_output=False)
        for text, mask in zip(objects["text_labels"], masks.reshape(len(xyxy), *valid.shape)):
            points = xyz[(mask > 0) & valid]
            if len(points) < 30:
                continue
            label = "door" if "door" in text.lower() else "window"
            detections.append((label, points))
    return detections


def levels(scene, detections):
    if not detections:
        raise ValueError("No openings detected. Inspect facade renders and masks.")
    spans = np.array([np.quantile(p[:, 1], [.05, .95]) for _, p in detections])
    centers = spans.mean(1)
    h = max(np.median(spans[:, 1] - spans[:, 0]), scene.extents[1]*.06)
    order = np.argsort(centers)
    groups = np.split(order, np.flatnonzero(np.diff(centers[order]) > h*.7)+1)
    cuts = np.array([np.median(centers[g]) for g in groups])
    base, roof = scene.bounds[:, 1]
    separators = (cuts[:-1] + cuts[1:]) / 2
    top = min(roof, max(spans[groups[-1], 1].max() + .18*h, cuts[-1] + .7*h))
    bounds = np.r_[base, separators, top]
    return [(float(cuts[i]), float(bounds[i]), float(bounds[i+1]), [detections[j] for j in group])
            for i, group in enumerate(groups)]


def section(mesh, y):
    segments = trimesh.intersections.mesh_plane(mesh, [0, 1, 0], [0, y, 0])
    if not len(segments):
        raise ValueError(f"Empty shell cut at {y}")
    xz = segments[:, :, [0, 2]]
    origin = xz.min((0, 1))
    unit = np.ptp(xz.reshape(-1, 2), axis=0).max() / 991
    lines = np.rint((xz - origin) / unit + 16).astype(np.int32)
    ink = cv2.polylines(np.zeros((1024, 1024), np.uint8), list(lines), False, 1, 3)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    curve = contours(ink, .8)[0]
    if cv2.contourArea(curve) < .04 * ink.size:
        raise ValueError(f"Shell cut has no usable floor at {y}")
    return (curve - 16) * unit + origin


def project(objects, frame, poly):
    inside = raster(poly)
    sides = [LineString([a, b]) for a, b in zip(poly, np.roll(poly, -1, axis=0))
             if np.linalg.norm(b-a) >= 5]
    result = []
    for kind, points in sorted(objects, key=lambda item: -len(item[1])):
        xy = frame.pixels(points[:, [0, 2]])
        center = Point(np.median(xy, axis=0))
        side = min(sides, key=center.distance)
        if center.distance(side) > 20:
            continue
        a, b = np.asarray(side.coords)
        direction = (b - a) / side.length
        lo, hi = np.clip(np.quantile((xy-a) @ direction, [.04, .96]), 0, side.length)
        if hi - lo < 3:
            continue
        seg = np.array([a+lo*direction, a+hi*direction])
        if any(np.linalg.norm(seg.mean(0) - np.mean(op["segment"], 0)) < .45*(hi-lo)+2 for op in result):
            continue
        result.append(opening(seg, inside, kind))
    if len(result) > O:
        raise ValueError(f"Detected {len(result)} openings on one floor, capacity is {O}")
    return sorted(result, key=lambda op: (op["kind"], *np.mean(op["segment"], 0)))


def extract(image_path, out, seed, shell=None):
    out.mkdir(exist_ok=True, parents=True)
    image = Image.open(image_path)
    image.convert("RGB").save(out / "facade.png")
    path = out / "shell.glb"
    if shell is None:
        reconstruct(image, path, seed)
        torch.cuda.empty_cache()
    elif shell.resolve() != path.resolve():
        import shutil
        shutil.copyfile(shell, path)
    scene = trimesh.load_scene(path, process=False)
    mesh = scene.to_geometry()
    detections = detect(scene)
    levels_y = levels(scene, detections)
    boundaries = [section(mesh, level[0]) for level in levels_y]
    frame = Frame.fit(boundaries)
    floors = []
    for i, (raw, (cut, base, top, objects)) in enumerate(zip(boundaries, levels_y)):
        poly = cv2.approxPolyDP(frame.pixels(raw).astype(np.float32), 2, True)[:, 0]
        floor = dict(directory=f"floor_{i+1}", base_y=base, top_y=top, cut_y=cut,
                     slice_xz=raw.tolist(), polygon=poly.tolist(), openings=project(objects, frame, poly))
        floors.append(floor)
        write_floor(out, floor)
    if not any(f["openings"] for f in floors):
        raise ValueError("Detected openings did not project onto the shell cuts")
    export_openings(out / "openings.ply", frame, floors, np.vstack([p for _, p in detections]))
    save_json(out / "building.json", dict(id=image_path.stem, frame=asdict(frame), floors=floors))

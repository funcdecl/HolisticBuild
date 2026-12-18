# HolisticBuild

**Holistic Interior-Exterior 3D Building Generation from a Single Facade Image**

HolisticBuild uses a building shell to constrain room layouts across floors. A single stairwell prediction links the floors. Each door and window has an explicit room assignment, and its inward-facing support contributes to the room geometry loss.

This repository provides a PyTorch reproduction and a [figure subset](dataset/) of **10 buildings, 18 floor plans and 119 openings**. Each archive includes the textured shell, a complete building GLB and the floor-level annotations. The paper describes 1,000 buildings. The archives here cover the examples in Figures 4–6, 8 and 10.

[Browse all layouts](dataset/preview.jpg) · [Download a three-story example](dataset/fig06b.zip) · [Data format and sources](#data-format-and-sources) · [Model details](METHOD.md)

## Inspect a building

The example archives are self-contained. Unzip one directly or extract the full set from the repository root with Python.

```bash
python tools/unpack.py
```

To extract individual buildings, pass their IDs to `python tools/unpack.py fig05a fig06b`.

Open `dataset/fig06b/building.glb` in a scene viewer. Hide the exterior mesh and upper floor nodes to inspect individual rooms. Compare the result with `floor_1/layout.png`, or read the integer labels in `floor_1/instances.png` and the corresponding room records in `building.json`.

## Install

Use Python 3.10 or later. The basic installation supports mesh assembly and rebuilding the sample set from its sources. The model extra adds PyTorch.

```bash
python -m pip install -e ".[model]"
python -m holisticbuild --help
python -m holisticbuild assemble dataset/fig06b
```

The assembly command writes `building.glb` in the selected sample directory. It uses the room labels already stored there. The prediction commands below read only the facade conditions and shell and write to a separate directory.

## Train on RPLAN

Supply the original 256 × 256 four-channel RPLAN PNGs under `/path/to/rplan`. Training uses separate single-story and stairwell-aware variants. Each preparation command creates an independent split manifest, including the source name and exclusion reason for unusable records. The default reserves 3,000 eligible plans each for validation and test. Use `--holdout` to adjust the size.

```bash
python -m holisticbuild prepare /path/to/rplan data/single
python -m holisticbuild prepare /path/to/rplan data/multi --multi
python -m holisticbuild train data/single runs/single
python -m holisticbuild train data/multi runs/multi
```

For four GPUs, launch the training command through `torchrun` with a global batch of 32.

```bash
torchrun --standalone --nproc-per-node=4 -m holisticbuild train data/multi runs/multi --batch 32
```

The default training order is `vq → Z → T → C → A → S → R`, with `Z` omitted in the single-story variant. Each stage writes a checkpoint named after its key. To train one stage, use `--stage R` or another key and supply the same output directory containing the required earlier checkpoints.

## Generate with fixed facade conditions

```bash
python -m holisticbuild predict dataset/fig06b runs/multi runs/example
python -m holisticbuild predict-set dataset runs runs/predictions
python -m holisticbuild evaluate dataset runs/predictions runs/metrics.json
```

The first command produces `runs/example/building.glb`, per-floor masks and layouts, and `building.json` with learned and realized relations. Evaluation reports opening occlusion and opening-type error per floor, then averages over floors. Install `pip install -e ".[metrics]"` and pass `--distribution` for optional FID and KID. Distribution metrics on a small illustration set are highly sample-dependent.

## Start from a facade image

Use a CUDA environment with [TRELLIS](https://github.com/microsoft/TRELLIS) and [SAM 2](https://github.com/facebookresearch/sam2) installed following their upstream instructions. Install the facade dependencies into the same environment. The frozen models use public pretrained weights and need access to their model repositories on first use.

```bash
python -m pip install -e ".[model,facade]"
python -m holisticbuild extract facade.png runs/conditions
python -m holisticbuild predict runs/conditions runs/multi runs/house
```

Inspect `runs/conditions/building.json` for the detected floor count. Select `runs/single` for one floor. An existing Y-up shell can be supplied with `extract facade.png runs/conditions --shell house.glb` to skip exterior generation. On headless Linux, the renderer uses EGL.

## Data format and sources

| Sample | Paper | Floors | Openings | Reference layout source |
|---|---|---:|---:|---|
| [fig04a](dataset/fig04a.zip) | Fig. 4, row 1 | 1 | 8 | GT mesh |
| [fig04b](dataset/fig04b.zip) | Fig. 4, row 2 | 1 | 7 | GT mesh |
| [fig04c](dataset/fig04c.zip) | Fig. 4, row 3 | 1 | 8 | GT mesh |
| [fig04d](dataset/fig04d.zip) | Fig. 4, row 4 | 1 | 8 | Matched mesh |
| [fig05a](dataset/fig05a.zip) | Fig. 5, row 1 | 2 | 10 | Matched meshes |
| [fig05b](dataset/fig05b.zip) | Fig. 5, row 2 | 2 | 19 | Matched ground floor and traced upper floor |
| [fig06a](dataset/fig06a.zip) | Fig. 6, row 1 | 3 | 25 | Matched meshes |
| [fig06b](dataset/fig06b.zip) | Fig. 6, row 2 and Fig. 1 | 3 | 14 | GT meshes |
| [fig08](dataset/fig08.zip) | Fig. 8, stairwell ablation | 2 | 8 | GT meshes |
| [fig10](dataset/fig10.zip) | Fig. 10, smaller upper floor | 2 | 12 | GT mesh with a stair cutout |
| **Total** | | **18** | **119** | |

[View the facades and floor plans](dataset/preview.jpg)

### Files in each archive

| Path | Contents |
|---|---|
| `facade.png` | Original view converted to RGB |
| `shell.glb` | Textured exterior in the source coordinate system |
| `openings.ply` | Aligned door and window quads in floor and opening order, two faces per opening |
| `building.glb` | Textured shell with named slabs, room surfaces, partitions, lintels and stairs |
| `building.json` | Shared transform, elevations, contours, ordered openings, room types, polygons and relations |
| `stair.png` | Shared stairwell mask, empty for single-story buildings |
| `floor_N/boundary.png`, `openings.png`, `inside.png` | Three binary channels at 256 × 256, with values 0 and 255 |
| `floor_N/instances.png` | One-based room IDs, with 0 outside the footprint |
| `floor_N/layout.png`, `stair.png` | Colored plan and floor-level stair mask |

Floors are numbered from 1 at ground level. In the plan, columns point along +X and rows along +Z. Y points up. Recover a point in shell units with `[X,Z] = frame.origin + [column,row] * frame.pixel_size`. Every floor shares one isotropic transform. The shell's original units do not imply a measured physical scale. A section at `cut_y` locates openings. The occupied vertical interval runs from `base_y` to `top_y`.

In `building.json`, `rooms` is ordered by ID. Each entry stores a type, centroid, pixel area and polygon contours. The instance PNG determines exact pixel membership. The palette is cream for living space, pink for kitchen, blue for bathroom, yellow for bedroom, green for balcony and peach for stairs. Orange spans denote doors and teal spans denote windows.

The symmetric `adjacency` matrix records at least four shared grid edges. Element *i* of `opening_room_ids` names the room owning opening *i*. Ownership uses the greatest overlap with a support shifted four pixels inward, with nearest-room assignment for empty overlap. The opening record includes `kind`, a two-endpoint pixel segment, a unit inward normal, the vertical interval and `height_source`.

### Provenance and limitations

The [source map](tools/sources.json) associates facade images, shells, slices, mesh paths and annotated opening spans. Ten floor layouts come from meshes explicitly labeled GT, seven from unlabelled colored meshes matched to the published reference views, and the upper floor of `fig05b` from a trace of Figure 5. The two projection sources both use `mesh_projection` in the [index](dataset/index.json). The trace uses `figure_trace`. Thin bedroom divisions in `fig04b` and `fig05a` were restored on the raster. The stair cutout in `fig10` defines its shared shaft.

Opening spans were annotated on the common canvas using the source sections and shell views, then projected onto the boundary. Nearby marked vertices inform the heights of 115 openings. Four use floor-relative estimates on the ground floors of `fig05b`, `fig06a` and `fig08`. Door bottoms are tied to the floor. The supplied indoor meshes and stair flights are reconstructed from the aligned plans. The result is an illustration subset for inspecting the method, with no claim of matching the full benchmark annotations or reproducing its scores.

To rebuild the uncompressed dataset from the corresponding original TRELLIS exports, install the package and run the commands below. The source tree must contain the relative paths recorded in the source map. The ZIP files can be used independently of that tree.

```bash
python tools/build_samples.py --inventory /path/to/TRELLIS
python tools/build_samples.py --source /path/to/TRELLIS --output rebuilt
```

## Scope

The implementation follows the manuscript's architecture and training settings. [Method notes](METHOD.md) distinguish the published components from choices needed to implement unspecified details. The release contains source and reconstructed examples. It includes no trained layout checkpoints, original RPLAN corpus or reproduced benchmark scores. Training and image-to-building inference have not been validated end to end.

## Acknowledgments

The progressive decoder and vector quantization follow [MaskPLAN](https://github.com/HangZhangZ/MaskPLAN/tree/4af728a7083dfaf33c06805a8d9651122cd6c06c), *Masked Generative Layout Planning from Partial Input*. The [upstream MIT notice](third_party/MaskPLAN-LICENSE) is included. The exterior stage uses [TRELLIS](https://github.com/microsoft/TRELLIS) and the [Grounded SAM 2](https://github.com/IDEA-Research/Grounded-SAM-2) detection and segmentation approach. Third-party code, models and datasets retain their own terms.

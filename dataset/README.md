# HolisticBuild figure subset

The samples span four single-story, four two-story and two three-story buildings. Each link downloads one complete building. After cloning the repository, run `python tools/unpack.py` from the repository root to unpack all ten, or select individual IDs with `python tools/unpack.py fig05a fig06b`.

| Sample | Paper | Floors | Openings | Reference layout source |
|---|---|---:|---:|---|
| [fig04a](fig04a.zip) | Fig. 4, row 1 | 1 | 8 | GT mesh |
| [fig04b](fig04b.zip) | Fig. 4, row 2 | 1 | 7 | GT mesh |
| [fig04c](fig04c.zip) | Fig. 4, row 3 | 1 | 8 | GT mesh |
| [fig04d](fig04d.zip) | Fig. 4, row 4 | 1 | 8 | Matched mesh |
| [fig05a](fig05a.zip) | Fig. 5, row 1 | 2 | 10 | Matched meshes |
| [fig05b](fig05b.zip) | Fig. 5, row 2 | 2 | 19 | Matched ground floor and traced upper floor |
| [fig06a](fig06a.zip) | Fig. 6, row 1 | 3 | 25 | Matched meshes |
| [fig06b](fig06b.zip) | Fig. 6, row 2 and Fig. 1 | 3 | 14 | GT meshes |
| [fig08](fig08.zip) | Fig. 8, stairwell ablation | 2 | 8 | GT meshes |
| [fig10](fig10.zip) | Fig. 10, smaller upper floor | 2 | 12 | GT mesh with a stair cutout |
| **Total** | | **18** | **119** | |

![Facade and floor plan contact sheet](preview.jpg)

## Files in each archive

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

## Provenance and limitations

The [source map](../tools/sources.json) associates facade images, shells, slices, mesh paths and annotated opening spans. Ten floor layouts come from meshes explicitly labeled GT, seven from unlabelled colored meshes matched to the published reference views, and the upper floor of `fig05b` from a trace of Figure 5. The two projection sources both use `mesh_projection` in the [index](index.json). The trace uses `figure_trace`. Thin bedroom divisions in `fig04b` and `fig05a` were restored on the raster. The stair cutout in `fig10` defines its shared shaft.

Opening spans were annotated on the common canvas using the source sections and shell views, then projected onto the boundary. Nearby marked vertices inform the heights of 115 openings. Four use floor-relative estimates on the ground floors of `fig05b`, `fig06a` and `fig08`. Door bottoms are tied to the floor. The supplied indoor meshes and stair flights are reconstructed from the aligned plans. The result is an illustration subset for inspecting the method, with no claim of matching the full benchmark annotations or reproducing its scores.

To rebuild the uncompressed dataset from the corresponding original TRELLIS exports, install the package and run the commands below. The source tree must contain the relative paths recorded in the source map. The ZIP files can be used independently of that tree.

```bash
python tools/build_samples.py --inventory /path/to/TRELLIS
python tools/build_samples.py --source /path/to/TRELLIS --output rebuilt
```

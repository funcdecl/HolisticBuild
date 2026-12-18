# HolisticBuild

**Holistic Interior-Exterior 3D Building Generation from a Single Facade Image**

HolisticBuild uses a building shell to constrain room layouts across floors. A single stairwell prediction links the floors. Each door and window has an explicit room assignment, and its inward-facing support contributes to the room geometry loss.

This repository provides a PyTorch reproduction and a [figure subset](dataset/README.md) of **10 buildings, 18 floor plans and 119 openings**. Each archive includes the textured shell, a complete building GLB and the floor-level annotations. The paper describes 1,000 buildings. The archives here cover the examples in Figures 4–6, 8 and 10.

[Browse all layouts](dataset/preview.jpg) · [Download a three-story example](dataset/fig06b.zip) · [Data format and sources](dataset/README.md) · [Model details](METHOD.md)

## Inspect a building

The example archives are self-contained. Unzip one directly or extract the full set from the repository root with Python.

```bash
python tools/unpack.py
```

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

## Scope

The implementation follows the manuscript's architecture and training settings. [Method notes](METHOD.md) distinguish the published components from choices needed to implement unspecified details. The release contains source and reconstructed examples. It includes no trained layout checkpoints, original RPLAN corpus or reproduced benchmark scores. Training and image-to-building inference have not been validated end to end.

## Acknowledgments

The progressive decoder and vector quantization follow [MaskPLAN](https://github.com/HangZhangZ/MaskPLAN/tree/4af728a7083dfaf33c06805a8d9651122cd6c06c), *Masked Generative Layout Planning from Partial Input*. The [upstream MIT notice](third_party/MaskPLAN-LICENSE) is included. The exterior stage uses [TRELLIS](https://github.com/microsoft/TRELLIS) and the [Grounded SAM 2](https://github.com/IDEA-Research/Grounded-SAM-2) detection and segmentation approach. Third-party code, models and datasets retain their own terms.

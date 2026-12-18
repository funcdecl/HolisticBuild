# From a facade image to an assembled building

The implementation follows Sections 3 and 4.3 of *HolisticBuild*. It adapts [MaskPLAN's progressive attribute prediction](https://github.com/HangZhangZ/MaskPLAN/tree/4af728a7083dfaf33c06805a8d9651122cd6c06c/MaskPLAN) to PyTorch. The generator order, the shared stairwell, opening incidence and the opening loss follow the manuscript. The specific encodings, thresholds and decoding rules below define this reproduction where the paper leaves choices open.

## Exterior and floor conditions

[facade.py](holisticbuild/facade.py) uses a frozen TRELLIS image model for the textured GLB. Four orthographic views spaced 90 degrees apart supply color and surface positions. Grounding DINO proposes doors and windows, SAM 2 segments each box, and the depth at each foreground pixel locates its visible surface point.

The floor estimator clusters opening centers along Y, splitting at gaps larger than 0.7 times a typical opening height. It slices the shell at each group's median height, sets intermediate slab elevations halfway between cuts and estimates the top floor from the upper openings. Douglas–Peucker simplification gives a polygon on the common canvas. Each detected span is projected onto a nearby boundary segment. The more detailed cut is retained for assembly.

[plan.py](holisticbuild/plan.py) fits one isotropic scale and translation to all sections. The input channels are footprint boundary, opening support and interior. For multiple stories the stair generator receives the intersection of all interiors, its boundary and the union of the opening masks. This aggregate follows the same channel order as the floor input.

## Layout model

[model.py](holisticbuild/model.py) implements one shared VQ-VAE and a causal Transformer per attribute. Each decoder cross-attends to the available context. Each floor holds up to eight rooms and twenty exterior openings.

| Stage | Prediction | Conditioning beyond the floor image |
|---|---|---|
| Z | One stair raster per building | Aggregate image in place of an individual floor |
| T | Up to eight type IDs | Shared Z for the multi-story model |
| C | Center raster per room | T and optional Z |
| A | Room adjacency and opening owners | T, C, observed opening descriptors and optional Z |
| S | Coarse room occupancy | T, C, A, opening context U and optional Z |
| R | Detailed room regions | T, C, A, S, opening context U and optional Z |

Five stride-two convolutions map 256 × 256 inputs to 8 × 8 vectors with 64 channels. Nearest-neighbor quantization uses a 512-entry codebook and a straight-through estimator. Five transpose convolutions decode the grid. The commitment coefficient is 0.25. Attributes with fewer than four channels use zero padding. For C and R, the channels are occupancy, masked X, masked Y and masked type ID divided by six. C uses an eight-pixel center disk. S is a block average over 16 × 16 cells resized to the canvas. Codes are ordered by room and then by raster scan.

Five residential classes occupy IDs 1–5. The multi-story model reserves the first slot for a stair instance with type 6. Zero terminates a shorter type sequence. A stores 28 upper-triangle bits followed by 20 categorical owner tokens. Tokens 2–9 select room slots 1–8. Each valid opening has exactly one owner. Padded slots are excluded from supervision. Translating this representation to matrices gives a symmetric 8 × 8 adjacency and a 20 × 8 incidence with zero padded rows.

The 16 values in U are the room center (2), normalized opening count (1), mean opening descriptor (10), offset from the center to the mean opening midpoint (2) and offset magnitude (1). A descriptor stores midpoint, endpoints, inward unit normal, length and a door indicator. Only assigned openings enter the mean.

## Training

[data.py](holisticbuild/data.py) reads the RPLAN boundary channel, category, instance IDs and interior channel. Living, dining, entrance, storage and walk-in regions share one living-space instance. Master, child, study, second and guest rooms map to bedroom. Kitchen, bathroom and balcony retain their categories. Rooms smaller than 40 annotated pixels are excluded before the nearest-instance fill.

The window policy follows Table 3 with small, medium and large target widths of 23%, 37% and 60% of the contacting exterior span. Placement is limited by available wall length and existing openings. A stairwell-aware example draws an exterior rectangle in a living room or bedroom with more than 1.6 times the required area. Candidate sizes are 32 × 42, 42 × 32 and 24 × 32 pixels. The donor retains its remaining area. The split uses seed 42, a shuffled source list and the first 3,000 eligible cases per holdout in each variant.

[engine.py](holisticbuild/engine.py) trains the tokenizer for 50 epochs with Adam, batch 32 and initial learning rate 0.0001, halved every five epochs. For each batch it samples a visual attribute family uniformly and, where applicable, a valid room per floor. The tokenizer then stays frozen.

The multi-story variant trains Z on individual augmented RPLAN floors. Its frozen predictions supply stair priors to the floor generators. Earlier floor attributes and the sequence prefix use teacher forcing during training. At inference they come from the preceding predictions. Each generator uses 12 layers, 12 heads, width 768 and feedforward width 3,072. Training runs for 200 epochs per generator with Adam, global batch 32, a 5% linear warmup and linear decay.

Base supervision uses mean cross-entropy over valid tokens. Visual generators add equally weighted pixel binary cross-entropy on the four decoded channels. Forward decoding takes the most probable code, and gradients flow through its soft codebook expectation. The final region generator adds the opening term from equations 1–2.

$$
L_{open} = \frac{1}{K_{tot}}\sum_{f,i}
\left(1-\frac{\langle \hat R_{f,a(i)}, \tilde O_{f,i}\rangle}{|\tilde O_{f,i}|+10^{-6}}\right),
\qquad L=L_{base}+0.1L_{open}.
$$

The target incidence selects the supervised room. A four-pixel inward shift defines each support. The loss counts valid openings across floors and distributed ranks. Empty opening sets contribute zero.

## Decoding and assembly

Greedy decoding masks invalid room choices. The largest connected stair component within the common footprint is shared by all floors. Competing detailed masks choose the room at each interior pixel. One center-guided anchor per ordinary room preserves the predicted room count. If a multi-story prediction lacks a feasible shaft, decoding reports that failure.

[assembly.py](holisticbuild/assembly.py) recovers shell coordinates, uses the unsimplified slice as the slab boundary, clips colored surfaces and projects nearby partition ends onto the slice. A passage requires an adjacent room pair and at least 12 pixels of straight contact. The longest qualifying run supplies one passage. Predicted examples use the predicted adjacency, while references use the adjacency derived from the raster. Upper slabs have a stair cutout. Two flights and a landing connect successive stories.

## Evaluation and limits

[evaluate.py](holisticbuild/evaluate.py) computes OOR from intersection of interior room interfaces with each shifted opening support. OTE compares the predicted owner's room type with the reference owner's type. Following equations 3–6, each floor contributes its mean over valid openings, and eligible floors have equal weight. This differs from the per-opening training average.

The supplementary type, fractional area and adjacency errors use a maximum-overlap assignment over eight slots. Optional FID and KID use Inception features on the colored layouts. These implementation-specific diagnostics have no established numerical equivalence to the paper's tables.

Shell scale, unseen facades and opening heights are estimated from generated geometry. Surface alignment does not ensure watertight solids, code-compliant stairs or accessible circulation. Small upper footprints and nearby windows can still conflict with the layout or stair flights. The figure subset retains the reduced upper footprint in Figure 10.

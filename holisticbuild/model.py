"""MaskPLAN-style causal generators and shared visual vocabulary."""
import torch
from torch import nn
from torch.nn import functional as F

from .plan import N, O

AREA = 8 * 8
PAIRS = N * (N - 1) // 2
VOCAB = 512
LENGTH = dict(Z=AREA, T=N, C=N*AREA, A=PAIRS+O, S=N*AREA, R=N*AREA)
VISUAL = "IXZCSR"
ORDER = "ZTCASR"
SIZES = {k: VOCAB if k in VISUAL else (7 if k == "T" else N+2) for k in LENGTH}


class Tokenizer(nn.Module):
    """All visual attributes share one 256² -> 8² -> 256² VQ-VAE."""
    def __init__(self):
        super().__init__()
        enc, dec = [], []
        widths = [4, 32, 64, 128, 128, 64]
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            enc.append(nn.Conv2d(a, b, 4, 2, 1))
            if i < 4:
                enc.extend([nn.GroupNorm(8, b), nn.SiLU()])
        for i, (b, a) in enumerate(zip(widths[::-1], widths[-2::-1])):
            dec.append(nn.ConvTranspose2d(b, a, 4, 2, 1))
            if i < 4:
                dec.extend([nn.GroupNorm(8, a), nn.SiLU()])
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)
        self.book = nn.Embedding(VOCAB, 64)
        nn.init.uniform_(self.book.weight, -.05, .05)

    def quantize(self, z):
        e = self.book.weight
        dist = z.square().sum(-1, keepdim=True) + e.square().sum(-1) - 2 * z @ e.T
        return dist.argmin(-1)

    def encode(self, x):
        z = self.encoder(x).flatten(2).transpose(1, 2)
        return self.quantize(z)

    def reconstruct(self, z):
        z = z.reshape(-1, 8, 8, 64).permute(0, 3, 1, 2)
        return self.decoder(z)

    def forward(self, x):
        z = self.encoder(x).flatten(2).transpose(1, 2)
        q = self.book(self.quantize(z))
        vq = F.mse_loss(q, z.detach()) + .25 * F.mse_loss(z, q.detach())
        pixels = self.reconstruct(z + (q - z).detach())
        return F.binary_cross_entropy_with_logits(pixels, x) + vq

    def decode(self, ids):
        return self.reconstruct(self.book(ids)).sigmoid()

    def soft_decode(self, logits):
        # Use discrete assignments forward, the probability gradient backward.
        prob = logits.softmax(-1)
        soft = prob @ self.book.weight
        hard = self.book(logits.argmax(-1))
        return self.reconstruct(soft + (hard - soft).detach())


def centers(masks):
    """Masked center of mass in normalized (column, row) coordinates."""
    r = torch.linspace(0, 1, masks.size(-1), device=masks.device)
    mass = masks.sum((-2, -1)).clamp_min(1e-6)
    return torch.stack(((masks.sum(-2) * r).sum(-1), (masks.sum(-1) * r).sum(-1)), -1) / mass[..., None]


def descriptors(tokens, centers_xy, opening_features, valid):
    """Pool per-opening features to U[B,8,16] according to A_or."""
    owners = tokens[:, PAIRS:] - 2
    weights = F.one_hot(owners.clamp_min(0), N).float()
    weights *= (valid & (owners >= 0)).unsqueeze(-1)
    w = weights.transpose(1, 2)
    count = w.sum(-1, keepdim=True)
    pooled = w @ opening_features / count.clamp_min(1)
    delta = (pooled[..., :2] - centers_xy) * (count > 0)
    distance = delta.norm(dim=-1, keepdim=True)
    return torch.cat([centers_xy, count / O, pooled, delta, distance], -1)


def valid_positions(key, types, openings):
    occupied = types != 0
    if key == "T":
        return torch.arange(N, device=types.device) <= occupied.sum(-1, keepdim=True)
    if key == "A":
        i, j = torch.triu_indices(N, N, 1, device=types.device)
        return torch.cat([occupied[:, i] & occupied[:, j], openings], 1)
    if key in "CSR":
        return occupied.repeat_interleave(AREA, 1)
    return torch.ones((types.size(0), AREA), dtype=torch.bool, device=types.device)


class Generator(nn.Module):
    """A separate causal decoder with cross-attention to the available attributes."""
    def __init__(self, key, multi):
        super().__init__()
        self.key, self.multi = key, multi
        d = 768
        priors = ("Z" if multi else "") + "TCASR"
        if key == "Z":
            fields = "X"
        else:
            fields = "I" + priors[:priors.index(key)]
            if key in "ASR":
                fields += "P"
            if key in "SR":
                fields += "U"
        self.fields = fields
        self.features = nn.ModuleDict()
        self.positions = nn.ParameterDict()
        for name in fields:
            if name in "PU":
                self.features[name] = nn.Linear(10 if name == "P" else 16, d)
            else:
                self.features[name] = nn.Embedding(SIZES.get(name, VOCAB), d)
            length = {"P": O, "U": N}.get(name, LENGTH.get(name, AREA))
            self.positions[name] = nn.Parameter(.02 * torch.randn(1, length, d))
        layer = nn.TransformerDecoderLayer(d, 12, 3072, .1, "gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 12, norm=nn.LayerNorm(d))
        self.bos = SIZES[key]
        self.embed = nn.Embedding(self.bos + 1, d)
        self.pos = nn.Parameter(.02 * torch.randn(1, LENGTH[key], d))
        self.readout = nn.Linear(d, self.bos)

    def memory(self, state):
        mem, masked = [], []
        for k in self.fields:
            v = self.features[k](state[k]) + self.positions[k]
            mem.append(v)
            if k == "P":
                valid = state["valid"]
            elif k == "U":
                valid = state["T"] != 0
            elif k in "TCAS":
                valid = valid_positions(k, state["T"], state["valid"])
            else:
                valid = torch.ones(v.shape[:2], device=v.device, dtype=torch.bool)
            masked.append(~valid)
        return torch.cat(mem, 1), torch.cat(masked, 1)

    def decode(self, sequence, memory):
        n = sequence.shape[1]
        x = self.embed(sequence) + self.pos[:, :n]
        causal = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        out = self.decoder(x, memory[0], tgt_mask=causal, memory_key_padding_mask=memory[1])
        return self.readout(out)

    def forward(self, state, target):
        sequence = F.pad(target[:, :-1], (1, 0), value=self.bos)
        return self.decode(sequence, self.memory(state))

    @torch.no_grad()
    def generate(self, state):
        memory = self.memory(state)
        batch = memory[0].shape[0]
        device = memory[0].device
        sequence = torch.full((batch, 1), self.bos, dtype=torch.long, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)
        key = self.key
        if key not in "TZ":
            valid = valid_positions(key, state["T"], state["valid"])
        for i in range(LENGTH[key]):
            if key not in "TZ" and not valid[:, i].any():
                token = sequence.new_zeros(batch)
            else:
                scores = self.decode(sequence, memory)[:, -1]
                if key == "T":
                    if i == 0 or (self.multi and i == 1):
                        scores[:, 0] = -torch.inf
                    if self.multi and i == 0:
                        scores[:, :6] = -torch.inf
                    else:
                        scores[:, 6] = -torch.inf
                if key == "A":
                    if i < PAIRS:
                        scores[:, 2:] = -torch.inf
                    else:
                        scores[:, :2] = -torch.inf
                        scores[:, 2:].masked_fill_(state["T"] == 0, -torch.inf)
                token = scores.argmax(-1)
                if key == "T":
                    token[done] = 0
                    done |= token == 0
                elif key != "Z":
                    token[~valid[:, i]] = 0
            sequence = torch.cat([sequence, token[:, None]], 1)
        return sequence[:, 1:]


def opening_loss(masks, incidence, support, valid):
    """Equation 1. The denominator counts openings across all floors in the batch."""
    associated = torch.bmm(incidence.float(), masks.flatten(2))
    area = support.flatten(2)
    covered = (associated * area).sum(-1) / (area.sum(-1) + 1e-6)
    total = valid.sum()
    world = 1
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(total)
        # DDP averages gradients. Each opening should have equal weight globally.
        world = torch.distributed.get_world_size()
    return ((1 - covered) * valid).sum() * world / total.clamp_min(1)


def objective(key, logits, state, target, images, vq, batch):
    valid = valid_positions(key, state["T"], state["valid"])
    loss = F.cross_entropy(logits[valid], target[valid])
    if key not in "ZCSR":
        return loss
    active = valid[:, ::AREA]
    selected = logits.view(*active.shape, AREA, VOCAB)[active]
    pixels = vq.soft_decode(selected)
    truth = images.reshape(*active.shape, 4, 256, 256)[active]
    loss = loss + F.binary_cross_entropy_with_logits(pixels, truth)
    if key == "R":
        rooms = pixels.new_zeros((*active.shape, 256, 256))
        rooms[active] = pixels[:, 0].sigmoid()
        loss = loss + .1 * opening_loss(rooms, batch["incidence"], batch["support"], state["valid"])
    return loss

"""Staged training and autoregressive decoding."""
from pathlib import Path
import os
import random
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from scipy import ndimage as ndi

from .data import Plans, visual, channels, observed
from .model import (Generator, Tokenizer, ORDER, PAIRS, centers, descriptors,
                    objective)
from .plan import N, aggregate, raster, read_json, save_json, write_floor, save_png
from .assembly import assemble


def load(root, key, multi, device):
    model = Tokenizer() if key == "vq" else Generator(key, multi)
    obj = torch.load(Path(root) / f"{key}.pt", map_location="cpu", weights_only=True)
    if obj["multi"] != multi:
        raise ValueError("Checkpoint and building variant disagree")
    model.load_state_dict(obj["weights"])
    return model.to(device).eval().requires_grad_(False)


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def encode(vq, x):
    return vq.encode(x.reshape(-1, 4, 256, 256)).reshape(x.size(0), -1)


def sample_image(batch, multi):
    key = random.choice("ICSRZ" if multi else "ICSR")
    x = visual(batch, key)
    if x.ndim == 5:
        slot = torch.multinomial((batch["T"] > 0).float(), 1).squeeze(1)
        x = x[torch.arange(len(x), device=x.device), slot]
    return x


def restrict_stairs(prob, inside):
    """Keep one connected shaft within every floor's interior."""
    result = []
    for p, interior in zip(prob.detach().cpu().numpy(), inside.cpu().numpy()):
        allowed = ndi.binary_erosion(interior > 0, iterations=2)
        components, count = ndi.label((p > .5) & allowed)
        if count:
            sizes = np.bincount(components.ravel())[1:]
            result.append(components == 1 + sizes.argmax())
        else:
            result.append(np.zeros_like(allowed))
    return torch.as_tensor(np.stack(result), device=prob.device).float()[:, None]


@torch.no_grad()
def train_state(batch, key, vq, stair):
    # Under RPLAN supervision each building consists of a single annotated floor.
    state = {k: batch[k] for k in ("T", "A", "valid", "P")}
    state["I"] = encode(vq, visual(batch, "I"))
    if key == "Z":
        state["X"] = state["I"]
    elif stair is not None:
        z = stair.generate({"X": state["I"]})
        prior = restrict_stairs(vq.decode(z)[:, 0], batch["I"][:, 2])
        state["Z"] = encode(vq, channels(prior))
    if key in "ASR":
        state["C"] = encode(vq, visual(batch, "C"))
    if key in "SR":
        state["U"] = descriptors(state["A"], centers(batch["masks"].float()), state["P"], state["valid"])
    if key == "R":
        state["S"] = encode(vq, visual(batch, "S"))
    if key in "TA":
        return state, batch[key], None
    x = visual(batch, key)
    return state, encode(vq, x), x


def train(args):
    distributed = int(os.getenv("WORLD_SIZE", "1")) > 1
    rank = int(os.getenv("RANK", "0"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    world = dist.get_world_size() if distributed else 1
    if args.batch % world:
        raise ValueError("Global batch must be divisible by world size")
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    dataset = Plans(args.data)
    multi = dataset.multi
    sampler = DistributedSampler(dataset, seed=args.seed) if distributed else None
    loader = DataLoader(dataset, batch_size=args.batch // world, sampler=sampler, shuffle=sampler is None,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    stages = ["vq", *(ORDER if multi else ORDER[1:])]
    if args.stage != "all":
        if args.stage not in stages:
            raise ValueError("Z is only trained in the multi-story variant")
        stages = [args.stage]
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        train_stage(stage, loader, sampler, multi, args, device, rank)
        if distributed:
            dist.barrier()
    if distributed:
        dist.destroy_process_group()


def train_stage(key, loader, sampler, multi, args, device, rank):
    pretrain = key == "vq"
    vq = None if pretrain else load(args.out, "vq", multi, device)
    stair = load(args.out, "Z", True, device) if multi and key in ORDER[1:] else None
    model = (Tokenizer() if pretrain else Generator(key, multi)).to(device).train()
    net = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None) if sampler else model
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    epochs = args.epochs or (50 if pretrain else 200)
    total = epochs * len(loader)
    warmup = max(1, int(.05 * total))
    if pretrain:
        schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=.5)
    else:
        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            return max(0., (total-step) / max(1, total-warmup))
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    for epoch in range(epochs):
        if sampler:
            sampler.set_epoch(epoch)
        running = 0.
        for batch in loader:
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            if pretrain:
                loss = net(sample_image(batch, multi))
            else:
                state, target, images = train_state(batch, key, vq, stair)
                loss = objective(key, net(state, target), state, target, images, vq, batch)
            loss.backward()
            opt.step()
            running += loss.item()
            if not pretrain:
                schedule.step()
        if pretrain:
            schedule.step()
        if rank == 0:
            print(key, epoch + 1, running / len(loader), flush=True)
            torch.save(dict(multi=multi, weights=model.state_dict(), epoch=epoch+1), args.out / f"{key}.pt")


def resolve(masks, center_masks, types, inside, shaft):
    """One owner per interior pixel, with fixed stair and one seed per room."""
    start = int(types[0] == 6)
    available = inside.astype(bool) & ~shaft
    scores = masks[start:len(types)].copy()
    scores[:, ~available] = -np.inf
    labels = np.where(available, scores.argmax(0) + start + 1, 0).astype(np.uint8)
    free = available.copy()
    for i, score in enumerate(scores):
        heat = center_masks[i+start] + score
        anchor = np.where(free, heat, -np.inf).argmax()
        if not free.flat[anchor]:
            raise ValueError("Not enough interior pixels for predicted rooms")
        free.flat[anchor] = False
        labels.flat[anchor] = i + start + 1
    labels[shaft] = 1
    return labels


@torch.no_grad()
def predict(source, out, checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = read_json(source / "building.json")
    fields = ("directory", "base_y", "top_y", "cut_y", "slice_xz", "polygon", "openings")
    floors = [{k: f[k] for k in fields} for f in meta["floors"]]
    multi = len(floors) > 1
    vq = load(checkpoint, "vq", multi, device)
    features = [observed(raster(f["polygon"]), f["openings"]) for f in floors]
    state = {k: torch.as_tensor(np.stack([f[k] for f in features]), device=device) for k in ("valid", "P")}
    state["I"] = encode(vq, channels(torch.as_tensor(np.stack([f["I"] for f in features]), device=device)))
    shaft = np.zeros((256, 256), bool)
    if multi:
        x = torch.as_tensor(aggregate([f["I"] for f in features]), device=device)[None]
        z = load(checkpoint, "Z", True, device).generate({"X": encode(vq, channels(x))})
        prior = restrict_stairs(vq.decode(z)[:, 0], x[:, 2])
        if not prior.any():
            raise ValueError("No shared stairwell predicted inside the common footprint")
        shaft = prior[0, 0].cpu().numpy().astype(bool)
        state["Z"] = encode(vq, channels(prior)).expand(len(floors), -1)
    for k in "TCASR":
        state[k] = load(checkpoint, k, multi, device).generate(state)
        if k == "C":
            center_masks = vq.decode(state[k])[:, 0].reshape(len(floors), N, 256, 256)
        if k == "A":
            state["U"] = descriptors(state[k], centers(center_masks), state["P"], state["valid"])
    masks = vq.decode(state["R"])[:, 0].reshape(len(floors), N, 256, 256)
    out.mkdir(parents=True, exist_ok=True)
    save_png(out / "stair.png", shaft * 255)
    for i, floor in enumerate(floors):
        types = [k for k in state["T"][i].tolist() if k]
        ids = resolve(masks[i].cpu().numpy(), center_masks[i].cpu().numpy(), types, features[i]["I"][2], shaft)
        write_floor(out, floor, ids, types)
        a = state["A"][i].cpu().numpy()
        rr = np.zeros((N, N), int)
        rr[np.triu_indices(N, 1)] = a[:PAIRS]
        floor["predicted_adjacency"] = (rr + rr.T)[:len(types), :len(types)].tolist()
        floor["predicted_opening_room_ids"] = (a[PAIRS:PAIRS+len(floor["openings"])] - 1).tolist()
    result = dict(id=meta["id"], frame=meta["frame"], floors=floors)
    save_json(out / "building.json", result)
    assemble(out, result, shell=source / "shell.glb")

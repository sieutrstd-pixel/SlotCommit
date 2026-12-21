"""Train either policy on four-frame clips, with optional torchrun DDP."""

import argparse
import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from .checkpoints import load_model
from .config import POLICIES, RECIPES
from .data import loader
from .losses import ssc
from .model import VideoSlots


def learning_rate(recipe, step):
    if step < 2500:
        return recipe.lr * step / 2500
    progress = (step - 2500) / (recipe.steps - 2500)
    if recipe.ytvis:
        return recipe.lr * 0.5**progress
    return recipe.lr * (0.001 + 0.999 * (1 + math.cos(math.pi * progress)) / 2)


def training_seed(args):
    if args.seed is not None:
        return args.seed
    default = RECIPES[args.dataset].seed
    if args.resume:
        path = args.resume.with_name("config.json")
        if path.is_file():
            config = json.loads(path.read_text())
            if (config.get("method"), config.get("dataset")) == (args.model, args.dataset):
                return config.get("seed", default)
    return default


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit(args, device, rank, world):
    recipe = RECIPES[args.dataset]
    stop = args.steps or recipe.steps
    if args.batch_size % world or args.batch_size < world:
        raise ValueError("Global batch size must be a positive multiple of the world size")
    if not 0 < stop <= recipe.steps:
        raise ValueError("Steps must lie within the training schedule")
    seed = training_seed(args)
    seed_all(seed)
    model = VideoSlots(recipe, pretrained=not (args.resume or args.backbone_from))
    if args.backbone_from:
        source, _ = load_model(recipe, args.model, args.backbone_from)
        model.backbone.load_state_dict(source.backbone.state_dict())
        del source
        seed_all(seed)
    model.to(device).train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=recipe.lr)
    step = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved.get("dataset") != args.dataset or saved.get("method") != args.model:
            raise ValueError(
                "Resume requires a checkpoint from this trainer with the same dataset and policy"
            )
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        del saved
        if step >= stop:
            raise ValueError("--steps is the total target step and must exceed the saved step")
    network = model
    if world > 1:
        network = DistributedDataParallel(model, device_ids=[device.index])
        seed_all(seed + rank)
    batches = loader(
        args.data, recipe, train=True, batch_size=args.batch_size // world, workers=args.workers
    )
    options = dict(
        method=args.model,
        dataset=args.dataset,
        global_batch=args.batch_size,
        world_size=world,
        recipe={k: v for k, v in asdict(recipe).items() if k != "seed"},
    )
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        config = {**options, "seed": seed}
        temp = args.out / "config.tmp"
        temp.write_text(json.dumps(config, indent=2) + "\n")
        temp.replace(args.out / "config.json")
    while step < stop:
        before = step
        for batch in batches:
            lr = learning_rate(recipe, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not recipe.ytvis):
                outputs = network(batch["video"].to(device, non_blocking=True))
                rec = F.mse_loss(outputs["reconstruction"], outputs["target"])
                gates = outputs["gate"] if args.model == "slotcommit" else None
                contrast = ssc(outputs["slots"], gates)
                loss = rec + 0.5 * contrast
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.05, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if rank == 0 and (step == 1 or step % 100 == 0 or step == stop):
                print(
                    f"step={step} lr={lr:.6g} rec={rec.item():.5f} ssc={contrast.item():.5f}",
                    flush=True,
                )
            del outputs, gates, loss, rec, contrast
            if rank == 0 and (step % args.save_every == 0 or step == stop):
                temp = args.out / "last.tmp"
                torch.save(
                    dict(
                        **options,
                        step=step,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                    ),
                    temp,
                )
                temp.replace(args.out / "last.pth")
            if step == stop:
                break
        if step == before:
            raise RuntimeError("No full training batch. Check the dataset and batch size.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=POLICIES)
    parser.add_argument("--dataset", required=True, choices=RECIPES)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int, default=64, help="Global batch across all ranks")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, help="Stop early without rescaling the LR schedule")
    parser.add_argument("--save-every", type=int, default=2500)
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--resume", type=Path, help="Resume a checkpoint written by this trainer")
    init.add_argument("--backbone-from", type=Path, help="Use only the frozen DINOv2 weights")
    args = parser.parse_args()
    if args.save_every < 1 or (args.steps is not None and args.steps < 1):
        parser.error("Step counts must be positive")
    target = args.out / "last.pth"
    if (args.out / "manifest.json").exists():
        parser.error("Choose a training directory outside the released checkpoints")
    if target.exists() and (not args.resume or target.resolve() != args.resume.resolve()):
        parser.error("Choose a new output directory or resume its own last.pth")
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        fit(args, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Evaluate a checkpoint on full validation videos."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoints import digest, load_model
from .config import POLICIES, RECIPES
from .data import loader
from .metrics import counts, entry_metrics, general, summarize


@torch.inference_mode()
def evaluate(model, batches, device, protocol="both", seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.eval()
    videos, events, residents = [], [], []
    seen = set()
    for batch in batches:
        vid = batch["id"][0]
        if vid in seen:
            raise ValueError(f"Duplicate video {vid}")
        seen.add(vid)
        gt = batch["gt"][0].to(device)
        out = model(batch["video"].to(device))
        side = model.recipe.resolution // 14
        masks = out["masks"][0].unflatten(-1, (side, side))
        pred = F.interpolate(
            masks, size=gt.shape[-2:], mode="bilinear", align_corners=False
        ).argmax(1)
        attention = out["attention"][0].float().mean(-1).cpu().numpy()
        del out, masks
        if not np.allclose(attention.sum(1), 1, atol=2e-4):
            raise ValueError(f"Invalid slot attention for {vid}")
        ids, inter, area, slots = counts(pred, gt, model.recipe.slots)
        row = {"video": vid, "frames": len(pred)}
        if protocol in ("general", "both"):
            row.update(general(inter, area, slots))
        if protocol in ("entry", "both"):
            e, r = entry_metrics(vid, ids, inter, area, slots, attention)
            events.extend(e)
            residents.extend(r)
        videos.append(row)
        if len(videos) % 50 == 0:
            print(f"{len(videos)} videos", flush=True)
    return summarize(videos, events, residents, protocol), videos, events, residents


def run(
    recipe,
    method,
    checkpoint,
    data_root,
    output,
    protocol="both",
    seed=42,
    device="cuda",
    workers=0,
):
    model, step = load_model(recipe, method, checkpoint)
    batches = loader(data_root, recipe, workers=workers)
    metrics, videos, events, residents = evaluate(model.to(device), batches, device, protocol, seed)
    if (metrics["videos"], metrics["frames"]) != (recipe.videos, recipe.frames):
        raise ValueError(f"Incomplete validation split: {metrics}")
    result = dict(
        method=method,
        dataset=recipe.dataset,
        step=step,
        sha256=digest(checkpoint),
        protocol=protocol,
        **metrics,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = {"seed": seed, "workers": workers, "device": str(device)}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name, rows in (("videos", videos), ("events", events), ("residents", residents)):
        if rows:
            with (output / f"{name}.jsonl").open("w") as stream:
                for row in rows:
                    print(json.dumps(row, allow_nan=False), file=stream)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=RECIPES)
    parser.add_argument("--model", required=True, choices=(*POLICIES, "slotcontrast"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", choices=("general", "entry", "both"), default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker interleaving changes the evaluation RNG order",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a new or empty output directory")
    run(
        RECIPES[args.dataset],
        args.model,
        args.checkpoint,
        args.data,
        args.out,
        args.protocol,
        args.seed,
        args.device,
        args.workers,
    )


if __name__ == "__main__":
    main()

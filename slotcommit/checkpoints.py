"""Strict import of released SlotContrast and original training checkpoints."""

import hashlib
import json
from pathlib import Path, PosixPath

import torch

from .model import VideoSlots


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _key(name):
    prefixes = {
        "stage_modules.encoder.base.backbone.": "backbone.",
        "stage_modules.encoder.proj.": "projection.",
        "stage_modules.init.slots": "initial_slots",
        "stage_modules.recurrent.inner_graph.stage_modules.grouper.": "corrector.",
        "stage_modules.recurrent.inner_graph.stage_modules.predictor.net.blocks.0.": "predictor.",
        "stage_modules.decode.": "decoder.",
        "encoder.module.backbone.model.": "backbone.",
        "encoder.module.output_transform.layers.": "projection.",
        "initializer.slots": "initial_slots",
        "processor.module.corrector.": "corrector.",
        "processor.module.predictor.blocks.0.": "predictor.",
        "decoder.module.": "decoder.",
    }
    for prefix, replacement in prefixes.items():
        if name.startswith(prefix):
            name = replacement + name[len(prefix) :]
            break
    return (
        name.replace("predictor.self_attn.", "predictor.")
        .replace("corrector.mlp.layers.0.", "corrector.norm_mlp.")
        .replace("corrector.mlp.layers.1.", "corrector.mlp.0.")
        .replace("corrector.mlp.layers.3.", "corrector.mlp.2.")
        .replace("decoder.mlp.layers.", "decoder.mlp.")
    )


def load_model(recipe, method, checkpoint):
    external = method == "slotcontrast"
    checkpoint = Path(checkpoint)
    manifest = checkpoint.with_name("manifest.json")
    if manifest.is_file() and checkpoint.name == "last.pth":
        metadata = json.loads(manifest.read_text())
        if (metadata["dataset"], metadata["method"]) != (recipe.dataset, method):
            raise ValueError("Dataset or method differs from the checkpoint manifest")
        if digest(checkpoint) != metadata["sha256"]:
            raise ValueError("Checkpoint does not match manifest.json")
    with torch.serialization.safe_globals([PosixPath]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key, expected in (("method", method), ("dataset", recipe.dataset)):
        if key in saved and saved[key] != expected:
            raise ValueError(f"Checkpoint {key} is {saved[key]}, expected {expected}")
    state = saved["state_dict" if external else "model"]
    weights = {_key(k): value for k, value in state.items()}
    if len(weights) != len(state):
        raise ValueError("Ambiguous checkpoint keys")
    model = VideoSlots(recipe, external=external)
    model.load_state_dict(weights, strict=True)
    return model.eval(), int(saved["global_step" if external else "step"])

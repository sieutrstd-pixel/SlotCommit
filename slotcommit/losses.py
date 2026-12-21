"""Uniform and learned-onset slot-slot contrastive objectives."""

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F


def commitment(gates):
    """Prefix OR in the forward pass, differentiable product in the backward pass."""
    return 1 - torch.cumprod(1 - gates.float(), dim=1)


def ssc(slots, gates=None, temperature=0.1):
    """Use gates=None for matched uniform SSC. Slots have shape [B,T,K,D]."""
    if slots.size(1) < 2:
        raise ValueError("SSC needs at least two frames")
    if dist.is_initialized() and dist.get_world_size() > 1:
        slots = torch.cat(all_gather(slots))
        if gates is not None:
            gates = torch.cat(all_gather(gates))
    x = F.normalize(slots, dim=-1).permute(1, 2, 0, 3).flatten(1, 2)
    logits = torch.einsum("tmc,tnc->tmn", x[:-1], x[1:]) / temperature
    if gates is None:
        targets = torch.eye(logits.size(1), device=logits.device, dtype=logits.dtype)
        return F.cross_entropy(logits, targets.expand_as(logits))
    costs = -F.log_softmax(logits, dim=1).diagonal(dim1=1, dim2=2)
    previous = commitment(gates)[:, :-1].permute(1, 2, 0).flatten(1, 2)
    # Disabled terms send no direct gate gradient. Every slot remains a candidate.
    enabled = torch.where(previous > 0.5, costs, 0.0)
    return (enabled * previous).mean()

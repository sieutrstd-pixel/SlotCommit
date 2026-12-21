"""Recurrent video slots. The two training policies share this entire forward pass."""

from math import sqrt

import timm
import torch
from torch import nn
from torch.nn import functional as F

from .config import Recipe


class ActivityGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim + 1, dim), nn.ReLU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, 2.0)

    def forward(self, evidence, mass):
        inputs = torch.cat((evidence, mass.unsqueeze(-1).to(evidence.dtype)), dim=-1)
        logits = self.mlp(inputs).squeeze(-1)
        score = logits.float()
        if self.training:
            u = torch.rand_like(score).clamp_(1e-6, 1 - 1e-6)
            score = score + (u.log() - torch.log1p(-u))
        p = score.sigmoid()
        return ((p > 0.5).float() + (p - p.detach())).to(logits.dtype)


class SlotCorrector(nn.Module):
    def __init__(self, dim, *, aligned, external):
        super().__init__()
        self.aligned = aligned
        self.scale = dim**-0.5
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_features = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.ReLU() if aligned else nn.GELU(), nn.Linear(4 * dim, dim)
        )
        self.gate = None if external else ActivityGate(dim)

    def forward(self, slots, features, iterations):
        features = self.norm_features(features)
        keys, values = self.to_k(features), self.to_v(features)
        gate = None
        for _ in range(iterations):
            normalized = self.norm_slots(slots)
            q = self.to_q(normalized)
            if self.aligned:
                slots = normalized
                logits = torch.einsum("bkd,bnd->bkn", q, keys) * self.scale
            else:
                logits = torch.einsum("bkd,bnd->bkn", q * self.scale, keys)
            attention = logits.softmax(dim=1)
            if self.aligned:
                weights = attention + 1e-8
                weights = weights / weights.sum(-1, keepdim=True)
            else:
                weights = attention / (attention.sum(-1, keepdim=True) + 1e-8)
            if self.gate is not None:
                # Ownership remains stochastic at evaluation, as in training.
                weights = weights * F.gumbel_softmax(logits, hard=True, dim=1)
            evidence = torch.einsum("bkn,bnd->bkd", weights, values)
            if self.gate is not None:
                gate = self.gate(evidence, weights.sum(-1))
            slots = self.gru(evidence.flatten(0, 1), slots.flatten(0, 1)).view_as(slots)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, attention, gate


class Predictor(nn.Module):
    """Single pre-norm transformer block with four attention heads."""

    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        bound = sqrt(3 / dim)
        nn.init.uniform_(self.qkv.weight, -bound, bound)
        nn.init.zeros_(self.qkv.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.linear1 = nn.Linear(dim, 4 * dim)
        self.linear2 = nn.Linear(4 * dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, slots):
        b, k, dim = slots.shape
        q, key, value = [
            x.reshape(b, k, 4, dim // 4).transpose(1, 2).reshape(b * 4, k, dim // 4)
            for x in self.qkv(self.norm1(slots)).chunk(3, dim=-1)
        ]
        # SlotContrast divides by the inverse square root of the head width.
        scores = torch.bmm(q / ((dim // 4) ** -0.5), key.transpose(1, 2))
        context = scores.softmax(-1) @ value
        context = context.reshape(b, 4, k, dim // 4).transpose(1, 2).reshape(b, k, dim)
        slots = slots + self.out_proj(context)
        return slots + self.linear2(F.relu(self.linear1(self.norm2(slots))))


class Decoder(nn.Module):
    def __init__(self, dim, features, patches):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, features + 1),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        self.pos_emb = nn.Parameter(torch.randn(1, 1, patches, dim) * dim**-0.5)

    def forward(self, slots, gate):
        decoded = self.mlp(slots.unsqueeze(2) + self.pos_emb)
        features, logits = decoded.split((decoded.shape[-1] - 1, 1), dim=-1)
        masks = logits.softmax(dim=1)
        if gate is not None:
            masks = masks * gate[:, :, None, None]
        return (features * masks).sum(1), masks.squeeze(-1)


class VideoSlots(nn.Module):
    """Input [B,T,3,H,W]. Slot identities persist within each forward call."""

    def __init__(self, recipe: Recipe, *, pretrained=False, external=False):
        super().__init__()
        self.recipe = recipe
        self.backbone = timm.create_model(
            recipe.backbone,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=not (external and recipe.ytvis),
        )
        if external:
            self.backbone.norm = nn.Identity()
        self.backbone.requires_grad_(False).eval()
        width, dim = self.backbone.num_features, recipe.dim
        self.projection = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, dim)
        )
        self.initial_slots = nn.Parameter(torch.empty(1, recipe.slots, dim))
        if recipe.ytvis or external:
            nn.init.normal_(self.initial_slots, std=dim**-0.5)
        else:
            nn.init.trunc_normal_(self.initial_slots, std=0.02)
        self.corrector = SlotCorrector(dim, aligned=recipe.ytvis or external, external=external)
        self.predictor = Predictor(dim)
        self.decoder = Decoder(dim, width, (recipe.resolution // 14) ** 2)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode(self, video):
        # Reconstruction targets are block 12 patch tokens before final LayerNorm.
        vit = self.backbone
        x = vit.patch_embed(video.flatten(0, 1))
        x = vit.norm_pre(vit.patch_drop(vit._pos_embed(x)))
        return vit.blocks(x)[:, vit.num_prefix_tokens :].unflatten(0, video.shape[:2])

    def forward(self, video):
        targets = self.encode(video)
        features = self.projection(targets)
        slots = self.initial_slots.expand(len(video), -1, -1)
        states, attentions, gates = [], [], []
        for t, frame in enumerate(features.unbind(1)):
            if t:
                slots = self.predictor(slots)
            slots, attention, gate = self.corrector(slots, frame, 2 if t else 3)
            states.append(slots)
            attentions.append(attention)
            if gate is not None:
                gates.append(gate)
        states = torch.stack(states, 1)
        gates = torch.stack(gates, 1) if gates else None
        recon, masks = self.decoder(
            states.flatten(0, 1), None if gates is None else gates.flatten(0, 1)
        )
        return {
            "slots": states,
            "gate": gates,
            "attention": torch.stack(attentions, 1),
            "masks": masks.unflatten(0, video.shape[:2]),
            "reconstruction": recon.view_as(targets),
            "target": targets,
        }

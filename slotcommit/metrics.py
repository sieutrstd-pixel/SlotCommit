"""Whole-video and entry-event metrics computed from the same hard masks."""

import numpy as np
import torch
from torch.nn import functional as F


def counts(pred, gt, slots):
    """Return [frame,slot,object] intersections and per-frame mask areas."""
    if gt.ndim == 3:
        labels = int(gt.max()) + 1
        gt = F.one_hot(gt.long(), labels).permute(0, 3, 1, 2)[:, 1:]
        ids = np.arange(1, labels)
    else:
        # YTVIS has overlapping instance channels and no background channel.
        ids = np.arange(gt.shape[1])
    objects = gt.flatten(2).float()
    masks = F.one_hot(pred.flatten(1), slots).transpose(1, 2).float()
    intersections = torch.bmm(masks, objects.transpose(1, 2))
    inter = intersections.double().cpu().numpy()
    area = objects.sum(2).double().cpu().numpy()
    slot_area = masks.sum(2).double().cpu().numpy()
    valid = area.sum(0) > 0
    return ids[valid], inter[:, :, valid], area[:, valid], slot_area


def general(inter, area, slot_area):
    if not area.shape[1]:
        return {}
    table = inter.sum(0)
    n = table.sum()
    pairs = (table * (table - 1)).sum()
    a, b = table.sum(0), table.sum(1)
    rows, cols = (a * (a - 1)).sum(), (b * (b - 1)).sum()
    expected = rows * cols / max(1, n * (n - 1))
    denom = (rows + cols) / 2 - expected
    ari = (pairs - expected) / denom if denom else 1.0
    union = slot_area.sum(0)[:, None] + area.sum(0) - table
    return {"vFG-ARI": float(ari), "vmBO": float((table / union).max(0).mean())}


def first_binding(iou, visible, obj, entry):
    valid = (iou[:, :, obj] > 0.3) & (iou.argmax(-1) == obj) & visible[:, obj, None]
    for t in range(entry, len(iou) - 2):
        slots = np.flatnonzero(valid[t : t + 3].all(0))
        if len(slots):
            return t, int(slots[np.argmax(iou[t, slots, obj])])
    return None, None


def entry_metrics(video_id, ids, inter, area, slot_area, attention):
    """Return one row per entrant and per continuously visible resident."""
    union = slot_area[:, :, None] + area[:, None] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    visible = area >= 32
    first = np.where(visible.any(0), visible.argmax(0), len(area))
    idle = (slot_area / slot_area.sum(1, keepdims=True) < 0.02) & (attention < 0.02)
    events, residents = [], []
    for j, obj in enumerate(ids):
        entry = int(first[j])
        identity = {"video": video_id, "object": int(obj)}
        if visible[:, j].all():
            residents.append({**identity, "resident_iou": float(iou[:, :, j].mean(0).max())})
        if not 2 <= entry < len(area):
            continue
        t, k = first_binding(iou, visible, j, entry)
        row = dict(
            identity,
            entry=entry,
            binding_frame=t,
            slot=k,
            acquired=int(k is not None),
            idle_acquired=int(k is not None and idle[entry - 1, k]),
        )
        end = entry + 3
        if end >= len(area) or not visible[entry : end + 1, j].all():
            row["excluded_from_endpoint"] = "incomplete entrant window"
        elif not visible[: end + 1].all(0).any():
            row["excluded_from_endpoint"] = "no continuous resident"
        else:
            row["entrant_iou"] = float(iou[end, :, j].max())
        events.append(row)
    return events, residents


def summarize(videos, events, residents, protocol):
    def mean(rows, key):
        values = [r[key] for r in rows if key in r]
        return float(np.mean(values) * 100) if values else None

    result = {"videos": len(videos), "frames": sum(v["frames"] for v in videos)}
    if protocol in ("general", "both"):
        result.update({k: mean(videos, k) for k in ("vFG-ARI", "vmBO")})
    if protocol in ("entry", "both"):
        result.update(
            entrants=len(events),
            windows=sum("entrant_iou" in e for e in events),
            residents=len(residents),
            acquisition_rate=mean(events, "acquired"),
            idle_acquisition=mean(events, "idle_acquired"),
            entrant_iou=mean(events, "entrant_iou"),
            resident_iou=mean(residents, "resident_iou"),
        )
    return result

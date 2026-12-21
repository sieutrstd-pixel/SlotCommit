# Using SlotCommit

Run the following commands from the repository root after [setup](../README.md#setup).

## Data layout

Set `DATA` to the parent directory of the shards. Training only reads RGB. Evaluation requires RGB and instance masks.

```text
$DATA/
  movi_c/movi_c-{train,validation}-NNNNNN.tar
  movi_e/movi_e-{train,validation}-NNNNNN.tar
  ytvis2021_resized/ytvis-{train,validation}-NNNNNN.tar
```

Shard numbers start at 000000. Each MOVi dataset uses 305 training and 8 validation shards. YTVIS uses 84 training shards. Following the SlotContrast loader, YTVIS validation uses the first 21 complete shards (210 videos). The loader preserves overlapping instance channels. MOVi uses integer segmentations with background ID zero.

## Download all checkpoints

Use the GitHub CLI to download all six files into the checkpoint directories.

```bash
for dataset in movi_c movi_e ytvis; do
  for model in matched-ssc slotcommit; do
    gh release download v1.0.0 --repo sieutrstd-pixel/SlotCommit \
      --pattern "$model-$dataset.pth" \
      --output "checkpoints/$model/$dataset/last.pth" || exit 1
  done
done
```

## Evaluate checkpoints

The evaluator checks each released `last.pth` against the SHA-256 digest in its adjacent `manifest.json`. Use a fresh output directory.

```bash
for dataset in movi_c movi_e ytvis; do
  for model in matched-ssc slotcommit; do
    python -m slotcommit.evaluate --dataset "$dataset" --model "$model" \
      --data "$DATA" --checkpoint "checkpoints/$model/$dataset/last.pth" \
      --protocol both --out "runs/replay/$dataset/$model" || exit 1
  done
done
```

For the external comparison, download the [official SlotContrast weights](https://huggingface.co/annamanasyan/slotcontrast/tree/main) separately. The files are named `movi_c.ckpt`, `movi_e.ckpt` and `ytvis.ckpt`.

```bash
python -m slotcommit.evaluate --model slotcontrast --dataset ytvis \
  --data "$DATA" --checkpoint /path/to/ytvis.ckpt \
  --protocol both --out runs/eval/slotcontrast/ytvis
```

By default, `--protocol both` computes both sets of metrics from the same predictions. All models process one full video at a time in FP32. The default settings fix the video order and random draws for token ownership.

- `general` reports video foreground ARI (vFG-ARI) and video mean best overlap (vmBO). Each video has equal weight. vmBO matches each object to its best slot using IoU pooled over space and time.
- `entry` reports acquisition rate, idle acquisition, entrant IoU and resident IoU. The definitions below apply to all models, including SlotContrast.

The evaluator writes run settings to `config.json`, aggregate scores to `metrics.json` and per-video scores to `videos.jsonl`. Entry evaluation adds `events.jsonl` and `residents.jsonl`. Per-example scores are fractions. The evaluator checks video and frame counts and refuses to overwrite an existing result directory.

### Entry protocol

Frames are zero-indexed. An object is visible at 32 or more mask pixels on the evaluation grid. An entrant first reaches that threshold at frame e ≥ 2. Binding requires the same slot to achieve IoU > 0.3 for three consecutive visible frames with the entrant as its highest-IoU foreground object. At the earliest qualifying start, ties between eligible slots are resolved by the highest starting IoU.

| Metric | Definition | Denominator |
|---|---|---|
| Acquisition rate | Sustained binding anywhere from e onward | All entrants |
| Idle acquisition | Sustained binding from a slot with hard decoder area and mean competitive attention both below 2% at e−1 | All entrants |
| Entrant IoU | Best slot IoU at e+3, including unbound entrants | Entrants visible from e through e+3 with at least one resident visible from frame 0 through e+3 |
| Resident IoU | Largest temporal mean IoU achieved by one fixed slot | Objects visible throughout the video |

Idle describes low measured utilization at one frame. A previously active slot can qualify. On YTVIS, first annotation can differ from physical entry and unannotated content may occupy a slot. Interpret these event measurements descriptively. Resident IoU measures whole-video quality and does not isolate disruption at entry.

## Training options

Training uses frozen DINOv2 features and needs CUDA. The default initialization downloads the pretrained backbone via timm. For offline training add `--backbone-from checkpoints/slotcommit/movi_c/last.pth` to the corresponding SlotCommit MOVi-C command. Choose the matching method and dataset for other runs. Only the frozen backbone is reused.

```bash
python -m slotcommit.train --model slotcommit --dataset movi_c \
  --data "$DATA" --out runs/train/slotcommit/movi_c

python -m slotcommit.train --model matched-ssc --dataset movi_e \
  --data "$DATA" --out runs/train/matched-ssc/movi_e

torchrun --standalone --nproc_per_node=4 -m slotcommit.train \
  --model slotcommit --dataset ytvis --data "$DATA" --batch-size 64 \
  --out runs/train/slotcommit/ytvis
```

Use either model name with any dataset. The shared [recipes](../slotcommit/config.py) fix the architecture and schedule. `--batch-size` is global, so four ranks at 64 use 16 clips each. The trainer gathers negatives across ranks for both policies. Use `--workers` to control loaders per rank. Changing global batch size changes the contrastive pool.

| Dataset | Backbone | Resolution | Slots | Slot width | Steps | Peak LR | Precision |
|---|---|---:|---:|---:|---:|---:|---|
| MOVi-C | ViT-S/14 | 336 | 11 | 64 | 100k | 0.0004 | BF16 autocast |
| MOVi-E | ViT-B/14 | 336 | 15 | 128 | 300k | 0.0004 | BF16 autocast |
| YTVIS 2021 | ViT-B/14 | 518 | 7 | 64 | 100k | 0.0008 | FP32 |

Adam uses 2,500 warmup steps and gradient clipping at 0.05. MOVi uses cosine decay and YTVIS uses exponential decay. The loss is feature MSE plus 0.5 times SSC with temperature 0.1. Both policies average over all transition-slot pairs, including disabled terms as zeros. The [loss function](../slotcommit/losses.py) masks disabled terms before multiplying by the differentiable prefix OR.

The trainer saves `config.json` and atomically replaces `last.pth` every 2,500 steps and at completion. Use `--steps 2 --batch-size 2 --workers 0` for a small smoke run. Resume a run created by this trainer by repeating the command with `--resume runs/train/slotcommit/movi_c/last.pth` and an increased total step target. Resume restores model, optimizer and step. It restarts the input stream. Evaluate a saved checkpoint with the same evaluation command as above.

## Python API

See the [Python inference example](../README.md#python-api) in the main README.

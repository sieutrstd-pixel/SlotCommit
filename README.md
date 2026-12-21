# SlotCommit

**Learning When Temporal Consistency Should Begin in Video Object-Centric Learning**

ICLR 2027 · [OpenReview](https://openreview.net/forum?id=i0Au2NJZgv) · [Checkpoints](#checkpoints) · [Python API](#python-api) · [Citation](#citation)

Stronger slot–slot contrastive learning (SSC) improves representations of objects already in view but makes it harder to represent newly appearing objects, even when idle slots are available.

**SlotCommit** learns when SSC should begin for each slot. A learned gate controls whether the slot contributes to reconstruction. Its first activation commits the slot, and its own SSC loss starts on the following transition. That first enabled loss also trains the gate through commitment. **Matched-SSC** uses the same architecture and applies SSC to every slot from the first transition.

| MOVi-C | YouTube-VIS 2021 |
|:---:|:---:|
| [![Two objects enter from the right. SSC reuses the pink slot for one entrant. Learned-onset SSC activates the blue and yellow slots, one for each entrant.](docs/figures/slot-recruitment.png)](docs/figures/slot-recruitment.png) | [![A sequence of two people and a sea lion with ground truth and masks for all matched foreground objects under SSC and learned-onset SSC.](docs/figures/slot-recruitment-ytvis.png)](docs/figures/slot-recruitment-ytvis.png) |

## Setup

Use Python 3.10+ and PyTorch with CUDA. Prepare the datasets using the [SlotContrast instructions](https://github.com/martius-lab/slotcontrast/tree/main/data).

```bash
python -m pip install -e .
export DATA=/path/to/datasets
```

## Checkpoints

Download a checkpoint and save it as `checkpoints/<model>/<dataset>/last.pth`, or [download all six](docs/usage.md#download-all-checkpoints).

| Dataset | Model | vFG-ARI | vmBO | Idle acq. | Checkpoint |
|---|---|---:|---:|---:|---|
| MOVi-C | Matched-SSC | 74.2 | 33.4 | 26.1 | [Download](https://github.com/sieutrstd-pixel/SlotCommit/releases/download/v1.0.0/matched-ssc-movi_c.pth) |
| MOVi-C | SlotCommit | 80.0 | 37.8 | 52.8 | [Download](https://github.com/sieutrstd-pixel/SlotCommit/releases/download/v1.0.0/slotcommit-movi_c.pth) |
| MOVi-E | Matched-SSC | 84.9 | 30.5 | 13.6 | [Download](https://github.com/sieutrstd-pixel/SlotCommit/releases/download/v1.0.0/matched-ssc-movi_e.pth) |
| MOVi-E | SlotCommit | 85.6 | 31.9 | 21.9 | [Download](https://github.com/sieutrstd-pixel/SlotCommit/releases/download/v1.0.0/slotcommit-movi_e.pth) |
| YouTube-VIS 2021 | Matched-SSC | 40.8 | 33.9 | 4.1 | [Download](https://github.com/sieutrstd-pixel/SlotCommit/releases/download/v1.0.0/matched-ssc-ytvis.pth) |
| YouTube-VIS 2021 | SlotCommit | 43.9 | 37.1 | 17.4 | [Download](https://github.com/sieutrstd-pixel/SlotCommit/releases/download/v1.0.0/slotcommit-ytvis.pth) |

Scores are for individual checkpoints. See the [paper](https://openreview.net/forum?id=i0Au2NJZgv) for averages across runs and the [entry protocol](docs/usage.md#entry-protocol) for metric definitions. On YouTube-VIS, entry refers to first annotated visibility.

## Evaluation

```bash
python -m slotcommit.evaluate --model slotcommit --dataset movi_c \
  --data "$DATA" --checkpoint checkpoints/slotcommit/movi_c/last.pth \
  --protocol both --out runs/eval/slotcommit/movi_c
```

To run a single protocol, use `--protocol general` for video segmentation or `--protocol entry` for entrant and resident metrics. The evaluator also supports [official SlotContrast checkpoints](docs/usage.md#evaluate-checkpoints).

## Python API

Run SlotCommit on the first MOVi-C validation video using the checkpoint above.

```python
import os
import torch
from slotcommit import RECIPES
from slotcommit.checkpoints import load_model
from slotcommit.data import loader

recipe = RECIPES["movi_c"]
model, _ = load_model(recipe, "slotcommit", "checkpoints/slotcommit/movi_c/last.pth")
model = model.cuda().eval()
video = next(iter(loader(os.environ["DATA"], recipe)))["video"]

with torch.inference_mode():
    output = model(video.cuda())

slots = output["slots"]          # [B, T, K, D]
masks = output["masks"]          # [B, T, K, patches]
attention = output["attention"]  # [B, T, K, patches]
activity = output["gate"]        # [B, T, K], None for SlotContrast
```

To use this checkpoint on your own video, replace `video` with an ImageNet-normalized RGB tensor of shape `[B, T, 3, 336, 336]`.

## Training

```bash
python -m slotcommit.train --model slotcommit --dataset movi_c \
  --data "$DATA" --out runs/train/slotcommit/movi_c
```

Choose `slotcommit` or `matched-ssc` with `movi_c`, `movi_e` or `ytvis`. See the [usage guide](docs/usage.md) for multi-GPU training, resuming a run and metric definitions.

## Citation

```bibtex
@inproceedings{tran2027learning,
  title     = {Learning When Temporal Consistency Should Begin in Video Object-Centric Learning},
  author    = {Tran, Sieu and Nguyen, Duc and Vo, Hao and Vo, Khoa and Le, Ngan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=i0Au2NJZgv}
}
```

## Acknowledgments

This code builds on [SlotContrast](https://github.com/martius-lab/slotcontrast) and [VideoSAUR](https://github.com/martius-lab/videosaur).

## License

The SlotCommit code is released under the [MIT License](LICENSE). The [original SlotContrast license](LICENSE-SlotContrast) is included for the adapted code.

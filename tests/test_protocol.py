import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from slotcommit.config import POLICIES, RECIPES
from slotcommit.losses import ssc
from slotcommit.metrics import counts, entry_metrics, general
from slotcommit.train import training_seed


class TrainingConfigTest(unittest.TestCase):
    def test_seed_defaults_and_overrides(self):
        for dataset, recipe in RECIPES.items():
            for model in POLICIES:
                args = Namespace(model=model, dataset=dataset, seed=None, resume=None)
                self.assertEqual(training_seed(args), recipe.seed)
                args.seed = 0
                self.assertEqual(training_seed(args), 0)

    def test_resume_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "last.pth"
            args = Namespace(model="slotcommit", dataset="movi_c", seed=None, resume=checkpoint)
            config = {"method": args.model, "dataset": args.dataset, "seed": 17}
            checkpoint.with_name("config.json").write_text(json.dumps(config))
            self.assertEqual(training_seed(args), 17)
            args.seed = 23
            self.assertEqual(training_seed(args), 23)


class ConsistencyTest(unittest.TestCase):
    def test_first_use_exempt_then_retained(self):
        slots = torch.ones(1, 4, 2, 3, requires_grad=True)
        gates = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]], requires_grad=True)
        loss = ssc(slots, gates)
        self.assertAlmostEqual(loss.item(), np.log(2) * 2 / 6, places=6)
        loss.backward()
        self.assertAlmostEqual(gates.grad[0, 1, 0].item(), loss.item(), places=6)
        self.assertEqual(gates.grad[0, :, 1].count_nonzero().item(), 0)
        self.assertEqual(gates.grad.count_nonzero().item(), 1)

    def test_all_active_recovers_uniform_and_keeps_candidate_gradients(self):
        slots = torch.randn(2, 3, 2, 4, requires_grad=True)
        gates = torch.ones(2, 3, 2)
        torch.testing.assert_close(ssc(slots), ssc(slots, gates))
        gates[:, :, 1] = 0
        loss = ssc(slots, gates, temperature=1)
        loss.backward()
        self.assertGreater(slots.grad[:, 0, 1].abs().sum().item(), 0)
        self.assertEqual(slots.grad[:, -1, 1].count_nonzero().item(), 0)


class EvaluationTest(unittest.TestCase):
    def test_entry_thresholds_and_fixed_resident(self):
        gt = torch.zeros(6, 8, 12, dtype=torch.long)
        gt[:, :, :4] = 1
        gt[2:, :, 4:8] = 2
        pred = gt.clone()
        pred[3:, :, :4] = 3
        ids, inter, area, slots = counts(pred, gt, 4)
        attention = np.zeros((6, 4))
        attention[:, 0] = 1
        events, residents = entry_metrics("clip", ids, inter, area, slots, attention)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["binding_frame"], 2)
        self.assertEqual(events[0]["idle_acquired"], 1)
        self.assertEqual(events[0]["entrant_iou"], 1)
        self.assertEqual(residents[0]["resident_iou"], 0.5)
        attention[1, 2] = 0.02
        events, _ = entry_metrics("clip", ids, inter, area, slots, attention)
        self.assertEqual(events[0]["idle_acquired"], 0)
        self.assertEqual(events[0]["acquired"], 1)

    def test_overlapping_channels_and_video_metrics(self):
        pred = torch.tensor([[[0, 1], [0, 1]]])
        masks = F.one_hot(pred, 2).permute(0, 3, 1, 2).clone()
        ids, inter, area, slots = counts(pred, masks, 2)
        self.assertEqual(ids.tolist(), [0, 1])
        self.assertEqual(general(inter, area, slots), {"vFG-ARI": 1.0, "vmBO": 1.0})
        masks[0, 0, 0, 1] = 1
        _, inter, area, slots = counts(pred, masks, 2)
        self.assertEqual(inter.sum(), 5)
        self.assertAlmostEqual(general(inter, area, slots)["vmBO"], 5 / 6)


if __name__ == "__main__":
    unittest.main()

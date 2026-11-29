"""Lightweight checks for the split, merged objectives and candidate contracts."""
import json
import unittest

import torch

from final_candidates import CandidateModel, ablations, reference
from shared import PUBLISHED_SPLIT
from warm_variants import scene_from_frame


class ResearchProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_fixed_episode_partition(self):
        split = json.loads(PUBLISHED_SPLIT.read_text())
        groups = split["episodes_by_scene"]
        self.assertEqual(split["world_model_fit_episode_range"], [0, 2998])
        self.assertEqual(split["probe_fit_episode_range"], [0, 2665])
        self.assertEqual(split["probe_validation_episode_range"], [2666, 2998])
        self.assertEqual([len(groups["red_wall"][key]) for key in ("screen", "confirm")], [74, 74])
        self.assertEqual([len(groups["green_maze"][key]) for key in ("screen", "confirm")], [93, 92])
        self.assertEqual(sorted(e for group in groups.values() for episodes in group.values() for e in episodes),
                         list(range(2999, 3332)))

    def test_dense_reference_loss_uses_all_steps(self):
        torch.manual_seed(0)
        predicted = torch.randn(4, 25, 8, requires_grad=True)
        target = torch.randn_like(predicted)
        encoded = torch.randn(4, 6, 8)

        def penalty(z):
            return z.square().mean()

        loss, terms = ablations.loss_from_embeddings(
            predicted, target, encoded, penalty, penalty, "ref_nce8x", report_indices=range(4, 25, 5)
        )
        contrastive = sum(reference.info_nce(predicted[:, i], target[:, i]) for i in range(25)) / 25
        expected = (25 * (predicted - target).square().mean() + 8 * contrastive +
                    penalty(encoded) + penalty(encoded - encoded.mean(1, keepdim=True)))
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(terms["mse_k1"], (predicted[:, 4] - target[:, 4]).square().mean())
        loss.backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())

    def test_collaborator_objectives_follow_original_rollout_alignment(self):
        torch.manual_seed(1)
        model = ablations.WorldModel("cnn", "mlp")
        batch = {"frames": torch.randint(0, 256, (3, 8, 64, 64, 3), dtype=torch.uint8),
                 "actions": torch.randn(3, 5, 10)}
        with torch.no_grad():
            encoded = model.encoder.embed(reference.to_model_frames(batch["frames"]))
            target = encoded[:, 1:]
            original = model.rollout(encoded[:, :1], batch["actions"])

            def zero(z):
                return z.new_zeros(())

            name = "ref_rince4x"
            cfg = ablations.LOSS_PRESETS[name]
            actual, parts = ablations.loss_terms(model, batch, zero, zero, name)
            rince = sum(ablations.rince(original[:, i], target[:, i], cfg["tau"], cfg["q"], cfg["lam"])
                        for i in range(5)) / 5
            torch.testing.assert_close(actual, 25 * (original - target).square().mean() + 4 * rince)
            torch.testing.assert_close(parts["contrastive_trained"], rince)

            continuation = model.rollout(encoded[:, 1:2], batch["actions"][:, 1:])
            actual, parts = ablations.loss_terms(model, batch, zero, zero, "ref_pvc4x_v3")
            pvc = sum(ablations.pvc_geometric([target[:, i], original[:, i], continuation[:, i - 1]], 0.1)
                      for i in range(1, 5)) / 4
            mse = torch.cat(((original - target).square(), (continuation - target[:, 1:]).square()), 1).mean()
            torch.testing.assert_close(actual, 25 * mse + 4 * pvc)
            torch.testing.assert_close(parts["contrastive_trained"], pvc)

    def test_exact_replication_initialization(self):
        for new, original in (("G2", "F5"), ("G3", "F2")):
            with self.subTest(candidate=new):
                torch.manual_seed(1)
                expected = CandidateModel(original).state_dict()
                torch.manual_seed(1)
                actual = CandidateModel(new).state_dict()
                self.assertEqual(actual.keys(), expected.keys())
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_adaptive_film_initialization_and_causality(self):
        torch.manual_seed(2)
        frames = torch.rand(4, 3, 3, 64, 64)
        frames[:2, :, 1:] = frames[:2, :, :1]
        frames[2:, :, 1] = 1
        self.assertEqual(scene_from_frame(frames[:, -1]).tolist(), [False, False, True, True])
        actions = torch.randn(4, 5, 10)
        with torch.no_grad():
            torch.manual_seed(0)
            control = CandidateModel("F4").eval()(frames, actions)
            for name in ("G5", "G6", "G7"):
                with self.subTest(candidate=name):
                    torch.manual_seed(0)
                    model = CandidateModel(name).eval()
                    torch.testing.assert_close(model(frames, actions), control, rtol=0, atol=0)
                    if name == "G6":
                        model.predictor.hidden_affine.weight.normal_(std=0.05)
                    else:
                        model.predictor.generator[-1].weight.normal_(std=0.05)
                    expected = model(frames, actions)
                    self.assertEqual(expected.shape, (4, 6, 256))
                    for step in range(5):
                        changed = actions.clone()
                        changed[:, step:] = torch.randn_like(changed[:, step:])
                        torch.testing.assert_close(model(frames, changed)[:, :step + 1], expected[:, :step + 1])


if __name__ == "__main__":
    unittest.main()

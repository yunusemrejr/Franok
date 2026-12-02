"""Compare the trainable Sense circuit to the NumPy specification."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from training.seventh.sense import Sense, merge_checkpoint


class SeventhSenseTest(unittest.TestCase):
    def test_formulas_and_special_ids(self):
        rng = np.random.default_rng(17)
        embedding = rng.normal(size=(48, 12)).astype(np.float32)
        salience = rng.normal(size=48).astype(np.float32)
        project = rng.normal(size=(6, 12)).astype(np.float32)
        language = rng.normal(size=(2, 12)).astype(np.float32)
        bias = rng.normal(size=2).astype(np.float32)
        head = Sense(torch.from_numpy(embedding), meaning=6)
        with torch.no_grad():
            head.salience.copy_(torch.from_numpy(salience))
            head.project.weight.copy_(torch.from_numpy(project))
            head.lang.weight.copy_(torch.from_numpy(language))
            head.lang.bias.copy_(torch.from_numpy(bias))

        def reference(ids):
            ids = [i for i in ids if i >= 16][:160]
            if not ids:
                return np.zeros(6), np.full(2, 0.5)
            weights = np.logaddexp(0, salience[ids])
            vectors = embedding[ids]
            pooled = np.sum(vectors * weights[:, None], axis=0) / weights.sum()
            meaning = project @ pooled
            logits = language @ vectors.mean(axis=0) + bias
            prob = np.exp(logits - logits.max())
            return meaning / np.sqrt(np.sum(meaning ** 2) + 1e-6), prob / prob.sum()

        batch = np.zeros((4, 190), np.int64)
        batch[1] = np.arange(190) % 16
        batch[2, :8] = [3, 16, 20, 7, 16, 42, 39, 15]
        batch[3] = rng.integers(16, 48, size=190)
        batch[3, :4] = [0, 15, 5, 3]
        for ids in (batch, np.empty((1, 0), np.int64)):
            result, lang = head(torch.from_numpy(ids))
            expected, expected_lang = map(np.stack, zip(*(reference(row) for row in ids)))
            np.testing.assert_allclose(result.detach().numpy(), expected, atol=2e-6, rtol=2e-6)
            np.testing.assert_allclose(lang.detach().numpy(), expected_lang, atol=2e-6, rtol=2e-6)
        self.assertFalse(head.embedding.requires_grad)

    def test_checkpoint_merge_preserves_other_tensors_and_metadata(self):
        head = Sense(torch.zeros(32, 12), meaning=6)
        incoming = {'sense.' + k: torch.ones_like(v) for k, v in head.state_dict().items()}
        old = {k: torch.zeros_like(v) for k, v in incoming.items()}
        old['plan.trunk.weight'] = torch.tensor([2.0])
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            model = run / 'model.safetensors'
            save_file(old, model, metadata={'source': 'conversion'})
            merge_checkpoint(run, incoming)
            with safe_open(model, framework='pt') as result:
                self.assertEqual(set(result.keys()), set(old))
                self.assertEqual(result.metadata(), {'source': 'conversion'})
                self.assertTrue(torch.equal(result.get_tensor('plan.trunk.weight'), old['plan.trunk.weight']))
                for k, v in incoming.items():
                    self.assertTrue(torch.equal(result.get_tensor(k), v))
            self.assertEqual(list(run.iterdir()), [model])


if __name__ == '__main__':
    unittest.main()

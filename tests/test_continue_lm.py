import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from safetensors.torch import save_file
from training.franok1.adapters import attach, merged_state
from training.franok1.model import Franok1Config, Franok1ForCausalLM
from training.franok1.continue_lm import check_resume, digest, objective, windows, train
from argparse import Namespace


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.cfg = Franok1Config(vocab_size=64, d_model=32, mamba_n_heads=2, mamba_d_head=32,
            mamba_d_state=8, mamba_chunk_size=8, n_head=2, head_dim=16, d_exp=64, d_shared=32,
            d_mtp=32, entry_layer_types=('mamba',), core_layer_types=('attention',),
            exit_layer_types=('attention',), n_loop=3)
        self.model = Franok1ForCausalLM(self.cfg)
        self.ids = torch.randint(16, 64, (3, 17))

    def test_tied_adapter_merge(self):
        model = self.model.eval()
        expected = model(self.ids).logits.detach()
        layers = attach(model, rank=8, dropout=0)
        self.assertEqual(len(layers), 16)
        with self.assertRaises(ValueError):
            attach(model)
        torch.testing.assert_close(expected, model(self.ids).logits)
        loss, _ = objective(model, self.ids)
        loss.backward()
        for layer in layers.values():
            self.assertIsNone(layer.base.weight.grad)
            self.assertGreater(layer.b.grad.norm(), 0)
        torch.optim.SGD(model.parameters(), lr=.002).step()
        merged = Franok1ForCausalLM(self.cfg).eval()
        merged.load_state_dict(merged_state(model, torch.float32), strict=True)
        predicted = model(self.ids).logits
        self.assertFalse(torch.equal(predicted, expected))
        torch.testing.assert_close(merged(self.ids).logits, predicted, atol=3e-6, rtol=2e-5)

    def test_loss_targets_and_gradients(self):
        loss, ce = objective(self.model, self.ids, 4)
        reference = self.model(self.ids[:, :-1], labels=self.ids)
        torch.testing.assert_close(ce, reference.main_loss.detach())
        loss.backward()
        self.assertTrue(all(head.eh_proj.weight.grad.norm() > 0 for head in self.model.mtp_heads))

    def test_train_resume_and_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config.json').write_text(json.dumps(self.cfg.to_dict()))
            for name in ('tokenizer.json','tokenizer_config.json'):
                (root/name).write_text('{}')
            save_file(self.model.state_dict(), root/'model.safetensors')
            meta = dict(files={}, tokenizer_sha256=digest(root/'tokenizer.json'))
            for split in ('train', 'dev'):
                name = split + '.bin'
                np.arange(16, 50, dtype='<u2').tofile(root/name)
                meta['files'][name] = dict(tokens=34, sha256=digest(root/name))
            (root/'manifest.json').write_text(json.dumps(meta))
            args = Namespace(corpus=root, native=root, out=root/'run', device='cpu', seq=8, batch=1,
                             accum=2, lr=.001, seed=1, steps=2, validate_every=1, mtp_stride=2,
                             benchmark=False, resume=False)
            train(args)
            events = (args.out/'events.jsonl').read_text()
            args.resume = True
            train(args)
            self.assertEqual(events, (args.out/'events.jsonl').read_text())
            (root/'train.bin').write_bytes(bytes(68))
            with self.assertRaises(ValueError):
                windows(root, meta, 'train', 8, 'cpu')

    def test_accelerator_migration(self):
        old = dict(native='w', config='c', corpus='d', torch='v', steps=4, device='T4',
                   fp16=True, fused_scan=False, args=dict(seq=32, batch=2, accum=8, seed=1, lr=.001))
        new = dict(old, device='L4', fp16=False, fused_scan=True,
                   args=dict(old['args'], batch=4, accum=4))
        with self.assertRaises(ValueError):
            check_resume(old, new)
        check_resume(old, new, migrate=True)
        for change in (dict(corpus='other'), dict(config='other'), dict(native='other'),
                       dict(steps=5), dict(torch='v2')):
            with self.assertRaises(ValueError):
                check_resume(old, dict(new, **change), migrate=True)
        for change in (dict(accum=2), dict(seed=2), dict(seq=64), dict(lr=.01)):
            with self.assertRaises(ValueError):
                check_resume(old, dict(new, args=dict(new['args'], **change)), migrate=True)

    def test_overflow_retries_without_duplicate_update(self):
        from training.franok1.continue_lm import update
        p = torch.nn.Parameter(torch.tensor(2.))
        opt = torch.optim.SGD([p], lr=.1)
        scaler = torch.amp.GradScaler('cpu', init_scale=8)
        retries = []

        def backward():
            loss = p * (.25 if retries else float('inf'))
            scaler.scale(loss).backward()
            return loss.detach()

        loss, norm = update(opt, scaler, [p], backward, retries.append)
        self.assertEqual(retries, [4.])
        self.assertAlmostEqual(p.item(), 1.975, places=6)
        self.assertEqual(float(norm), .25)
        self.assertEqual(float(loss), .5)

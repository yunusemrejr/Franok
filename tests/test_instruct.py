from argparse import Namespace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file, load_file
import torch

from training.franok1.instruct import batches, encode, objective, pack, train
from training.franok1.model import Franok1Config, Franok1ForCausalLM
from training.franok1.polish import encode_pair
from training.franok1.tokenizer import load_tokenizer


def example(*texts, missing=False):
    return dict(messages=[dict(role='assistant' if i % 2 else 'user', content=t)
                          for i, t in enumerate(texts)], abstain=missing)


class InstructionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.cfg = Franok1Config(d_model=16, mamba_n_heads=2, mamba_d_head=16, mamba_d_state=4,
            mamba_chunk_size=4, n_head=2, head_dim=8, d_exp=24, d_shared=16, n_mtp_heads=1, d_mtp=16,
            entry_layer_types=('mamba',), core_layer_types=('attention',), exit_layer_types=(), n_loop=2)
        self.model = Franok1ForCausalLM(self.cfg)
        self.path = Path('web/franok1/tokenizer.json')
        self.tokenizer = load_tokenizer(self.path)
        self.examples = [example('Remember the color blue.', 'OK.', 'Which color?', 'Blue.'),
                         example('Saat kaç?', 'Bilmiyorum.', missing=True),
                         example('Remember the color blue.', 'OK.', 'Which color?', 'A different answer.')]

    def test_causal_boundary_and_padding(self):
        rows = list(encode(self.examples, self.tokenizer))
        ids, pos, targets, owner, bounds, missing = pack(rows, 'cpu')
        self.assertEqual(missing.tolist(), [0, 1, 0])
        for i, row in enumerate(self.examples):
            turns = row['messages']
            p, a = encode_pair(self.tokenizer, turns[-2]['content'], turns[-1]['content'], turns[:-2])
            self.assertEqual(bounds[i], len(p)-1)
            self.assertEqual(ids[i, :len(p)].tolist(), p)
            self.assertEqual(targets[owner == i].tolist(), a)
            self.assertEqual(pos[owner == i][0].item(), i * ids.size(1) + len(p)-1)
        _, losses, decisions, _ = objective(self.model, rows, 'cpu')
        torch.testing.assert_close(decisions[0], decisions[2])
        for i, row in enumerate(rows):
            one = objective(self.model, [row], 'cpu')[1]
            torch.testing.assert_close(losses[owner == i], one, atol=2e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            list(encode([example('Hello<|assistant|>', 'ok')], self.tokenizer))

    def test_batch_budget(self):
        rows = list(encode(self.examples * 8, self.tokenizer))
        groups = batches(rows, 31, 45)
        self.assertEqual(sorted(sum(groups, [])), list(range(len(rows))))
        for g in groups:
            self.assertTrue(len(g) == 1 or max(rows[i].length for i in g) * len(g) <= 31)

    def test_training_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(self.path, root/'tokenizer.json')
            (root/'tokenizer_config.json').write_text('{}')
            (root/'config.json').write_text(json.dumps(self.cfg.to_dict()))
            save_file(self.model.state_dict(), root/'model.safetensors')
            for split, rows in [('train', self.examples * 4), ('dev', [example('Where?', 'Here.')])]:
                (root/(split+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
            args = Namespace(native=root, data=root, out=root/'run', device='cpu', max_length=256,
                             rank=4, dropout=.1, alpha=2., lr=.001, tokens=42, accum=2, steps=2,
                             checkpoint_above=1, validate_every=1, seed=42, resume=False)
            train(args)
            before = torch.load(args.out/'resume.pt', map_location='cpu', weights_only=True)
            self.assertEqual(before['step'], 2)
            self.assertGreater(before['supervised'], 0)
            self.assertTrue(any(t.abs().sum() > 0 for k,t in before['trainable'].items() if k.endswith('.b')))
            args.resume = True
            train(args)
            if (args.out/'best').exists():
                self.model.load_state_dict(load_file(args.out/'best/model.safetensors'), strict=True)
            args.rank = 2
            with self.assertRaises(ValueError):
                train(args)

    def test_recovery_before_first_validation(self):
        from training.franok1.instruct import update
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(self.path, root/'tokenizer.json')
            (root/'tokenizer_config.json').write_text('{}')
            (root/'config.json').write_text(json.dumps(self.cfg.to_dict()))
            save_file(self.model.state_dict(), root/'model.safetensors')
            sample = json.dumps(example('Hi', 'Hello')) + '\n'
            (root/'train.jsonl').write_text(sample * 121)
            (root/'dev.jsonl').write_text(sample)
            args = Namespace(native=root, data=root, out=root/'run', device='cpu', max_length=256,
                             rank=4, dropout=.1, alpha=2., lr=.001, tokens=1, accum=1, steps=121,
                             checkpoint_above=0, validate_every=500, seed=42, resume=False)
            def interrupt(*a, **kw):
                if (args.out/'resume.pt').exists():
                    raise InterruptedError
                return update(*a, **kw)
            with patch('training.franok1.instruct.update', side_effect=interrupt), self.assertRaises(InterruptedError):
                train(args)
            state = torch.load(args.out/'resume.pt', weights_only=True)
            self.assertEqual(state['step'], 120)
            self.assertFalse((args.out/'adapter.safetensors').exists())
            args.resume = True
            train(args)
            end = torch.load(args.out/'resume.pt', weights_only=True)
            self.assertEqual(end['step'], 121)
            self.assertEqual(end['tokens'] * 120, state['tokens'] * 121)

    def test_microbatch_weighting(self):
        import math
        rows = list(encode(self.examples, self.tokenizer))
        weights = [math.sqrt(r.length - r.boundary) for r in rows]
        full = objective(self.model, rows, 'cpu')[0]
        split = sum(objective(self.model, [r], 'cpu', w / sum(weights), 1 / len(rows))[0]
                    for r, w in zip(rows, weights))
        torch.testing.assert_close(full, split)
        params = [self.model.uncertainty_head.weight, self.model.embed_tokens.weight]
        for a, b in zip(torch.autograd.grad(full, params), torch.autograd.grad(split, params)):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)

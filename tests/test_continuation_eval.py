import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from eval.franok1.continuation import generation, make_pairs, memory_cases, nll_records
from eval.franok1.score import load_benchmark
from training.franok1.model import Franok1Config, Franok1ForCausalLM
from training.franok1.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / 'web/franok1/tokenizer.json'


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(71)
        cfg = Franok1Config(d_model=16, mamba_n_heads=2, mamba_d_head=16,
                            mamba_d_state=4, mamba_chunk_size=4, n_head=2,
                            head_dim=8, num_local_experts=2, d_exp=24, d_shared=16,
                            n_mtp_heads=1, d_mtp=16, entry_layer_types=('mamba',),
                            core_layer_types=('attention',), exit_layer_types=(), n_loop=1)
        cls.model = Franok1ForCausalLM(cfg).eval()
        cls.tokenizer = load_tokenizer(TOKENIZER)
        _, cls.rows = load_benchmark(ROOT / 'eval/franok1/heldout.tsv', minimum=100)

    def test_nll_batch_agrees_with_single(self):
        pairs = make_pairs(self.rows)[:3]
        one = nll_records(self.model, self.tokenizer, pairs, 1, torch.device('cpu'))
        together = nll_records(self.model, self.tokenizer, pairs, 3, torch.device('cpu'))
        for a, b in zip(one, together):
            self.assertEqual((a['id'], a['lang']), (b['id'], b['lang']))
            self.assertAlmostEqual(a['matched_nll'], b['matched_nll'], places=3)
            self.assertAlmostEqual(a['swapped_nll'], b['swapped_nll'], places=3)

    def test_long_cases_and_generation(self):
        cases = memory_cases(2)
        self.assertEqual(len(cases), 4)
        self.assertEqual({r['lang'] for r in cases}, {'en', 'tr'})
        self.assertEqual({r['tag'] for r in cases}, {'memory', 'missing'})
        self.assertEqual(len(cases[0]['history']), 8)
        output = generation(self.model, self.tokenizer, cases, 2, torch.device('cpu'), 2)
        self.assertEqual(len(output), 4)
        self.assertTrue(all(r['reply_tokens'] <= 2 for r in output))
        self.assertTrue(all(r['prompt_tokens'] > 0 for r in output))
        repeated = [cases[0], dict(cases[0], id='repeat')]
        grouped = generation(self.model, self.tokenizer, repeated, 2, torch.device('cpu'), 3)
        individual = generation(self.model, self.tokenizer, repeated, 1, torch.device('cpu'), 3)
        self.assertEqual([r['text'] for r in grouped], [r['text'] for r in individual])

    def test_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            native = Path(tmp) / 'native'
            native.mkdir()
            (native / 'config.json').write_text(json.dumps(self.model.config.to_dict()))
            save_file({k: v.contiguous() for k, v in self.model.state_dict().items()}, str(native / 'model.safetensors'))
            shutil.copy(TOKENIZER, native / 'tokenizer.json')
            out = Path(tmp) / 'report.json'
            result = subprocess.run([str(Path(__import__('sys').executable)), '-m', 'eval.franok1.continuation',
                                     '--native', str(native), '--out', str(out), '--limit', '2',
                                     '--max-tokens', '1', '--distractors', '1'], cwd=ROOT,
                                    capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(len(report['generation']), 2)
            self.assertEqual(len(report['memory']), 4)
            self.assertEqual(len(report['nll']), 2)
            self.assertEqual(set(report['hashes']), {'model.safetensors', 'config.json', 'tokenizer.json', 'heldout.tsv'})


if __name__ == '__main__':
    unittest.main()

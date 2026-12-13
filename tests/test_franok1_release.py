"""Check the merged release boundary, including files that must stay private."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.release_franok1 import (
    GGUF_FILENAME, NATIVE_HF_FILES, render_model_card, sha256_file, validate_export,
)


class InstructionReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        native, gpu, adapter = root / 'native_hf', root / 'webgpu', root / 'adapters/2.9.0'
        for directory in (native, gpu, adapter):
            directory.mkdir(parents=True)
        for file in NATIVE_HF_FILES:
            (native / file).write_text('{}')
        (root / GGUF_FILENAME).write_bytes(b'gguf')
        (root / 'README.md').write_text('Reviewed bilingual model card\n')
        (root / 'verify_report.json').write_text(json.dumps({
            'model_sha256': sha256_file(native / 'model.safetensors'),
        }))
        (adapter / 'adapter.json').write_text(json.dumps({
            'base_sha256': 'a' * 64,
            'config_sha256': sha256_file(native / 'config.json'),
            'tokenizer_sha256': sha256_file(native / 'tokenizer.json'),
        }))
        for file in ('adapter.safetensors', 'sources.json', 'events.jsonl'):
            (adapter / file).write_text('{}')
        shards = {}
        for key in ['global'] + [f'layer-{i}' for i in range(8)]:
            p = gpu / (key + '.bin')
            p.write_bytes(b'x')
            shards[key] = dict(file=p.name, bytes=1, sha256=sha256_file(p))
        (gpu / 'manifest.json').write_text(json.dumps(dict(totalBytes=9, shards=shards)))
        (gpu / 'ref_check.json').write_text('{}')
        self.release = dict(version='2.9.0', base_sha256='a' * 64, sha256={
            str(p.relative_to(root)): sha256_file(p) for p in root.rglob('*') if p.is_file()
        })
        self.write_metrics()
        (adapter / 'resume.pt').write_bytes(b'private')
        (root / 'train.jsonl').write_bytes(b'private')

    def write_metrics(self):
        (self.root / 'metrics.json').write_text(json.dumps(dict(instruction_release=self.release)))

    def test_only_declared_files_are_staged(self):
        bundle = validate_export(self.root)
        names = {name for name, _ in bundle['plan']}
        self.assertEqual(names, set(self.release['sha256']) - {'README.md'} | {'metrics.json'})
        self.assertEqual(render_model_card(bundle, 'test/model'), 'Reviewed bilingual model card\n')
        (self.root / 'README.md').write_text('Wrong checkpoint')
        with self.assertRaisesRegex(ValueError, 'card changed'):
            render_model_card(bundle, 'test/model')

    def test_wrong_base(self):
        self.release['base_sha256'] = 'b' * 64
        self.write_metrics()
        with self.assertRaisesRegex(ValueError, 'Wrong adapter base'):
            validate_export(self.root)

    def test_stale_native_report(self):
        name = 'native_hf/model.safetensors'
        (self.root / name).write_bytes(b'new')
        self.release['sha256'][name] = sha256_file(self.root / name)
        self.write_metrics()
        with self.assertRaisesRegex(ValueError, 'different model'):
            validate_export(self.root)

    def test_mixed_shards(self):
        (self.root / 'webgpu/layer-2.bin').write_bytes(b'y')
        with self.assertRaisesRegex(ValueError, 'Invalid shard'):
            validate_export(self.root)

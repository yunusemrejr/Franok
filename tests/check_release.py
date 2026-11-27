"""Validate a staged Franok 0.6 web release and its exported weights."""

import argparse
import hashlib
import json
from math import prod
from pathlib import Path


FORMATS = ('q4', 'q8', 'f32')
VERSION = '0.6.0'
HF_REPO = 'yunusemrejr/Franok'
HF_FOLDER = f'releases/v{VERSION}'
WEB_FILES = (
    'app.mjs', 'calculator.mjs', 'config.mjs', 'cup.svg', 'diagram.mjs', 'engine.mjs',
    'franok.wasm', 'franok-relaxed.wasm', 'franok-threads.wasm',
    'franok-relaxed-threads.wasm', 'index.html', 'language.mjs', 'sampling.mjs',
    'recall.bin', 'search-worker.mjs', 'semantic.mjs', 'session.mjs', 'store.mjs',
    'style.css', 'threads.mjs', 'tokenizer.json', 'tokenizer.mjs', 'worker.mjs',
)
RETIRED_FILES = ('conversation.mjs', 'reader.mjs', 'reader.safetensors', 'model.json')


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_exports(folder, *, verify_weights=True):
    manifests = {}
    for kind in FORMATS:
        name = f'model-{kind}.json'
        manifest = read_json(folder / name)
        require(manifest['format'] == 'franok-echo-v1', f'{name}: wrong format')
        require(manifest['weights'] == kind, f'{name}: wrong precision')
        require(manifest['config']['vocab'] == 16384, f'{name}: wrong vocabulary size')
        require(manifest['config']['window'] == 512, f'{name}: wrong attention window')
        require(manifest['tensors'], f'{name}: empty tensor table')
        for key, tensor in manifest['tensors'].items():
            require(
                tensor['shape'] and all(type(n) is int and n > 0 for n in tensor['shape'])
                and tensor['offset'] >= 0 and tensor['bytes'] > 0
                and tensor['offset'] + tensor['bytes'] <= manifest['bytes'],
                f'{name}: invalid tensor {key}',
            )
        if verify_weights:
            path = folder / f'model.{kind}'
            require(path.stat().st_size == manifest['bytes'], f'{path}: byte count mismatch')
            require(sha256(path) == manifest['sha256'], f'{path}: SHA-256 mismatch')
        manifests[kind] = manifest
    first = manifests[FORMATS[0]]
    shapes = {key: tensor['shape'] for key, tensor in first['tensors'].items()}
    for kind, manifest in manifests.items():
        require(manifest['config'] == first['config'], f'{kind}: configuration mismatch')
        require({k: t['shape'] for k, t in manifest['tensors'].items()} == shapes,
                f'{kind}: tensor shapes mismatch')
    return manifests, sum(prod(shape) for shape in shapes.values())


def model_url(revision, kind):
    return f'https://huggingface.co/{HF_REPO}/resolve/{revision}/{HF_FOLDER}/model.{kind}'


def check_search(web, release, vocab):
    search = release.get('search') or {}
    require(search.get('url') == './recall.bin', 'Search index must use ./recall.bin')
    require(search.get('vocab') == vocab, 'Search index vocabulary does not match the model')
    require(sha256(web / 'recall.bin') == search.get('sha256'), 'Search index SHA-256 mismatch')


def check_release(web, weights, deb):
    manifests, parameters = read_exports(web, verify_weights=False)
    release = read_json(web / 'release.json')
    require(release['version'] == VERSION, 'Wrong release version')
    require(release['parameters'] == parameters, 'Wrong release parameter count')
    require(release['architectureWindow'] == manifests['q4']['config']['window'], 'Wrong release window')
    require(release['default'] == 'q4', 'Wrong default precision')
    require('reader' not in release, 'Retired release entry')
    check_search(web, release, manifests['q4']['config']['vocab'])
    for kind, manifest in manifests.items():
        record = release['formats'][kind]
        path = weights / f'model.{kind}'
        require(path.stat().st_size == manifest['bytes'] == record['bytes'], f'{kind}: byte count mismatch')
        require(sha256(path) == manifest['sha256'] == record['sha256'], f'{kind}: SHA-256 mismatch')
        require(record['manifest'] == f'./model-{kind}.json', f'{kind}: wrong manifest path')
        require(record['url'] == model_url(release['revision'], kind), f'{kind}: wrong download URL')
    for name in WEB_FILES:
        require((web / name).is_file(), f'Missing web asset {name}')
    for name in RETIRED_FILES:
        require(not (web / name).exists(), f'Retired web asset {name}')
    if deb is not None:
        installer = release['installer']
        require(installer['version'] == VERSION and installer['file'] == deb.name, 'Wrong installer identity')
        receipt = read_json(web / 'installer.json')
        require(receipt['file'] == deb.name and receipt['bytes'] == deb.stat().st_size
                and receipt['sha256'] == sha256(deb), 'Installer receipt mismatch')
        require(all(installer[key] == receipt[key] for key in ('file', 'bytes', 'sha256')),
                'Release installer does not match its receipt')
    print(f'Franok {VERSION}: {parameters:,} parameters; Q4, Q8 and F32 bytes and digests verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('web', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--deb', type=Path)
    args = parser.parse_args()
    try:
        check_release(args.web, args.weights, args.deb)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Release check failed: {exc}\n')

"""Validate a staged Franok 0.8 web release and its exported weights."""

import argparse
import hashlib
import json
from math import prod
from pathlib import Path


FORMATS = ('q4', 'q8', 'f32')
FORMAT = 'franok-echo-v3'
PLAN_HEADS = ('intent', 'decision', 'format', 'length', 'tone')
VERSION = '0.8.0'
HF_REPO = 'yunusemrejr/Franok'
HF_FOLDER = f'releases/v{VERSION}'
WEB_FILES = (
    'app.mjs', 'calculator.mjs', 'config.mjs', 'convert.mjs', 'diagram.mjs', 'engine.mjs',
    'fonts/archivo-OFL.txt', 'fonts/archivo.woff2', 'fonts/newsreader-OFL.txt',
    'fonts/newsreader-ext.woff2', 'fonts/newsreader.woff2', 'fonts/plex-mono-OFL.txt',
    'fonts/plex-mono.woff2', 'franok.svg', 'franok.wasm', 'franok-relaxed.wasm',
    'franok-threads.wasm', 'franok-relaxed-threads.wasm', 'index.html', 'language.mjs',
    'blot.css', 'blot.mjs', 'inside.css', 'signature.mjs',
    'make.css', 'make.mjs', 'planview.mjs', 'reply.mjs', 'sampling.mjs', 'semantic.mjs',
    'session.mjs', 'store.mjs', 'style.css', 'threads.mjs', 'tokenizer.json',
    'tokenizer.mjs', 'worker.mjs',
)
RETIRED_FILES = (
    'conversation.mjs', 'reader.mjs', 'reader.safetensors', 'model.json', 'recall.bin',
    'search-worker.mjs', 'cup.svg', 'fonts/instrument-sans.woff2', 'fonts/instrument-sans-OFL.txt',
)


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
        config = manifest['config']
        require(manifest['format'] == FORMAT, f'{name}: wrong manifest format')
        require(manifest['weights'] == kind, f'{name}: wrong precision')
        require(manifest['embed'] in FORMATS and (kind != 'f32' or manifest['embed'] == 'f32'),
                f'{name}: wrong embedding precision')
        require(config['vocab'] == 16384, f'{name}: wrong vocabulary size')
        require(config['window'] == 1024, f'{name}: wrong attention window')
        require(config['plan_layer'] >= 0 and config['plan_width'] > 0
                and config['plan_pick'] >= 0
                and len(config['plan_heads']) == len(PLAN_HEADS)
                and all(type(n) is int and n > 0 for n in config['plan_heads']),
                f'{name}: invalid Plan circuit')
        require(config['sense_width'] > 0 and config['sense_tokens'] > 0,
                f'{name}: invalid Sense circuit')
        circuits = ['plan.norm_a.weight', 'plan.norm_m.weight', 'plan.trunk.weight',
                    'sense.salience', 'sense.project.weight', 'sense.lang.weight',
                    'sense.lang.bias']
        for head in PLAN_HEADS:
            circuits += [f'plan.{head}.weight', f'plan.{head}.bias']
        if config['plan_pick']:
            circuits += ['plan.pick_norm.weight', 'plan.pick.weight', 'plan.pick.bias']
        require(manifest['tensors'], f'{name}: empty tensor table')
        for key, tensor in manifest['tensors'].items():
            require(
                tensor['type'] in FORMATS
                and tensor['shape'] and all(type(n) is int and n > 0 for n in tensor['shape'])
                and tensor['offset'] >= 0 and tensor['bytes'] > 0
                and tensor['offset'] + tensor['bytes'] <= manifest['bytes'],
                f'{name}: invalid tensor {key}',
            )
        for key in circuits:
            require(key in manifest['tensors'], f'{name}: missing tensor {key}')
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


def check_release(web, weights, deb):
    manifests, parameters = read_exports(web, verify_weights=False)
    release = read_json(web / 'release.json')
    require(release['version'] == VERSION, 'Wrong release version')
    require(release['parameters'] == parameters, 'Wrong release parameter count')
    require(release['architectureWindow'] == manifests['q4']['config']['window'], 'Wrong release window')
    require(release['default'] == 'q4', 'Wrong default precision')
    require('reader' not in release, 'Retired release entry')
    require('search' not in release, 'Retired session search entry')
    hold = (release.get('plan') or {}).get('hold')
    require(type(hold) in (int, float) and not isinstance(hold, bool) and 0 <= hold <= 1,
            'Wrong Plan hold threshold')
    require(set(release['formats']) == set(FORMATS), 'Wrong format set')
    for kind, manifest in manifests.items():
        record = release['formats'][kind]
        path = weights / f'model.{kind}'
        require(read_json(weights / f'model-{kind}.json') == manifest,
                f'model-{kind}.json: staged manifest differs from the export it came from')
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

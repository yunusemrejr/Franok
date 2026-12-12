"""Create two disjoint pretraining stages with the same validation windows."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def split_corpus(source, dest, cut=64_000_000, dev=131_072):
    meta = json.loads((source / 'manifest.json').read_text())
    for name in ('train.bin', 'dev.bin'):
        spec = meta['files'][name]
        path = source / name
        with path.open('rb') as f:
            if path.stat().st_size != spec['tokens'] * 2 or hashlib.file_digest(f, 'sha256').hexdigest() != spec['sha256']:
                raise ValueError(f'Input mismatch for {name}')
    total = meta['files']['train.bin']['tokens']
    if not 0 < cut < total or not 0 < dev <= meta['files']['dev.bin']['tokens']:
        raise ValueError('Split exceeds available tokens')
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        staging = Path(temp) / 'stages'
        for stage, a, b in [('warm', 0, cut), ('main', cut, total)]:
            folder = staging / stage
            folder.mkdir(parents=True)
            manifest = dict(files={}, tokenizer_sha256=meta['tokenizer_sha256'], train_range=[a, b])
            for name, start, end in [('train.bin', a, b), ('dev.bin', 0, dev)]:
                with (source / name).open('rb') as f, (folder / name).open('wb') as out:
                    f.seek(start * 2)
                    remaining = (end - start) * 2
                    h = hashlib.sha256()
                    while remaining:
                        block = f.read(min(remaining, 1 << 20))
                        if not block:
                            raise ValueError(f'Unexpected EOF in {name}')
                        h.update(block)
                        out.write(block)
                        remaining -= len(block)
                manifest['files'][name] = dict(tokens=end - start, sha256=h.hexdigest())
            (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        staging.rename(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    split_corpus(args.corpus, args.out)

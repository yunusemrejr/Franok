"""Build the two independently licensed, reproducible Franok-1 lookup files.

Supply a directory containing en.xml.gz and kenet.xml. See docs/lexicons.md.
"""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    "en": (
        "en.xml.gz",
        "31f4af16c54b532fd5484d4cc33aee588a31bb5b70683ae8197842fde5b586bc",
    ),
    "tr": (
        "kenet.xml",
        "afe256845a8e8d26ab097eb8efda9627aae61c8018cba69b566adc19699593f5",
    ),
}


def key(text, lang):
    text = unicodedata.normalize("NFC", text).replace("’", "'")
    if lang == "tr":
        text = text.translate(str.maketrans("Iİ", "ıi"))
    return " ".join(text.lower().split())


def records(handle, lang):
    # iterparse never resolves the English file's external DTD.
    members = defaultdict(list)
    for _, node in ET.iterparse(handle):
        if node.tag == "LexicalEntry":
            lemma = node.find("Lemma").get("writtenForm")
            for rank, sense in enumerate(node.findall("Sense")):
                members[sense.get("synset")].append((lemma, rank))
        elif node.tag == "Synset":
            sid = node.get("id")
            yield (
                sid[5:],
                node.get("partOfSpeech"),
                members.pop(sid, []),
                node.findtext("Definition"),
            )
        elif node.tag == "SYNSET":
            names = [
                (word.text, int(word.findtext("SENSE", "1")) - 1)
                for word in node.findall("SYNONYM/LITERAL")
                if word.text
            ]
            yield (
                node.findtext("ID")[6:],
                node.findtext("POS"),
                names,
                node.findtext("DEF"),
            )
        else:
            continue
        node.clear()


def build(directory, target, lang):
    filename, digest = SOURCE[lang]
    source = directory / filename
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected {lang} source digest")
    table = defaultdict(list)
    with (gzip.open if lang == "en" else open)(source, "rb") as stream:
        for sid, pos, names, gloss in records(stream, lang):
            if not gloss or len(gloss) > 580 or not names:
                continue
            gloss = " ".join(gloss.split())
            for word, rank in names:
                k = key(word, lang)
                if (
                    not 2 <= len(k) <= 72
                    or not re.fullmatch(r"[\w '\-]+", k)
                    or not any(c.isalpha() for c in k)
                ):
                    continue
                # Preserve source order within each part of speech. Limit the
                # number of alternate lemmas to keep the payload small.
                others = list(dict.fromkeys(w for w, _ in names if key(w, lang) != k))[
                    :4
                ]
                table[k].append((rank, [word, pos, sid, gloss, others]))
    out = target / "franok1" / f"lex-{lang}.bin"
    out.parent.mkdir(exist_ok=True, parents=True)
    # One constant URL per language, even for absent terms. Double hashing
    # lets a small filter rule out most misses before a full download.
    bloom = bytearray(1 << (18 if lang == "en" else 17))
    size = 0
    with (
        out.open("wb") as dest,
        gzip.GzipFile(
            filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=6
        ) as gz,
    ):
        for k, senses in sorted(table.items()):
            h = 2166136261
            for b in k.encode():
                h = ((h ^ b) * 16777619) & 0xFFFFFFFF
            stride = ((h >> 16) | (h << 16) | 1) & 0xFFFFFFFF
            for i in range(6):
                bit = (h + i * stride) % (8 * len(bloom))
                bloom[bit // 8] |= 1 << (bit % 8)
            senses.sort(key=lambda pair: (pair[0], pair[1][1] != "n"))
            entries = [sense for _, sense in senses[:8]]
            line = (
                k
                + "\t"
                + json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
            data = line.encode()
            size += len(data)
            gz.write(data)
    index = target / "franok1" / f"lex-{lang}-index.bin"
    index.write_bytes(bloom)
    return dict(
        file=out.relative_to(target).as_posix(),
        terms=len(table),
        bytes=out.stat().st_size,
        index=dict(
            file=index.relative_to(target).as_posix(),
            bytes=len(bloom),
            sha256=hashlib.sha256(bloom).hexdigest(),
        ),
        expanded=size,
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "web")
    args = parser.parse_args()
    manifest = {lang: build(args.directory, args.out, lang) for lang in SOURCE}
    (args.out / "lexicon-data.mjs").write_text(
        "// Generated by tools/build_lexicon.py. Data licenses in docs/lexicons.md.\n"
        + "export const lexicons = "
        + json.dumps(manifest, indent=2)
        + ";\n"
    )
    print(manifest)

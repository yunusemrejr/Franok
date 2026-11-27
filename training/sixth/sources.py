"""Resolve source pins and stream typed rows from public datasets."""

import fnmatch
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, HfFileSystem, hf_hub_url


@dataclass(frozen=True)
class Spec:
    name: str
    repo: str
    pattern: str
    lang: str
    kind: str
    share: float
    license: str | list[str]
    revision: str = ""
    files: tuple[str, ...] = ()


FINEWEB_TR = (
    Spec("fineweb-tr", "epfml/FineWeb2-HQ", "*tur_Latn*/*.parquet", "tr", "web", .30, "odc-by"),
    Spec("fineweb-tr", "HuggingFaceFW/fineweb-2", "data/tur_Latn/train/*.parquet", "tr", "web", .30, "odc-by"),
)
CATALOG = (
    Spec("fineweb-edu", "HuggingFaceFW/fineweb-edu", "sample/10BT/*.parquet", "en", "web", .28, "odc-by"),
    Spec("cosmopedia", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2/*.parquet", "en", "edu", .07, "apache-2.0"),
    Spec("wiki-en", "wikimedia/wikipedia", "20231101.en/train-*.parquet", "en", "wiki", .05, "cc-by-sa-3.0"),
    Spec("finemath", "HuggingFaceTB/finemath", "finemath-4plus/*.parquet", "en", "edu", .04, "odc-by"),
    Spec("python-code", "bigcode/self-oss-instruct-sc2-exec-filter-50k", "data/train*.parquet", "en", "code", .04, "odc-by"),
    Spec("stories-en", "roneneldan/TinyStories", "data/train-*.parquet", "en", "stories", .02, "cdla-sharing-1.0"),
    Spec("smol-smoltalk", "HuggingFaceTB/smol-smoltalk", "data/train-*.parquet", "en", "chat", .016, "apache-2.0"),
    Spec("everyday-en", "HuggingFaceTB/everyday-conversations-llama3.1-2k", "data/train_sft-*.parquet", "en", "chat", .004, "apache-2.0"),
    FINEWEB_TR,
    Spec("wiki-tr", "wikimedia/wikipedia", "20231101.tr/train-*.parquet", "tr", "wiki", .08, "cc-by-sa-3.0"),
    Spec("stories-tr", "esat-krky/TinyStories_Turkish", "train/*.arrow", "tr", "stories", .03, "cdla-sharing-1.0"),
    Spec("everyday-tr", "SoAp9035/everyday-conversations-tur", "everyday-conversations.json", "tr", "chat", .005, "apache-2.0"),
    Spec("marul", "MarulAI/Marul-SFT-TR", "marul_sft_tr.jsonl", "tr", "chat", .020, "apache-2.0"),
    Spec("turkish-chat-v3", "serhatkagans/turkish-chat-sft-v3", "data/train-*.parquet", "tr", "chat", .010, "apache-2.0"),
    Spec("turkish-chat-max", "cisimcik/turkish-chat-max-25k", "data/*/train.parquet", "tr", "chat", .010, "apache-2.0"),
    Spec("openorca-tr", "malhajar/OpenOrca-tr", "data/train-*.parquet", "tr", "chat", .025, "mit"),
)
SHA = re.compile(r"[0-9a-f]{40}")
PERMISSIVE_CODE = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "odc-by"}


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def retry(action, exceptions):
    for attempt in range(3):
        try:
            return action(attempt)
        except exceptions:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def pin(entry):
    notes = []
    for spec in entry if isinstance(entry, tuple) else (entry,):
        try:
            info = retry(lambda _: HfApi().dataset_info(spec.repo, token=False, timeout=20), (OSError, requests.RequestException))
            files = tuple(sorted(s.rfilename for s in info.siblings if fnmatch.fnmatchcase(s.rfilename, spec.pattern)))
            license = (info.card_data.get("license") if info.card_data else None) or next(
                (tag.split(":", 1)[1] for tag in info.tags or () if tag.startswith("license:")), None,
            )
            if not (files and SHA.fullmatch(info.sha or "") and not info.gated):
                raise ValueError("missing public training files or commit SHA")
            if not license or (isinstance(license, str) and license == "other"):
                raise ValueError("no specific dataset license declared")
            if not isinstance(license, (str, list)):
                raise ValueError("no specific dataset license declared")
            if spec.kind == "code" and (not isinstance(license, str) or license not in PERMISSIVE_CODE):
                raise ValueError(f"code license is not permissive: {license}")
            return replace(spec, revision=info.sha, license=license, files=files), notes
        except Exception as err:
            notes.append(f"{spec.name}: {spec.repo}: {type(err).__name__}: {str(err).splitlines()[0]}")
    return None, notes


def load_sources(path, workers=8):
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return [Spec(**{**x, "files": tuple(x["files"])}) for x in data["sources"]]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(pin, CATALOG))
    notes = [note for _, errors in results for note in errors]
    for note in notes:
        print(f"Unavailable candidate: {note}", flush=True)
    specs = [spec for spec, _ in results if spec is not None]
    # Preserve each language total, and keep chat's share when another chat source exists.
    final = []
    for lang, total, chat in (("en", .52, .02), ("tr", .48, .07)):
        lang_sources = [s for s in specs if s.lang == lang]
        chat_share = chat if any(s.kind == "chat" for s in lang_sources) else 0
        other_share = total - chat_share if any(s.kind != "chat" for s in lang_sources) else 0
        if not lang_sources:
            raise RuntimeError(f"No usable sources for {lang}")
        for is_chat, weight in ((False, other_share), (True, total - other_share)):
            group = [s for s in lang_sources if (s.kind == "chat") == is_chat]
            denom = sum(s.share for s in group)
            final.extend(replace(s, share=s.share * weight / denom) for s in group)
    atomic_json(path, dict(sources=[asdict(s) for s in final], unavailable=notes))
    return final


def fetch(spec, file, path):
    url = hf_hub_url(spec.repo, file, repo_type="dataset", revision=spec.revision)

    def download(attempt):
        # A retry also refreshes a potentially expired CDN redirect.
        params = {"download": "true", "retry": time.time_ns()} if attempt else None
        with requests.get(url, params=params, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with path.open("wb") as out:
                for block in response.iter_content(4 << 20):
                    out.write(block)
        if not path.stat().st_size:
            raise OSError("Empty response")
        return path

    try:
        return retry(download, (requests.RequestException, OSError))
    except (requests.RequestException, OSError) as err:
        raise RuntimeError(f"Download failed: {spec.repo}@{spec.revision}/{file}") from err


def read_json_array(handle):
    decoder, buf, end = json.JSONDecoder(), "", False

    def more():
        nonlocal buf, end
        chunk = handle.read(1 << 16)
        buf += chunk
        end = not chunk

    def skip_space():
        nonlocal buf
        while True:
            buf = buf.lstrip()
            if buf or end:
                return
            more()

    skip_space()
    if not buf.startswith("["):
        raise ValueError("Expected a JSON array of rows")
    buf = buf[1:]
    skip_space()
    if buf.startswith("]"):
        return
    while True:
        while True:
            try:
                row, offset = decoder.raw_decode(buf)
                break
            except json.JSONDecodeError:
                if end or len(buf) > 16 << 20:
                    raise
                more()
        yield row
        buf = buf[offset:]
        skip_space()
        if buf.startswith("]"):
            return
        if not buf.startswith(","):
            raise ValueError("Expected comma or end of JSON array")
        buf = buf[1:]
        skip_space()


def read_rows(path, kind):
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as data:
            cols = ["text"] if kind not in ("chat", "code") else None
            if cols and "text" not in data.schema_arrow.names:
                raise ValueError(f"Missing text column: {path.name}")
            for batch in data.iter_batches(batch_size=256, columns=cols, use_threads=False):
                yield from batch.to_pylist()
    elif path.suffix == ".arrow":
        with pa.memory_map(str(path)) as file, pa.ipc.open_stream(file) as stream:
            for batch in stream:
                yield from batch.select(["text"]).to_pylist()
    else:
        with path.open(encoding="utf-8") as file:
            if path.suffix == ".jsonl":
                yield from (json.loads(line) for line in file if line.strip())
            else:
                yield from read_json_array(file)


def stream_rows(spec, cache, retain=False, prefetch=True, start_file=0):
    """Keep only the current and next large shard on disk unless reuse is requested."""
    cache = cache / f"{spec.name}-{spec.revision}"
    cache.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="download-", dir=cache) as temp, ThreadPoolExecutor(1) as pool:
        def get(i):
            file = spec.files[i]
            name = f"{i:05d}{Path(file).suffix}"
            final = cache / name
            if final.exists():
                return final
            path = fetch(spec, file, Path(temp) / name)
            if retain or spec.kind == "chat":
                path.replace(final)
                return final
            return path

        indices = iter(range(start_file, len(spec.files)))
        i = next(indices, None)
        if i is None:
            return
        if spec.kind in ("web", "edu", "wiki") and not retain:
            # Range requests avoid fetching FineWeb2-HQ's unused embedding column.
            fs = HfFileSystem(token=False)
            for i in range(start_file, len(spec.files)):
                name = f"datasets/{spec.repo}@{spec.revision}/{spec.files[i]}"
                with fs.open(name, "rb", block_size=2 << 20) as file, pq.ParquetFile(file) as data:
                    for batch in data.iter_batches(batch_size=256, columns=["text"], use_threads=False):
                        yield from ((i, row) for row in batch.to_pylist())
            return
        current = pool.submit(get, i)
        while i is not None:
            path = current.result()
            next_i = next(indices, None)
            if prefetch and next_i is not None:
                current = pool.submit(get, next_i)
            for row in read_rows(path, spec.kind):
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a row object in {spec.name}/{spec.files[i]}")
                if spec.name == "turkish-chat-max":
                    row.setdefault("task_type", Path(spec.files[i]).parent.name)
                yield i, row
            if not retain and spec.kind != "chat":
                path.unlink()
            i = next_i
            if not prefetch and i is not None:
                current = pool.submit(get, i)


def valid_text(value):
    return value.strip() if isinstance(value, str) else ""


def messages(row, spec):
    """Keep complete user/assistant pairs; discard tools, roles we don't train, and reasoning metadata."""
    if row.get("thinking") is True or row.get("has_tools") is True or row.get("tools"):
        return ()
    if spec.name == "turkish-chat-max":
        language = row.get("language_mode") or row.get("prompt_language")
        if language and str(language).lower() not in {"tr", "turkish", "turkish_only", "tr_only", "tur", "türkçe"}:
            return ()
    if spec.name == "openorca-tr":
        turns = (valid_text(row.get("question-turkish")), valid_text(row.get("response-turkish")))
        return turns if all(turns) else ()
    seq = row.get("messages") or row.get("conversations") or row.get("Messages")
    if not isinstance(seq, list):
        return ()
    turns = []
    for i, message in enumerate(seq):
        if not isinstance(message, dict) or message.get("tool_calls"):
            return ()
        role = message.get("role")
        if i == 0 and role == "system":
            continue
        text = valid_text(message.get("content"))
        if not text or role != ("user", "assistant")[len(turns) % 2]:
            return ()
        turns.append(text)
    return tuple(turns) if turns and len(turns) % 2 == 0 else ()


def document(row, spec):
    if spec.kind == "chat":
        return messages(row, spec)
    text = valid_text(row.get("text"))
    if spec.kind == "code" and not text:
        text = "\n\n".join(filter(None, (valid_text(row.get(k)) for k in ("instruction", "response"))))
    return text

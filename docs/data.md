# Franok 0.7 training data

Franok's 0.6 backbone learned from a mix of English and Turkish text, with some code and dialogue, then from complete conversations with the loss on assistant replies only. Version 0.7 reuses those corpora for the frozen network and adds two new kinds of data: rows that teach the Plan and Pick circuits how to label a conversation, and a bilingual sentence corpus that teaches Sense to place English and Turkish texts with the same meaning together. The tokenizer is fitted separately, on a stratified sample of the pretraining sources, and is unchanged in 0.7.

## Pretraining sources

The shares and licence labels below come from the pinned `work/v6/data/sources.json` ledger. The ledger records the repository revision and selected files for each source. These are input weights, not measured shares of tokens seen by the trainer. [Source preparation](../training/sixth/sources.py) uses the pinned dataset card or tag for the licence, which can differ from the fallback label in the code.

| Source | Language | Material | Input share | Upstream licence |
| --- | --- | --- | ---: | --- |
| `HuggingFaceFW/fineweb-edu` | English | Educational web text, 10BT sample | 28% | ODC-BY |
| `HuggingFaceTB/smollm-corpus` | English | Cosmopedia v2 | 7% | ODC-BY |
| `wikimedia/wikipedia` | English | 2023-11-01 snapshot | 5% | CC BY-SA 3.0, GFDL |
| `HuggingFaceTB/finemath` | English | FineMath 4+ | 4% | ODC-BY |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | English | Python code and instructions | 4% | ODC-BY |
| `roneneldan/TinyStories` | English | Short stories | 2% | CDLA-Sharing 1.0 |
| `HuggingFaceTB/smol-smoltalk` | English | Dialogue | 1.6% | Apache 2.0 |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | English | Everyday dialogue | 0.4% | Apache 2.0 |
| `epfml/FineWeb2-HQ` | Turkish | Turkish web text (`tur_Latn`) | 30% | ODC-BY |
| `wikimedia/wikipedia` | Turkish | 2023-11-01 snapshot | 8% | CC BY-SA 3.0, GFDL |
| `esat-krky/TinyStories_Turkish` | Turkish | Short stories | 3% | CDLA-Sharing 1.0 |
| `SoAp9035/everyday-conversations-tur` | Turkish | Everyday dialogue | 0.5% | Apache 2.0 |
| `MarulAI/Marul-SFT-TR` | Turkish | Dialogue | 2% | Apache 2.0 |
| `serhatkagans/turkish-chat-sft-v3` | Turkish | Dialogue | 1% | Apache 2.0 |
| `cisimcik/turkish-chat-max-25k` | Turkish | Dialogue; explicit non-Turkish language modes are excluded | 1% | Apache 2.0 |
| `malhajar/OpenOrca-tr` | Turkish | Translated question and response fields | 2.5% | MIT |
| **Total** | **52% English, 48% Turkish** | | **100%** | |

English dialogue accounts for 2% of the full mixture and Turkish dialogue for 7%. The loader brings in only complete, alternating user/assistant pairs, drops the upstream system message, and rejects rows marked for thinking or tools, or messages containing tool calls. It supplies its own language-specific system prompt. The source files can contain synthetic text; starting from random model weights does not imply that the text itself was all human-written.

[Pretraining preparation](../training/sixth/prepare.py) checks lengths and uses a 128-bit BLAKE2b content digest to deduplicate within each source and assign whole records to train or validation. Validation uses 1% of hash buckets by default, with a higher threshold to target a minimum of two million validation tokens for sources whose train quota is at least 200 million tokens. Each source is read until its train quota (1.2 × input share × corpus goal) and validation minimum are met, or its pinned files run out. The outputs are per-source little-endian uint16 token streams and an atomically updated manifest. [The trainer](training.md#how-the-06-backbone-was-trained) adjusts the input weights for source size.

Prepared 0.6 pretraining corpus: 3,780,301,737 train tokens across 16 sources. See the [manifest](../work/v6/run/data6-manifest.json) and [0.6 evaluation](evaluation/v6/final.md).

## Tokenizer

The [tokenizer trainer](../training/sixth/tokenizer.py) fits byte-level BPE from scratch and writes Hugging Face `tokenizers` JSON. It starts with all 256 byte values. It does not normalize text or add a leading space. The regex isolates word runs including combining marks, individual numeric characters, punctuation runs, and whitespace; the byte-level stage does not split a second time. Python and the browser use the same rule:

```text
 ?[\p{L}\p{M}]+| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+
```

IDs 0–15 are reserved: `PAD=0`, `BOS=1`, `END=2`, `USER=3`, `ASSISTANT=4`, `EN=5`, `TR=6`, `SYSTEM=7`; 8–15 are unused. Text encoding cannot produce these IDs by spelling the markers literally. Text decoding skips all reserved IDs. Version 0.7 keeps this vocabulary, the same reserved IDs and the same chat layout.

Both vocabulary sizes were fitted on the same training sample and measured on the same held-out text within each stratum. The preparation script holds out samples by content hash and measures raw UTF-8 bytes per encoded token. Values are from `work/v6/data/tokenizer-metrics.json`, rounded to three decimals. Higher means the same text took fewer tokens.

| Held-out text | 16,384 pieces | 8,192 pieces |
| --- | ---: | ---: |
| English | 3.626 | 3.260 |
| Turkish | 3.921 | 3.491 |
| Code | 3.637 | 3.373 |
| Chat | 3.953 | 3.522 |

## Supervised conversations

[The SFT builder](../training/sixth/sft.py) combines the training split of the filtered 0.5 dialogue archive (`data/conversations2.jsonl` inside the tarball) with the public chat sources above. It rejects invalid turns, reasoning tags, and model or provider identity claims, with an exception for trusted legacy Franok identity rows. Replies may contain short code blocks, but not Markdown headings, tables, emoji, or unclosed fences. Fenced blocks allow at most 12 interior lines. Reply limits are 120 whitespace-separated words in English and 100 in Turkish.

The builder checks user prompts against the repository's held-out conversations. For prompts with fewer than six content terms it checks normalized exact matches; for longer prompts it checks six-gram overlap and content-word Jaccard similarity of at least 0.3. It deduplicates whole conversations by content digest across the combined inputs and rejects those over 2,048 encoded tokens. It selects equal numbers of English and Turkish conversations, preferring eligible legacy rows and filling from public rows. The [training guide](training.md#how-the-06-backbone-was-trained) describes how these examples are packed.

SFT selected 134,769 conversations per language, filtered for contamination against held-out tests. The short and long sets have 41,489 and 13,417 packed rows respectively. See the [manifest](../work/v6/run/sft-manifest.json) and [0.6 evaluation](evaluation/v6/final.md).

## Rows for Plan and Pick

The 0.7 builder does not reuse all 134,769 SFT conversations. It draws up to 20,000 public conversations per language from the same pinned chat sources, applies the same reply rules and held-out checks, and adds synthetic conversations for the behaviour public chat does not contain. It then packs whole conversations into rows of 2,048 tokens, starting each conversation with its own BOS.

```sh
python -m training.seventh.data --out "$DATA"
```

The defaults keep 20,000 public conversations per language, generate the synthetic families at scale 1, and add 4,000 maker requests and 3,000 look-alike ordinary messages per language. `--per-lang`, `--seq`, `--synth-scale`, `--makers`, `--negatives`, `--seed` and `--cache` change those settings. The build is deterministic for a fixed seed (default 1842).

**Public conversations get weak labels.** No label is written by hand for this corpus. [The label rules](../training/seventh/labels.py) read the user message and the reply that already exists and infer:

- **Intent** from cue words in the message: a bare name or a unit is `fact`, "how do I" is `howto`, arithmetic is `math`, a fenced or `def`/`function` request is `code`, translation or rewriting is `transform`, and so on; `other` when no rule matches.
- **Decision** from what the app would do: `compute` if an exact calculator intercepts the expression, `language` if the user asks for a language other than English or Turkish, `clarify` if the reply is a single short question, `decline` if the reply refuses, `recall` if the user asks what was said earlier. Otherwise `answer`.
- **Format** from the reply: fenced code is `code`, numbered lines are `steps`, bulleted lines are `list`, a bare number or unit is `value`, a reply without line breaks is `line`, anything longer is `paragraph`.
- **Length** from the reply's token count: `brief` up to 16, `short` 17–48, `medium` 49–112, and `long` above 112.
- **Tone** only for design requests, from the subject's own words.

The weak labels follow the reply as written, so they can inherit its mistakes. They teach the shape of a request and its answer, not facts about the world.

**Synthetic conversations fill the gaps.** Each family is generated from seeded templates and word lists in [synth.py](../training/seventh/synth.py), in English and Turkish, and filtered to unique, clean dialogues:

| Family | Per language | What the model sees | What it teaches |
| --- | ---: | --- | --- |
| arithmetic | 2,500 | Exact expressions with a calculator answer | `compute` decisions and exact numbers |
| language | 1,500 | A request in or for a language other than English or Turkish | `language` decisions |
| recall | 2,500 | A short session with a name, locker number, city or plant, then a question about it | `recall` decisions and the earlier-value path |
| chart | 3,000 | Numbers with labels, or a request to chart or tabulate them | `chart` decisions and `label`/`value` tags |
| design | 2,500 | A poster, card or banner request about a subject | `design` decisions, `topic` tags and a tone |
| convert | 2,000 | A quantity and two units | `convert` decisions and `label`/`value` tags |
| timer | 1,200 | A countdown request in minutes, seconds or hours | `timer` decisions and `value` tags |
| negative | 1,500 | Ordinary messages that look like a maker request but are not | Avoid false triggers outside the makers |

[The maker generator](../training/seventh/makers.py) supplies another 4,000 requests per language with their Pick spans, plus 3,000 look-alike ordinary messages per language for the negative cases. `--synth-scale` multiplies the eight family sizes but not the maker and negative counts. The Pick spans are the generator's own marks: `label` for a data label or unit, `value` for a number token, `topic` for a design or chart subject. Ordinary public messages get `none` for every token. A span that cannot be cut exactly on token edges is dropped rather than approximated.

**Rows and files.** A model conversation starts with BOS and a language ID, carries the system prompt in 85% of conversations, and then alternates USER text, END, ASSISTANT. At each ASSISTANT marker the five Plan labels sit in one position of `plan.bin`; every other position is 255 (no label). `pick.bin` holds the Pick class of each user-message token and 255 elsewhere. `mask.bin` marks the tokens the language-model loss scores: assistant replies and their END. `tokens.bin` is uint16. Rows hold whole conversations; a row that fills is padded with PAD and zero loss.

`manifest.json` records the row count, sequence length, example count, seed, label-rule version, held-out test digest, per-source keep counts and per-class counts for all five heads and Pick. The released build holds 8,060 rows of 2,048 tokens made from 68,224 conversations. Its decision labels: answer 75,719, recall 8,549, chart 8,000, design 7,000, convert 6,000, compute 5,001, timer 4,128, language 3,102, decline 821, clarify 424.

## Sense corpus

Sense is trained separately from the Plan rows, on paired English–Turkish texts. [The preparer](../training/seventh/sense.py) reads three sources:

| Source | Records | Material | Text per record |
| --- | ---: | --- | --- |
| SQuAD 2.0 English with the Turkish parallel release on TULAP (`rajpurkar.github.io/SQuAD-explorer`, `tulap.cmpe.bogazici.edu.tr`) | 61,293 | Question and paragraph, both languages, paired by question ID | 4 |
| `malhajar/OpenOrca-tr` | 45,000 | English question and response with their Turkish translations | 4 |
| `sentence-transformers/parallel-sentences`, Tatoeba English–Turkish | 220,000 | Sentence pairs | 2 distinct |

The SQuAD release is CC BY-SA 4.0; Tatoeba publishes its sentence pairs under CC BY 2.0 FR; the OpenOrca-tr repository is pinned as MIT in the 0.6 source ledger. Sources are downloaded from their pinned URLs or Hugging Face revisions and checked against a SHA-256 where the code records one. Text is deduplicated by an NFKC-normalized key, held out at 2.5% of hash buckets (1 in 40) so training and validation never share a text, and filtered to 8–1,100 characters for SQuAD and OpenOrca and 8–440 for Tatoeba. Short records are dropped because a pair of a few characters says too little about meaning.

The corpus holds 766,253 distinct texts: 59,660 SQuAD and 1,633 held-out records, 43,884 and 1,116 OpenOrca records, 214,429 and 5,571 Tatoeba records in the training and validation splits. The browser tokenizer tokenizes every text, using the same NFKC, `İ` → `i` and lowercase normalization as inference, and keeps at most 160 tokens. Training draws a record in one of six column pairs — a question with its own paragraph, or a question or answer with its translation — so the meaning head sees questions, paragraphs and answers, not only one kind of sentence.

Sense data are not packed into language-model rows and carry no Plan labels. The prepared token arrays are cached in a scratch folder and reused when the tokenizer hash matches. See the [training guide](training.md#training-sense) for the objective and measurements.

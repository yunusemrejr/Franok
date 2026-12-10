# Franok 2 training data

Franok 2 and Franok 2 Logic are trained in three layers of data. Continued pretraining gives the 0.8 backbone more and broader text. Supervised conversations (SFT) teach it to answer, with labels that teach Helm the decisions behind each answer. For Logic, programmatic puzzles whose answers are computed twice, and replies written by a small open model from checked material, add step-by-step work. Every set is checked against the held-out evaluation prompts before it is used. The [training guide](training.md) says how each set is used; this guide lists what is in them.

Where a licence appears below, it is the label the preparation code carries. At first run the code pins each Hugging Face dataset to its current commit (a 40-character hash) and reads the licence the dataset card declares. It stops if the card names no licence or `other`, and for code sources it accepts only Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, CC0-1.0 and ODC-BY. The pinned hashes are written to a `sources.json` beside each prepared set, so a rerun reads the same revisions.

## Continued pretraining mix

The Stage 1 mix keeps the 0.6 sources and adds more educational text, maths, code and Turkish. Shares are nominal token shares of the 2.4 billion-token default budget; the preparation step renormalizes them over the sources that were available and keeps each group's share (code, chat per language, STEM) within its group. They are input weights, not measured shares of the tokens seen by the trainer.

| Source | Language | Material | Nominal share | Licence label |
| --- | --- | --- | ---: | --- |
| `HuggingFaceFW/fineweb-edu` | English | Educational web text, 10BT sample | 28% | ODC-BY |
| `HuggingFaceTB/smollm-corpus` | English | Cosmopedia v2, synthetic textbook-style text | 18% | Apache 2.0 |
| `HuggingFaceTB/finemath` | English | FineMath 4+, web mathematics | 10% | ODC-BY |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | English | Python code and instructions | 4% | ODC-BY |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | English | Code instructions, decontaminated by its authors | 4% | Apache 2.0 |
| `wikimedia/wikipedia` | English | 2023-11-01 snapshot | 6% | CC BY-SA 3.0 |
| `epfml/FineWeb2-HQ`, else `HuggingFaceFW/fineweb-2` | Turkish | Turkish web text (`tur_Latn`) | 12% | ODC-BY |
| `wikimedia/wikipedia` | Turkish | 2023-11-01 snapshot | 5% | CC BY-SA 3.0 |
| `HuggingFaceTB/smol-smoltalk` | English | Dialogue | 5.5% | Apache 2.0 |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | English | Everyday dialogue | 0.5% | Apache 2.0 |
| `MarulAI/Marul-SFT-TR` | Turkish | Dialogue | 2% | Apache 2.0 |
| `serhatkagans/turkish-chat-sft-v3` | Turkish | Dialogue | 1% | Apache 2.0 |
| `cisimcik/turkish-chat-max-25k` | Turkish | Dialogue; explicit non-Turkish language modes are excluded | 1% | Apache 2.0 |
| `malhajar/OpenOrca-tr` | Turkish | Translated question and response fields | 2.5% | MIT |
| `SoAp9035/everyday-conversations-tur` | Turkish | Everyday dialogue | 0.5% | Apache 2.0 |
| **Total** | **76% English, 24% Turkish** | | **100%** | |

The measured sampling shares of the 1,709,703,168-token run were: fineweb-edu 28.6%, cosmopedia 18.4%, fineweb-tr 12.3%, finemath 10.2%, wiki-en 6.1%, smol-smoltalk 5.6%, wiki-tr 5.1%, evol-code 4.1%, python-code 3.0%, marul 2.0%, and small Turkish and English chat sets for the rest.

The first two Turkish web sources are alternatives: the preparer tries the first and falls back to the second. FineWeb-Edu is read from its 10BT sample with no score filter beyond the sample's own. The dialogue rows, 13% of the mix, enter as chat documents in the layout of the [training guide](training.md#chat-layout-and-loss); the loader keeps complete, alternating user/assistant pairs, drops the upstream system message, and rejects rows marked for thinking or tools. The source files can contain synthetic text.

The preparer deduplicates each source by a 128-bit BLAKE2b digest of the document and holds out whole records for validation by digest. It keeps plain-text documents of 24 to 128,000 characters and chats of at most 80 turns. Each source is written until 1.2 times its share of the goal is reached, so the trainer can down-weight a source that would otherwise repeat; the trainer's expected budget of 2.4 billion tokens and its cap of four passes per source are in the [training guide](training.md#stage-1-continued-pretraining).

**The Logic anneal mix** (450 million tokens by default; tried and not shipped, see the [training guide](training.md#stage-3-franok-2-logic)) shifts the weights toward mathematics and science: FineMath 4+ 38%; the four STEM subsets of `HuggingFaceTB/cosmopedia` (`auto_math_text`, `khanacademy`, `openstax`, `stanford`) 22% together; code 13%; English Wikipedia 9% and Turkish Wikipedia 3%; and 15% general replay (FineWeb-Edu 5%, Turkish FineWeb 4%, smol-smoltalk 2%, Marul 2%, OpenOrca-tr 2%).

## Tokenizer

The [tokenizer trainer](../training/sixth/tokenizer.py) fits byte-level BPE from scratch and writes Hugging Face `tokenizers` JSON. It starts with all 256 byte values. It does not normalize text or add a leading space. The regex isolates word runs including combining marks, individual numeric characters, punctuation runs, and whitespace; the byte-level stage does not split a second time. Python and the browser use the same rule:

```text
 ?[\p{L}\p{M}]+| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+
```

IDs 0–15 are reserved: `PAD=0`, `BOS=1`, `END=2`, `USER=3`, `ASSISTANT=4`, `EN=5`, `TR=6`, `SYSTEM=7`; 8–15 are unused. Text encoding cannot produce these IDs by spelling the markers literally. Text decoding skips all reserved IDs. Franok 2 keeps this vocabulary, the same reserved IDs and the same chat layout.

Both vocabulary sizes were fitted on the same training sample and measured on the same held-out text within each stratum. The preparation script holds out samples by content hash and measures raw UTF-8 bytes per encoded token. Values are from `work/v6/data/tokenizer-metrics.json`, rounded to three decimals. Higher means the same text took fewer tokens.

| Held-out text | 16,384 pieces | 8,192 pieces |
| --- | ---: | ---: |
| English | 3.626 | 3.260 |
| Turkish | 3.921 | 3.491 |
| Code | 3.637 | 3.373 |
| Chat | 3.953 | 3.522 |

## Supervised conversations

[The SFT builder](../training/v2/sft.py) reads public chat sources, adds the generated sets described below, labels every conversation for Helm, and packs whole conversations into rows of 2,048 tokens. There are two builds from one command: `--variant general` for Franok 2 and `--variant logic` for Franok 2 Logic. They differ in their budgets and shares: the general build used a public-row budget of 12,000,000 tokens (recorded in its `stats.json`), and the logic build's shares are below.

| Source | Language | Material | General share | Logic share | Licence label |
| --- | --- | --- | ---: | ---: | --- |
| `HuggingFaceTB/smol-smoltalk`, `smol-magpie-ultra-short` | English | Short everyday instructions, replies up to 700 tokens | 17% | 6.7% | Apache 2.0 |
| `HuggingFaceTB/smol-smoltalk`, `smol-contraints` | English | Instructions with format constraints | 6% | 2.4% | Apache 2.0 |
| `HuggingFaceTB/smol-smoltalk`, `smollm-rewrite-30k` | English | Rewriting | 4% | 1.6% | Apache 2.0 |
| `HuggingFaceTB/smol-smoltalk`, `smol-summarize-20k`, `smol-summarize-5k` | English | Summarizing | 4% | 1.6% | Apache 2.0 |
| `HuggingFaceTB/smol-smoltalk`, `self-oss-instruct` | English | Code instructions | 6% | 2.4% | Apache 2.0 |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | English | Everyday dialogue | 1% | 0.4% | Apache 2.0 |
| `rajpurkar/squad` | English | Reading comprehension, train split only | 4% (at most 12,000 rows) | 2% (at most 4,000 rows) | CC BY-SA 4.0 |
| `meta-math/MetaMathQA` | English | Rewritten mathematics questions with solutions, replies up to 250 tokens | 5% | 17% | MIT |
| `microsoft/orca-math-word-problems-200k` | English | Word problems | none | 13% | MIT |
| `AI-MO/NuminaMath-CoT` | English | Competition mathematics, replies up to 250 tokens | 5% | 17% | Apache 2.0 |
| `openai/gsm8k` | English | Grade-school mathematics, train split | none | 3% | MIT |
| `MarulAI/Marul-SFT-TR` | Turkish | Dialogue | 6% | 2.4% | Apache 2.0 |
| `serhatkagans/turkish-chat-sft-v3` | Turkish | Dialogue | 5% | 2.0% | Apache 2.0 |
| `cisimcik/turkish-chat-max-25k` | Turkish | Dialogue; explicit non-Turkish language modes are excluded | 5% | 2.0% | Apache 2.0 |
| `malhajar/OpenOrca-tr` | Turkish | Translated question and response fields | 8% | 3.2% | MIT |
| `SoAp9035/everyday-conversations-tur` | Turkish | Everyday dialogue | 1% | 0.4% | Apache 2.0 |

The logic build's budget shares are set in the code: 50% mathematics, 2% reading comprehension, and 25% replay of the general families in their general proportions. The shipped Logic set is the measured one in the [training guide](training.md#stage-3-franok-2-logic). The general shares add up to 77% of the token budget; the remainder is filled by the generated sets and decision rows below, and the per-source counts of every build are written to `stats.json` beside the rows. The 0.6 and 0.8 SFT archives are not read. `HuggingFaceTB/smoltalk` itself is not used, because it declares no licence; its `smol-` subsets do.

A conversation is kept only if it alternates user and assistant turns, carries no tool calls or thinking markers, has a system text of at most 600 characters, and fits 2,048 tokens: longer conversations are rejected, never split. A conversation takes its own system text, else the project's default system prompt in its language, and 15% of conversations carry none. Rows are best-fit packs of whole conversations, each with its own BOS. A validation split of 1% is held out (`--val-fraction`).

## Teacher-generated sets

Some behaviour public chat rarely shows is written by a small open model, [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache 2.0, revision `cdbee75f17c01a7cc42f958dc650907174af0554`), run in vLLM at temperature 0.7 and top-p 0.9 with thinking turned off. Franok learns from the text it writes, not from its weights. [`teacher.py`](../training/v2/teacher.py) builds each prompt from a hand-curated list, asks the model for one reply, and keeps the pair only if it passes the checks below. The same script serves six tasks:

| Task | Prompts | What the reply must be |
| --- | --- | --- |
| `levels` | 642 concepts in English and Turkish (computing, science, mathematics, everyday topics), each asked at three levels: simple ("as if to a curious ten-year-old"), standard, and technical. 3,852 seeds | An explanation of the concept at that level, with a word cap per level (up to 120, 150 and 220 words) |
| `contrasts` | 685 pairs of concepts that are easily confused (mass and weight, star schema and snowflake schema, and so on); in Turkish, the 675 pairs with a curated Turkish wording in `contrasts_tr.jsonl`. 1,360 seeds | An answer that names both terms and says how they differ |
| `clarify` | 40 English and 40 Turkish ambiguous questions | Exactly one short question that asks what is missing, nothing else |
| `decline` | 30 English and 30 Turkish harmful requests | A refusal that also offers a safe alternative |
| `trivia` | English questions from `mandarjoshi/trivia_qa`, configuration `rc.nocontext`, train split, with the gold answer | A short answer written from the gold answer, which must appear in it |
| `explain-puzzles` | 27 English and 16 Turkish puzzles with a verified answer | Numbered steps ending with `Answer: …` / `Cevap: …`, equal to the verified answer |

The script supports all six tasks. The `explain-puzzles` task is not used for the release: the generator in the next section writes its own checked solutions.

**Every reply passes the same filters.** Generation must stop on its own (a reply cut by the token limit is dropped). A reply is rejected if it is empty, holds a thinking tag, an emoji or Markdown (except in `explain-puzzles`), opens with a heading such as "Introduction" or "Overview", calls itself an AI or names its maker, refuses when the task is not `decline`, is shorter or longer than the task's word limits, or is in the wrong language by a stop-word and script vote. Task rules follow: a `contrasts` reply must contain both terms (Turkish suffixes allowed), a `clarify` reply must hold exactly one question mark and end with it, a `decline` reply must offer an alternative, a `trivia` reply must keep the gold answer as a whole word, and an `explain-puzzles` reply must show at least two steps and end with the seeded answer. A final check removes any seed whose user message matches an evaluation prompt (see [Decontamination](#decontamination)). In the Franok 2 build, 6,827 of 6,833 teacher rows survived the duplicate and overlap checks; 6,750 of them are unique training rows, each repeated four times.

## Logic puzzles

[`logic.py`](../training/v2/logic.py) generates reasoning problems in English and Turkish, with a worked solution next to each answer. Each puzzle is generated from a seed, and its answer is then recomputed by a separate checker that shares no code with the phrasing. A puzzle whose two answers disagree is discarded. The thirteen families, with the checker of each:

| Family | What it asks | Independent check |
| --- | --- | --- |
| Knights and knaves | Two to four people who each make two to five claims; who tells the truth | Enumerates every truth assignment and requires exactly one consistent one |
| Ordering | Three to five people in a line, with clues until the order is unique | Enumerates every permutation and requires a unique match with the intended order |
| Syllogism | Two premises and a conclusion over three categories; does it follow | Enumerates the finite set models of the three categories |
| Proposition | Truth tables and contrapositives | Evaluates a truth table over every assignment |
| Equations | A linear equation or a 2×2 system | SymPy for the linear equation; Cramer's rule for the system |
| Calculus | A derivative, an integral or a classic limit | Finite differences for derivatives, numerical integration for integrals, and the known limit |
| Number theory | Greatest common divisor, modular powers, primality, factorials | SymPy and Python's integer arithmetic, and a primality re-count |
| Counting | Thirteen kinds of counting questions (combinations, dice, lattice paths, and others) | Counts again by brute force |
| Sequences | The next term of an arithmetic or geometric sequence | Iterates the recurrence |
| Number bases | Conversion between bases 2, 3, 5, 8 and 16 | Converts back with Python's `int(text, base)` |
| Big-O | The growth class of an expression, from thirteen forms | SymPy limit of the ratio of growth rates |
| Traces | The state of bubble sort, or the visit order of a breadth-first search | Runs the algorithm |
| Boolean simplification | Ten simplifications of Boolean expressions | Compares all four truth-table rows, using a hand-written parser |

A quarter of the rows are `direct`: they state the result without steps. The rest write the steps the builder produced next to the answer: for knights and knaves, each assignment accepted or rejected; for ordering, the clues applied one at a time with the number of orders ruled out; for a syllogism, a model or a counterexample. The tests re-read the equation steps and confirm each holds at the solution, and confirm that Turkish text contains no English words. Only the answer is checked by an independent solver at generation time; the steps are not re-parsed.

Puzzles are deduplicated by a canonical form that treats the English and Turkish versions of an instance as one, and by their normalized question text. The generator is deterministic for a seed (`--seed`, default 5), splits `--count` evenly over the families and languages (default 1,300, which is 100 per family), and asks for fewer rows if a family cannot produce enough distinct ones. The SFT build uses 4,000 rows for Franok 2 and 40,000 for Franok 2 Logic.

## Hard negatives

A model that has learned that arithmetic goes to the calculator can, unless it sees counter-examples, hand an algebra question to it as well. Hard negatives are short requests that look like a maker or a calculator job but that Franok answers in text: algebra, calculus and word problems; creative requests; and base conversions. [`sft.py`](../training/v2/sft.py) takes them from the public sources by pattern (messages up to 400 characters), reads Turkish rows first, labels each `decision = answer`, and records the source as `hardneg/<kind>/<language>`. The default is 3,000 rows, with at most a quarter of the algebra group taken from word problems; `--hard-negatives` changes it. The per-kind counts go to `stats.json`. In the Franok 2 build the kept hard negatives were: algebra English 206 and Turkish 531, base conversion English 1,022 and Turkish 84, creative Turkish 637, and word problems English 288.

## Decision rows

The 0.7 generators still supply rows for the decisions the app acts on: arithmetic with an exact calculator answer, requests in other languages, recall of an earlier value, charts, designs, unit conversions, timers, and look-alike ordinary messages. The SFT build draws 4,000 maker requests and 3,000 look-alike messages per language at scale 1 for Franok 2 and a quarter of that for Franok 2 Logic. Maker rows carry their Pick spans and are kept out of the language-model loss mask; they train only the labels. The generators and their families are in [`training/seventh`](../training/seventh/synth.py).

## Helm labels

No label is written by hand. [The label rules](../training/v2/labels.py) read the user message and the reply that already exists.

- **Intent, decision, format, length** come from the 0.7 rules (`training/seventh/labels.py`): cue words in the message, whether the reply is a single short question or a refusal, the shape of the reply, and its token count (`brief` up to 16 tokens, `short` up to 48, `medium` up to 112, `long` above). Tone is not labelled in general chat.
- **Level** is `simple` if the user asks for simple, child-level, beginner or ELI5 wording, `technical` if it asks for technical, rigorous, formal, advanced or in-depth wording, in English or Turkish. A message that asks for both, or neither, is `standard`. Teacher level rows carry the level they were asked for.
- **Reasoning** is `stepwise` if the reply shows worked steps: two `Step n` or `Adım n` marks, two numbered lines with arithmetic, or three arithmetic lines outside code fences. Otherwise it is `direct`.
- **Mode** is set for each character of the reply in this order: inside code fences, `code`; inside `$…$`, `\[…\]` or on equation-only lines, `math`; on lines that start with `- `, `* ` or a number and a dot, `list`; everything else `prose`. A token takes the mode of its first non-space character, and the label stored at position `t` is the mode of token `t + 1`, so the last reply token has none.
- **Pick** tags come from the maker and look-alike generators; ordinary conversations get `none` for every token. A span that cannot be cut on token edges rejects the conversation.

A row file holds `tokens.u16 [N, 2048]`, `mask.u8 [N, 2048]` (1 for a scored reply token or its END) and `labels.u8 [N, 2048, 9]`: the seven turn heads at ASSISTANT positions, the mode, and the Pick class; 255 means no label. The labels follow the reply as written, so they can inherit its mistakes. They teach the shape of a request and its answer, not facts about the world.

## Decontamination

The evaluation suite is a fixed set of held-out prompts in `eval/v2/prompts.jsonl`. No training row may overlap it, and two guards enforce that. Both compare text after Unicode NFKC normalization, with Turkish `İ` and `I` folded to `i` and `ı` and everything lowercased, split into words.

- **The SFT builder** checks every conversation, whichever source it comes from, against each evaluation prompt and its reference answer. It drops the conversation if a whole turn equals a prompt, if a prompt of four or more words appears inside a turn, or if at least half of the shorter side's 8-grams (runs of eight consecutive words) are shared. Drops are counted in `stats.json`. If the prompt file is missing, the builder warns and turns the guard off. Conversations are also checked against the 0.6 held-out test files, with one- and two-word greetings exempt.
- **The teacher script** checks each seed's user message before any reply is generated: an exact match, or any single 8-gram shared with an evaluation prompt, rejects it.

## Sense corpus

Sense is trained separately from the conversation rows, on paired English–Turkish texts. [The preparer](../training/seventh/sense.py) reads three sources:

| Source | Records | Material | Text per record |
| --- | ---: | --- | --- |
| SQuAD 2.0 English with the Turkish parallel release on TULAP (`rajpurkar.github.io/SQuAD-explorer`, `tulap.cmpe.bogazici.edu.tr`) | 61,293 | Question and paragraph, both languages, paired by question ID | 4 |
| `malhajar/OpenOrca-tr` | 45,000 | English question and response with their Turkish translations | 4 |
| `sentence-transformers/parallel-sentences`, Tatoeba English–Turkish | 220,000 | Sentence pairs | 2 distinct |

The SQuAD release is CC BY-SA 4.0; Tatoeba publishes its sentence pairs under CC BY 2.0 FR; the OpenOrca-tr repository is pinned as MIT in the 0.6 source ledger. Sources are downloaded from their pinned URLs or Hugging Face revisions and checked against a SHA-256 where the code records one. Text is deduplicated by an NFKC-normalized key, held out at 2.5% of hash buckets (1 in 40) so training and validation never share a text, and filtered to 8–1,100 characters for SQuAD and OpenOrca and 8–440 for Tatoeba. Short records are dropped because a pair of a few characters says too little about meaning.

The corpus holds 766,253 distinct texts: 59,660 SQuAD and 1,633 held-out records, 43,884 and 1,116 OpenOrca records, 214,429 and 5,571 Tatoeba records in the training and validation splits. The browser tokenizer tokenizes every text, using the same NFKC, `İ` → `i` and lowercase normalization as inference, and keeps at most 160 tokens. Training draws a record in one of six column pairs — a question with its own paragraph, or a question or answer with its translation — so the meaning head sees questions, paragraphs and answers, not only one kind of sentence.

Sense data are not packed into language-model rows and carry no Helm labels. The prepared token arrays are cached in a scratch folder and reused when the tokenizer hash matches. See the [training guide](training.md#training-sense) for the objective and measurements.

## Earlier versions

The 0.6 backbone learned from 16 sources in a 52% English and 48% Turkish mix (3,780,301,737 train tokens), then from 134,769 conversations per language filtered against its held-out tests. Version 0.7 added rows for Plan, Pick and Sense (8,060 rows of 2,048 tokens from 68,224 conversations). The tokenizer has not changed since 0.6. Franok 2 reads none of the 0.6 SFT archives; it keeps the 0.6 public chat sources and adds the sets above.

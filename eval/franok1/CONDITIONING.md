# Does Franok-1 use the question?

**2026-12-12.** The released four-block Polish adapter gave the reference answer a higher probability under the correct question in 54 of 110 comparisons. Giving the prompt more weight at decoding time raised development loss. Neither of the two low-rank updates earned a release. The app, GGUF, WebGPU shards and Polish weights are unchanged.

## Paired question swap

For every answerable item, score the **same** reference tokens after the real question, the next question within the same language and category (wrapping at the end), and an empty user turn. Reference tokens include the end marker. All three conditions have the same answer prefix at each prediction. Exclude unanswerable items because they share refusal targets. Lower cross-entropy (CE, nats per answer token) is better. A preference means the correct question gave a lower total loss than the swapped question.

| Held-out set | Preferred | Correct question CE | Swapped question CE | Empty question CE |
|---|---:|---:|---:|---:|
| Base | 61/110 | 7.354 | 7.350 | 7.464 |
| Base + Polish | 54/110 | 5.828 | 5.846 | 6.182 |
| Base + Polish, English | 26/55 | 4.776 | 4.825 | 5.292 |
| Base + Polish, Turkish | 28/55 | 6.881 | 6.866 | 7.072 |

Polish reduces answer loss substantially even when the question is wrong. A preference count measures sensitivity to the pairing. It cannot establish factual correctness. The 110 items cover 55 topics in two languages, and each question also serves as a control.

For each head independently, select the scale that minimizes development CE for logits `actual + scale * (actual - empty)`. Both heads selected zero from 0, 0.25, 0.5, 1 and 2. All nonzero settings hurt on the 56 development questions. This result concerns a specific empty-turn control and fixed scales.

## Two adapter trials

The trainer caches frozen states and learns a rank-32 update to the final Polish down projection, with 96,256 trainable parameters. It adds a pairwise loss that rewards making the reference more likely after the correct question. The merge preserves the existing inference format. Both runs use the same 224 short local examples, 112 per language, excluding benchmark prompts and reserved phrases. Selection requires lower development CE and at least as many correct pair preferences as the original checkpoint.

| Run | Learning rate | Pair loss weight | Epochs | Final dev CE | Preferred | Selected epoch |
|---|---:|---:|---:|---:|---:|---:|
| Original | — | — | 0 | 5.418 | 37/56 | 0 |
| First | 0.002 | 2 | 8 | 6.419 | 32/56 | 0 |
| Second | 0.0003 | 10 | 4 | 5.473 | 35/56 | 0 |

Both selected exports matched the original checkpoint byte for byte. As a diagnostic, the final **unselected** step of the second run was compared with the release. The CPU test used the three largest held-out prompt-length groups (19, 20 and 21 tokens including chat markers) and one paraphrase group (14 tokens). Each pair used identical sampling draws, seed 1729, temperature 0.4, top-p 0.9, standard guards and a 28-token limit.

| Generated replies | Released Polish | Experimental step |
|---|---:|---:|
| Answerable items with an accepted string | 1/38 | 0/38 |
| Incorrect refusal on answerable items | 11/38 | 2/38 |
| Correct refusal on unanswerable items | 8/16 | 3/16 |
| Paraphrases with an accepted string | 0/19 | 0/19 |

The single accepted string was a false positive. The Namib Desert question elicited a sentence about a river that happened to mention “Atlantic”. The adapter changed 43 of 54 held-out replies, with no verified gain in answers. This short one-seed comparison is a regression check. It does not estimate broad capability.

## Reproduction

Run from the root of the GitHub checkout, or from `research/conditioning/` on the model hubs. Use the published `native_hf/` and `polish/` directories under a common directory specified by `MODEL`. Install the dependencies in `requirements.txt` first. Use fresh output directories. The commands use the CPU.

```sh
mkdir -p work
python -m unittest tests.test_franok1_conditioning
python -m eval.franok1.conditioning --native "$MODEL/native_hf" --polish "$MODEL/polish" --output work/pairing.json
python -m training.franok1.contrast --native "$MODEL/native_hf" --polish "$MODEL/polish" --out work/first
python -m training.franok1.contrast --native "$MODEL/native_hf" --polish "$MODEL/polish" --out work/second --weight 10 --lr 0.0003 --epochs 4 --keep-last
python -m eval.franok1.compare_polish --native "$MODEL/native_hf" --polish "$MODEL/polish" --candidate work/second/last-experimental --output work/replies.json --max-tokens 28 --largest 3
```

The [aggregate results and input hashes](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/conditioning-results.json) include each development epoch. The comparison can run on both complete splits by omitting `--largest`. Check the response text before treating an alias match as a correct answer.

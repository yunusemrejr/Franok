# Franok-1 on a sample of ARC-Easy

**2026-12-12.** On the same 96 multiple-choice science questions, Franok-1 selected 30 correct answers, Franok-1 with Polish selected 28 and SmolLM2-135M selected 58. These are the scores normalized by answer length. The results provide no support for a state-of-the-art claim.

| Model | Per character | Unnormalized | Per character without question | Question lift |
|---|---:|---:|---:|---:|
| Franok-1 | 30/96 | 29/96 | 31/96 | 32/96 |
| Franok-1 + Polish | 28/96 | 28/96 | 31/96 | 29/96 |
| SmolLM2-135M | 58/96 | 68/96 | 33/96 | 52/96 |

Removing the question left both Franok-1 scores close to their original levels. The smaller model lost 25 correct selections. This is consistent with the [separate question-swap results](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/CONDITIONING.md). It does not show that every individual prediction is insensitive to the question.

Of the 38 questions on which only one of Franok-1 with Polish and SmolLM2-135M was correct, 34 favored SmolLM2 and four favored Franok-1 with Polish. The corresponding counts for the base model were 33 and five. The comparator was used only for evaluation. The deployed models have not changed.

## Method

We fixed the sample before scoring. From the [AI2 ARC-Easy test split](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy), keep questions with four choices, sort by SHA-256 of the UTF-8 ID and take the first 96. The questions are in English. Random guessing has an expected score of 24/96. This small sample cannot establish a general model ranking. Training contamination was not audited.

Each model starts with its own beginning-of-sequence token. The [evaluation harness format](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/arc_easy.yaml) supplies the zero-shot prompt `Question: {question}\nAnswer:`. Score each continuation with a leading space, without an end marker, using the model’s tokenizer. Rank choices by summed log probability divided by the number of characters in the original option. The reader sees no list of alternatives in the prompt. No tools, app retrieval, decoder guards or sampling are involved.

The table also reports unnormalized log probability, the same length-normalized score with the question deleted, and the change in summed log probability when the question is supplied. Treat the extra columns as diagnostics. The comparator is the [SmolLM2-135M base checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2). All three sets of results were computed locally in float32 using the same evaluator. This does not reproduce a full leaderboard protocol or measure chat behavior.

## Reproduce

Use the project’s Python environment with PyTorch 2.8, Transformers 4.57.6, PyArrow 26 and the dependencies in `requirements.txt`. Run in the repository root or the model hub’s `research/conditioning` directory. Set `MODEL` to the parent directory of the released `native_hf` and `polish` folders. The optional comparison uses only local safetensors. Neither the comparison weights nor the dataset are bundled.

```sh
mkdir -p work/arc
hf download allenai/ai2_arc --repo-type dataset --revision 210d026faf9955653af8916fad021475a3f00453 ARC-Easy/test-00000-of-00001.parquet --local-dir work/arc
hf download HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 config.json tokenizer.json model.safetensors --local-dir work/arc/baseline
python -m unittest tests.test_franok1_arc
python -m eval.franok1.arc --native "$MODEL/native_hf" --polish "$MODEL/polish" --data work/arc/ARC-Easy/test-00000-of-00001.parquet --baseline work/arc/baseline --output work/arc/results.json
```

See [input hashes and paired counts](arc-results.json). The paired tests use two-sided binomial probabilities over discordant predictions. Each pair is aligned by question ID. The reported p-values are unadjusted.

# Franok-1 bilingual language checkpoint

This is the base for the Franok-1 2.9 instruction adapter. It contains the original Franok-1 architecture and tokenizer with 159,989,760 additional English and Turkish training tokens. For chat, use the instruction model in the app. This checkpoint predicts text and has no new chat adapter merged into it.

Download the `continuation/2.9.0/native_hf` directory from [Hugging Face](https://huggingface.co/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct/tree/main/continuation/2.9.0) or [ModelScope](https://www.modelscope.ai/models/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct/files). Use the [Franok implementation](https://github.com/yunusemrejr/Franok/tree/6cccbe3d36df79ff7d7bdb2723523a5370245a83/training/franok1) to load these weights. From the repository root, with PyTorch and the project dependencies installed, run the following to check the model on CPU.

```python
from pathlib import Path
from training.franok1.polish import load_backbone

model = load_backbone(Path("continuation/2.9.0/native_hf"), "cpu")
print(model.config.max_position_embeddings)  # 16384
```

## What changed

The starting model was Franok-1, trained from scratch by the project. The continuation used 55% English and 45% Turkish by packed token budget. The sources were [Simple English, English and Turkish Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and the Turkish portion of [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ). See `training/corpus.json` beside the weights for revisions, source terms, filtering, split rules and file digests. The Wikipedia extracts are attributed to Wikipedia contributors under CC BY-SA 3.0 / GFDL. FineWeb2-HQ lists ODC-BY 1.0 and uses Common Crawl material. The source texts are excluded from this distribution.

| Stage | Sequence length | Updates | Training tokens | Initial validation loss | Final validation loss |
|---|---:|---:|---:|---:|---:|
| Warm-up | 512 | 3,906 | 63,995,904 | 6.1821 | 2.9438 |
| Main | 1,024 | 5,859 | 95,993,856 | 2.9151 | 2.7028 |

Each optimizer update covered 16,384 tokens. The trainer skipped the incomplete last batch of each split. The main run moved from a Tesla T4 to an L4 at step 3,300, preserving optimizer state, sample order and effective batch size. Precision changed from FP16 to BF16. The two stages used different sequence lengths, so compare loss within each row. The 16,384-token context limit comes from the architecture. These runs do not establish long-context recall.

## Evaluation before instruction tuning

| Test | Original | Continued |
|---|---:|---:|
| English development answers preferred with the matching question | 15/28 | 16/28 |
| Turkish development answers preferred with the matching question | 11/28 | 21/28 |
| English answer loss, lower is better | 5.1025 | 5.3717 |
| Turkish answer loss, lower is better | 9.1206 | 4.9303 |
| ARC-Easy, length-normalized | 30/96 | 33/96 |
| ARC-Easy, question removed | 31/96 | 35/96 |

The paired development test compares the likelihood of the same answer under a matching and a swapped prompt. Turkish answer loss improved, while English loss rose. On the [fixed ARC-Easy sample](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/ARC.md), removing questions still gave a higher score. These results do not establish improved science reasoning or chat accuracy. The evaluation used the native decoder without retrieval or the Polish adapter. Exact counts and input hashes are in `evaluation/` beside the checkpoint.

The SHA-256 of `native_hf/model.safetensors` is `2611a290ed1efb2e996a58f5405132b48c00f22ec627310513a37177d2c3a668`. Use this exact file when applying adapters trained on this continuation. An adapter trained against the older Franok-1 base is incompatible.

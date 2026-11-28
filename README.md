# Franok 0.6.0

Franok is an experimental English–Turkish language model by Yunus Emre Vurgun. It runs on your device in a browser or as an Ubuntu app. The model has 48,472,816 parameters and was trained from random initialization. It uses no base model or distilled weights; teacher-written dialogues are training data.

[Chat in your browser](https://franok.yunusemrevurgun.com/) · [Download for Ubuntu](https://franok.yunusemrevurgun.com/downloads/ubuntu) · [Weights on Hugging Face](https://huggingface.co/yunusemrejr/Franok/tree/main/releases/v0.6.0)

## Chat locally

The browser downloads the 34.85 MB Q4 weights before the first reply. Franok 0.5's Q4 file was 196 MB. The Downloads page lists the Q4 and Q8 builds and the Ubuntu installer. To find an earlier turn in the current chat, open Search. It matches words by default. Turn on **Search by meaning across English and Turkish** to find related turns even when they use different words or the other language.

Install the [v0.6.0 Debian package](https://github.com/yunusemrejr/Franok/releases/tag/v0.6.0) on amd64 Ubuntu:

```sh
sudo apt install ./franok_0.6.0_amd64.deb
```

For a source installation, see the [deployment guide](docs/deployment.md#ubuntu).

The C runtime uses WebAssembly SIMD, with a relaxed-SIMD build where supported. It uses int8 activations and Q4 or Q8 weights in groups of 32. A site or app with cross-origin isolation can split matrix work across up to four shared-memory threads with bit-identical results; otherwise the runtime uses one thread. It processes the prompt in blocks of 16 tokens. When a follow-up extends a saved or live conversation state, the runtime processes only the new tokens. State snapshots can be saved and restored.

On an AMD Ryzen 5 7530U, Node WASM with relaxed SIMD and four threads measured Q4 decode at 434.4 tokens/s at position 32 and prefill at 953 tokens/s. With one thread, Q4 measured 174.6 tokens/s decode and 550 tokens/s prefill. See the [0.6 evaluation](docs/evaluation/v6/final.md) for Q8 and longer prefixes.

## Trace the architecture

The 12 layers repeat three gated delta layers and one sliding-window attention layer, with model width 512. A delta layer updates a fixed-size state per head. Attention reads only the last 512 positions, so its cost does not grow beyond that window. Echo, in layer 7 (the eighth layer), looks for exact matches to the current one- to four-token suffix among the most recent 262,144 positions and reads what followed each match. Echo's per-position key and value store is the only session memory that grows with the conversation, up to that cap.

Open **Architecture** in the app to trace Echo and the delta state. See the [architecture guide](docs/architecture.md) for the equations and parameter counts. The [Franok 0.5 film](https://youtu.be/XtNThi_pBjM) covers the earlier routing architecture.

## Train or inspect the model

Pretraining ran for 180.13 minutes on one A100 80 GB GPU at about 221,000 tokens per second, processing 2.33 billion tokens. The 3.78-billion-token training corpus came from 16 sources. Chat fine-tuning then trained on assistant tokens.

- [Training stages and reproduction commands](docs/training.md)
- [Dataset sources, licences and attributions](docs/data.md)
- [Model card and evaluation](docs/MODEL_CARD.md)
- [Packaging, Namecheap and Cloudflare deployment](docs/deployment.md)

Build the SIMD runtime with `bash runtime/build.sh`.

## Evaluation

- On the 50-turn conversation set, a blind judge passed Franok 0.6 on 29 turns against 14 for Franok 0.5 and 10 for LFM2-350M.
- Long-session needle recall was 0/24 exact per language at each tested length with Echo enabled and disabled.

See the [0.6 evaluation](docs/evaluation/v6/final.md) for methods, results and limitations.

Earlier evaluation reports: [0.5](docs/evaluation/v5/final.md), [0.4](https://github.com/yunusemrejr/Franok/blob/14f0e0248dc4c9d083710d7f51094286a82d0c6f/docs/evaluation/v4/final.md), [0.3](https://github.com/yunusemrejr/Franok/blob/14f0e0248dc4c9d083710d7f51094286a82d0c6f/docs/evaluation/v3/final.md), [0.2](https://github.com/yunusemrejr/Franok/blob/14f0e0248dc4c9d083710d7f51094286a82d0c6f/docs/evaluation/v2/README.md) and [0.1](https://github.com/yunusemrejr/Franok/blob/14f0e0248dc4c9d083710d7f51094286a82d0c6f/docs/evaluation/README.md). For training before 0.6, see the [archived Colab notebook](https://colab.research.google.com/github/yunusemrejr/Franok/blob/14f0e0248dc4c9d083710d7f51094286a82d0c6f/training/Franok.ipynb).

## Licence and attribution

Franok's code and trained weights are [MIT licensed](LICENSE). The source datasets retain their own licences; see the [data guide](docs/data.md) for the credits and pinned revisions.

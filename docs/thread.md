# Thread

Thread is a small trained network that reads a conversation for Franok. It has 3,562,537 parameters, takes the same 16,384-token vocabulary as every Franok model since 0.6, and works with Franok 0.8, Franok 2 and Franok 2 Logic without changing their weights. Franok writes the reply; Thread decides what the reply is about.

Once per user message, Thread reads up to four earlier turns and the new message and returns three things:

- **Act**: what the message does. One of `new`, `follow` (a further question that needs the conversation: "what do plants need for it?"), `deeper` (more detail or examples), `simpler` (the same again, more simply), `rewrite` (change the last reply: shorter, funnier, a list, a haiku), `switch` (a change of topic), `correct` ("no, I meant…") and `social` (thanks, greetings).
- **Carry**: for every token of the earlier turns, whether the new message refers back to it. The app puts the referred words into the message ("What do plants need for photosynthesis?") before it looks up solvers, facts and notes.
- **Words**: a distribution over the vocabulary for the reply. The part that comes from this conversation, over and above how common a word is, becomes a logit bias on up to 64 words while Franok writes.

## What the app does with it

| Act | Context Franok reads | Steering |
| --- | --- | --- |
| `new`, `switch` | the new message only | word bias; a longer reply for why and how questions |
| `follow`, `correct` | the last exchange and the message with its referent | notes of the referred topic; word bias |
| `deeper` | the last exchange | Helm length `long`, at least 60 tokens |
| `simpler` | the last exchange | Helm level `simple`, the topic's note at the simple level |
| `rewrite` | the new message with the last reply as the text to work on | a reply that repeats the last one is retried |
| `social` | the last exchange | no bias |

The margin says how a message was read ("Follow-up on photosynthesis.", "New topic."). Without Thread, or when it cannot load, the app answers as 2.1 did.

## Architecture

```text
BOS · earlier turns (role, ≤40 user / ≤72 assistant tokens, END) · USER message (≤64 tokens) END
  → token embedding 16,384 × 96 → 192, + position (352) + segment (older / last exchange / message)
  → 4 pre-norm encoder blocks, width 192, 4 heads, feed-forward 768, GELU
  → act:   [BOS state ; mean of the message] → 192 → 8
  → carry: every token → 1
  → words: [BOS state ; mean of the message] → 96 → tied token embedding + bias → 16,384
```

The browser format `franok-thread-v1` stores the embedding and every matrix as int8 with one scale per row and the rest as float32: 3.9 MB. `web/thread.mjs` runs it in a worker of its own.

## Training

The Franok models stay frozen; only Thread learns. On one Colab A100:

1. **Start from Franok's own vocabulary.** The token embedding is initialised from the first 96 principal components of Franok 2's embedding table.
2. **Distil sentence meaning.** The mean-pooled encoder learns to match `intfloat/multilingual-e5-small` embeddings of English and Turkish sentences from the training conversations.
3. **Learn the three tasks together.** Act by class-weighted cross-entropy; carry by token tagging whose labels come from the words a standalone rewrite takes from earlier turns (the QuReTeC approach); words by the bag-of-words loss of dialogue CVAEs, IDF-weighted over the reply's tokens. A first message placed after an unrelated conversation is added as a `new` example, so a fresh question late in a chat is not tied to the old topic.

Conversation windows come from HuggingFaceTB/smol-smoltalk (Apache-2.0), HuggingFaceH4/ultrachat_200k (MIT), QReCC (CC BY-SA 3.0, its human rewrites included) and the Turkish rows of CohereForAI/aya_dataset (Apache-2.0). Qwen3-30B-A3B-Instruct-2507 (Apache-2.0) labelled each window with its act, a standalone rewrite and the carried words; wrote follow-ups to order so that the rare acts are as common as the frequent ones; and translated a share of both into Turkish.

The code is in `training/thread/`: `data.py`, `teacher.py`, `model.py`, `train.py`, `export.py`.

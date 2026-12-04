"""Small CPU integration test for the eighth-generation training stages."""
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

from franok.echo import Config, Model, ASSISTANT, END
from training.sixth.tokenizer import train_tokenizer
from training.eighth import data, synth
from training.eighth.common import batch_from_examples, load_model, loss_for
from training.eighth.train_base import train as base_train
from training.eighth.train_lora import train as lora_train


def main():
    os.environ['FRANOK_V8_OFFLINE'] = '1'
    torch.set_num_threads(1)
    torch.manual_seed(4)
    texts = ['The project lead is Mira. The access code is 4172. The team meets in Ankara. '
             'Who is leading the project? Understood. You are Franok. Answer in English. '
             'A box has pencils and receives more. How many now?'] * 20
    texts += ["Proje sorumlusu Deniz. Erişim kodu 4172. Ekip Ankara kentinde buluşacak. "
              "Hangi dosyayı açmamı istiyorsun? Sen Franok'sun. Türkçe yanıt ver."] * 20
    tok = train_tokenizer(texts, vocab_size=400)
    train_entities = {value.casefold() for pool in synth.POOLS['train'].values() for value in pool}
    val_entities = {value.casefold() for pool in synth.POOLS['val'].values() for value in pool}
    assert train_entities.isdisjoint(val_entities)
    for key in synth.POOLS['train']:
        assert set(synth.POOLS['train'][key]).isdisjoint(synth.POOLS['val'][key]), key
    for lang in ('en', 'tr'):
        for generator in (synth.recall, synth.reading, synth.reasoning):
            train = {tuple(generator(tok, seed, lang, split='train')[0]) for seed in range(24)}
            val = {tuple(generator(tok, seed, lang, split='val')[0]) for seed in range(24)}
            assert train.isdisjoint(val), (lang, generator.__name__)
    cfg = Config.v8(vocab=tok.get_vocab_size(), width=64, layers=4, kinds='GGGG', echo_layers=(),
                    g_heads=2, g_dim=32, ffn=96, plan_layer=1, plan_width=32,
                    sense_width=0, vault_layers=(1,), vault_heads=2, vault_kv_heads=1,
                    vault_dim=16, vault_chunk=16, vault_topk=2, lora_rank=4)
    model = Model(cfg)
    row = data.example(tok, 'B', 7, 256, 'val_needle')
    ids, mask, _ = row
    active = False
    for token, supervised in zip(ids, mask):
        if token == ASSISTANT:
            active = True
            assert not supervised
        elif token == END and active:
            assert supervised
            active = False
        else:
            assert supervised == active
    batch = batch_from_examples([data.example(tok, 'B', 5, 256)], 'cpu')
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    model.eval()
    before = loss_for(model, *batch[:2], batch[2])[0].item()
    model.train()
    for _ in range(2):
        opt.zero_grad(); loss_for(model, *batch[:2], batch[2])[0].backward(); opt.step()
    model.eval()
    after = loss_for(model, *batch[:2], batch[2])[0].item()
    assert after < before, (before, after)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        base_train(model, tok, root / 'stage_a', [(2, 256)], tokens_per_step=256, eval_every=2)
        restored = load_model(root / 'stage_a' / 'best.safetensors')
        base_train(restored, tok, root / 'stage_a', [(2, 256)], tokens_per_step=256, eval_every=2, resume=True)
        base_train(restored, tok, root / 'stage_b', [(2, 256)], stage='B', tokens_per_step=256, eval_every=2)
        restored = load_model(root / 'stage_b' / 'best.safetensors')
        report = lora_train(restored, tok, root / 'final', steps_per_adapter=2, calibration_steps=2, seq=256)
        weights = load_file(str(root / 'final' / 'model.safetensors'))
        assert weights
        for index, name in enumerate(('general', 'reason', 'memory', 'turkish')):
            if not report[name]['kept']:
                assert all(not tensor[index].count_nonzero() for key, tensor in weights.items() if '.ffn.lora.' in key and key.endswith('_B'))
        assert (root / 'stage_a' / 'train_state.pt').is_file()
        assert (root / 'stage_b' / 'log.jsonl').is_file()
    print(f'v8 train smoke passed; fixed-batch loss {before:.4f} -> {after:.4f}')


if __name__ == '__main__':
    main()

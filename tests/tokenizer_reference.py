"""Reference ids for the Franok 0.6 pre-tokenizer, from the Hugging Face tokenizers library."""
import json
import sys
from tokenizers import Regex, Tokenizer, pre_tokenizers

PATTERN = r" ?[\p{L}\p{M}]+| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"
if len(sys.argv) != 3:
    sys.exit("usage: tokenizer_reference.py <tokenizer.json> <lines.json>")
tok = Tokenizer.from_file(sys.argv[1])
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(PATTERN), behavior="isolated", invert=False),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])
with open(sys.argv[2], encoding="utf-8") as f:
    lines = json.load(f)
json.dump([tok.encode(line).ids for line in lines], sys.stdout)

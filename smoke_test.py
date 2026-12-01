"""Offline integration test with a tiny causal LM and integer-answer tasks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from scroll_rollout import Completion, PromptState, collect, normalize


def check_rollout():
    class FixedBoundary:
        def randint(self, low, high):
            return min(6, high)

    calls = []
    def generate(tokens, n, limit):
        calls.append((tokens, n, limit))
        if len(calls) == 1:
            return [Completion([idx] * limit, [-float(idx)] * limit) for idx in [3, 1, 2, 4]]
        return [Completion([9], [-.7]) for _ in range(n)]

    state = PromptState()
    group = collect(generate, [11, 12], state, FixedBoundary(), 4, 10, 4)
    assert group.segment.tokens == [3] * 6
    assert calls == [([11, 12], 4, 6), ([3] * 6 + [11, 12], 4, 4)]
    assert normalize([1, 1]) == [0., 0.]
    state.observe(.25, 8, .01)
    assert state.success.value == .625 and state.length.value == 8
    state.observe(-1, 12, 20)
    assert 0 < state.success.value < .625 and 8 < state.length.value < 12


def run():
    check_rollout()
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vocab = {"<unk>": 0, "<eos>": 1, "1": 2, "2": 3}
        raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>")
        tokenizer.save_pretrained(root / "tiny")
        model = GPT2LMHeadModel(GPT2Config(vocab_size=4, n_positions=32, n_embd=16, n_layer=1,
                                          n_head=2, bos_token_id=1, eos_token_id=1))
        model.save_pretrained(root / "tiny")
        rows = [{"prompt": " ".join("1" if (i >> j) & 1 else "2" for j in range(5)), "answer": 1+i%2}
                for i in range(32)]
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist([{"prompt": [{"role": "user", "content": r["prompt"]}],
                                              "reward_model": {"ground_truth": str(r["answer"])}}
                                             for r in rows]), root / "tasks.parquet")
        (root / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        for data in ("tasks.parquet", "tasks.jsonl"):
            dest = root / Path(data).suffix.lstrip(".")
            cmd = [sys.executable, str(Path(__file__).with_name("train.py")), "--model", str(root / "tiny"),
                   "--data", str(root / data), "--output", str(dest), "--device", "cpu",
                   "--steps", "2", "--prompts", "3", "--mini-batch", "2",
                   "--group-size", "4", "--max-prompt", "8", "--max-response", "4",
                   "--block-size", "2", "--lr", ".001"]
            subprocess.run(cmd, check=True, env=dict(os.environ, OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false"))
            trained = AutoModelForCausalLM.from_pretrained(dest).eval()
            assert any(not torch.equal(a,b) for a,b in zip(model.parameters(), trained.parameters()))
            assert all(torch.isfinite(p).all() for p in trained.parameters())
            tokens = AutoTokenizer.from_pretrained(dest)("1", return_tensors="pt").input_ids
            with torch.no_grad():
                assert trained.generate(tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                                        max_new_tokens=1, pad_token_id=1).shape[-1] == 2
            print(f"SCRoll ({data}): checkpoint reload and generation passed", flush=True)


if __name__ == "__main__":
    run()

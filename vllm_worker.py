"""Collect one on-policy batch for train.py using stock vLLM."""
import json
import os
import random
import sys
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

from scroll_rollout import Estimate, PromptState, VLLMSampler, collect
from train import make_batch


def main(root):
    from vllm import LLM
    args = Namespace(**json.loads((root / "request.json").read_text()))
    ngpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    engine = LLM(model=args.model, tensor_parallel_size=ngpus, seed=args.seed,
                 block_size=args.block_size, enable_prefix_caching=True,
                 max_model_len=args.max_prompt + args.max_response)
    sampler = VLLMSampler(engine)
    rng = random.Random(args.seed)
    states = {int(idx): PromptState(Estimate(**s["success"]), Estimate(**s["length"]))
              for idx, s in args.states.items()}

    def sample(idx, q):
        return collect(sampler, q, states[idx], rng, args.group_size, args.max_response, args.block_size)

    batch = make_batch(args.order, args.data, states, sample, engine.get_tokenizer())
    (root / "result.json").write_text(json.dumps(
        [(idx, asdict(group), raw, adv) for idx, group, raw, adv in batch]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

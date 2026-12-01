"""SCRoll trainer for integer-answer math problems."""
import argparse
import json
import random
import re
import os
import tempfile
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from policy import TorchSampler, downstream_loss, kl_estimate, token_logprobs, upstream_loss
from scroll_rollout import Group, Completion, PromptState, collect, normalize


def score(text, answer):
    # DAPO asks for an explicit final answer. Ignore intermediate numbers.
    last_line = text.strip().splitlines()[-1] if text.strip() else ""
    result = re.fullmatch(r"\s*(?:answer\s*:\s*)?\$?\s*(?:\\boxed\{\s*([+-]?\d+)\s*\}|([+-]?\d+))\s*\$?\s*[.!]?\s*",
                          last_line, re.IGNORECASE)
    if result:
        return 1 if int(result.group(1) or result.group(2)) == int(answer) else -1
    return -1


def read_data(path, tokenizer, max_prompt):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    else:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    examples = {}
    for row in rows:
        prompt = row["prompt"]
        if isinstance(prompt, list) and tokenizer.chat_template:
            tokens = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
        else:
            text = prompt if isinstance(prompt, str) else "\n".join(m["content"] for m in prompt)
            tokens = tokenizer.encode(text, add_special_tokens=True)
        if not 0 < len(tokens) <= max_prompt:
            continue
        question = tuple(tokens)
        target = int(row["answer"] if "answer" in row else row["reward_model"]["ground_truth"])
        if question in examples and examples[question] != target:
            raise ValueError("Duplicate tokenized prompt with conflicting targets")
        examples[question] = target
    return [(list(q), answer) for q, answer in examples.items()]


def train_batch(model, reference, optimizer, batch, mini_batch):
    # Each item is a prompt group from one frozen behavior policy.
    active = [x for x in batch if x[1].segment.tokens]
    upstream = {x[0]: a for x, a in zip(active, normalize([x[3] for x in active]) if active else [])}
    for start in range(0, len(batch), mini_batch):
        chunk = batch[start:start + mini_batch]
        up_groups = sum(bool(g.segment.tokens) for _, g, *_ in chunk)
        down_tokens = sum(len(o.tokens) for _, g, *_ in chunk for o in g.outcomes)
        optimizer.zero_grad(set_to_none=True)
        for idx, group, rewards, _ in chunk:
            if group.segment.tokens:
                p = token_logprobs(model, group.question, group.segment.tokens)
                loss = upstream_loss(p, p.new_tensor(group.segment.logprobs), upstream[idx])
                (.5 * loss.mean() / up_groups).backward()
            for out, adv in zip(group.outcomes, normalize(rewards)):
                p = token_logprobs(model, group.downstream_prompt, out.tokens)
                loss = downstream_loss(p, p.new_tensor(out.logprobs), adv)
                with torch.no_grad():
                    ref = token_logprobs(reference, group.downstream_prompt, out.tokens)
                loss = loss + .001 * kl_estimate(ref - p)
                (.5 * loss.sum() / down_tokens).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


def make_batch(order, data, states, sample, tokenizer):
    batch = []
    for idx in order:
        q, answer = data[idx]
        group = sample(idx, q)
        raw = [score(tokenizer.decode(o.tokens, skip_special_tokens=True), answer) for o in group.outcomes]
        advantage = fmean(raw) - (2 * states[idx].success.value - 1)
        batch.append((idx, group, raw, advantage))
    return batch


def vllm_batch(args, order, data, states, model, tokenizer, step):
    # The worker samples one fixed policy snapshot and exits before the update.
    from dataclasses import asdict
    with tempfile.TemporaryDirectory(prefix="scroll-rollout-") as tmp:
        root = Path(tmp)
        snapshot = args.model
        if step > 1:
            snapshot = str(root / "policy")
            model.save_pretrained(snapshot)
            tokenizer.save_pretrained(snapshot)
        request = {
            "model": snapshot, "order": order, "data": data,
            "states": {idx: asdict(states[idx]) for idx in order}, "seed": args.seed + step,
            "group_size": args.group_size, "max_response": args.max_response,
            "max_prompt": args.max_prompt, "block_size": args.block_size,
        }
        (root / "request.json").write_text(json.dumps(request))
        worker = Path(__file__).with_name("vllm_worker.py")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.rollout_gpus,
                   VLLM_WORKER_MULTIPROC_METHOD="spawn")
        subprocess.run([sys.executable, str(worker), str(root)], env=env, check=True)
        result = json.loads((root / "result.json").read_text())
    return [(idx, Group(g["question"], Completion(**g["segment"]),
                        [Completion(**o) for o in g["outcomes"]]), raw, advantage)
            for idx, g, raw, advantage in result]


def load_policy(args):
    if args.shard:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise ValueError("--shard requires at least two visible CUDA devices")
        # Reserve space for Adam, gradients, a frozen reference and activations.
        limits = {i: int(torch.cuda.get_device_properties(i).total_memory * .12)
                  for i in range(torch.cuda.device_count())}
        limits["cpu"] = 0
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                     device_map="balanced", max_memory=limits)
        if any(str(device) in ("cpu", "disk") for device in model.hf_device_map.values()):
            raise ValueError("Insufficient GPU memory for training; choose a smaller model or more GPUs")
        return model.eval()
    return AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device).eval()


def train(args):
    if args.output.exists():
        raise ValueError(f"Choose a new output directory: {args.output}")
    if min(args.steps, args.mini_batch, args.max_prompt, args.lr) <= 0 or args.prompts < 2:
        raise ValueError("Expected positive training settings and at least two prompts")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_policy(args)
    capacity = getattr(model.config, "max_position_embeddings", None)
    if capacity and args.max_prompt + args.max_response > capacity:
        raise ValueError(f"Prompt and response budgets exceed model context length of {capacity}")
    reference = load_policy(args)
    reference.requires_grad_(False)
    data = read_data(args.data, tokenizer, args.max_prompt)
    if len(data) < args.prompts:
        raise ValueError(f"Need {args.prompts} distinct eligible prompts, found {len(data)}")
    states = defaultdict(PromptState)
    sampler = TorchSampler(model, model.generation_config.eos_token_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.1)
    for step in range(1, args.steps + 1):
        # Sample distinct prompts in proportion to tracker uncertainty.
        order = sorted(range(len(data)), key=lambda i: rng.expovariate(states[i].priority()))[:args.prompts]
        if args.backend == "torch":
            def sample(idx, q):
                return collect(sampler, q, states[idx], rng, args.group_size, args.max_response, args.block_size)
            batch = make_batch(order, data, states, sample, tokenizer)
        else:
            batch = vllm_batch(args, order, data, states, model, tokenizer, step)
        optimizer.param_groups[0]["lr"] = args.lr * min(step / 10, 1.)
        train_batch(model, reference, optimizer, batch, args.mini_batch)
        with torch.no_grad():
            for idx, group, raw, _ in batch:
                total_kl, n = 0., 0
                for out in group.outcomes:
                    current = token_logprobs(model, group.downstream_prompt, out.tokens)
                    total_kl += kl_estimate(current - current.new_tensor(out.logprobs)).sum().item()
                    n += len(out.tokens)
                states[idx].observe(fmean(raw), len(group.segment.tokens) + n/len(raw), total_kl / n)
        print(json.dumps({"step": step, "mean_outcome_reward": fmean(fmean(x[2]) for x in batch)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".scroll-save-") as tmp:
        staged = Path(tmp) / "checkpoint"
        model.save_pretrained(staged)
        tokenizer.save_pretrained(staged)
        staged.rename(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Hugging Face model name or model directory")
    p.add_argument("--data", type=Path, required=True, help="DAPO parquet or JSONL with prompt and integer answer")
    p.add_argument("--output", type=Path, required=True, help="New directory for final weights and tokenizer")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--prompts", type=int, default=128)
    p.add_argument("--mini-batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-prompt", type=int, default=1024)
    p.add_argument("--max-response", type=int, default=3072)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", action="store_true", help="Distribute model layers across visible CUDA GPUs")
    p.add_argument("--backend", choices=["torch", "vllm"], default="torch")
    p.add_argument("--rollout-gpus", default="0", help="CUDA device IDs visible to the vLLM worker")
    train(p.parse_args())

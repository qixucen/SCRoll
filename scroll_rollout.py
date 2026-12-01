"""Two-stream sampling with policy-independent request construction."""
from dataclasses import dataclass, field
from math import sqrt, isfinite
from statistics import fmean, pstdev


@dataclass
class Completion:
    tokens: list[int]
    logprobs: list[float]

    def __post_init__(self):
        if len(self.tokens) != len(self.logprobs) or not all(map(isfinite, self.logprobs)):
            raise ValueError("Expected a finite sampled log probability for each generated token.")

    def prefix(self, n):
        return Completion(self.tokens[:n], self.logprobs[:n])


@dataclass
class Estimate:
    value: float
    count: float = 0.0

    def update(self, observation, retention):
        self.count = retention * self.count + 1
        self.value += (observation - self.value) / self.count


@dataclass
class PromptState:
    success: Estimate = field(default_factory=lambda: Estimate(0.5))
    length: Estimate = field(default_factory=lambda: Estimate(1024.0))

    def priority(self):
        p = max(0.0, min(1.0, self.success.value))
        return sqrt(p * (1 - p)) + 0.05

    def observe(self, reward, length, kl):
        retention = min(0.96, max(0.875, 2 ** (-max(0.0, kl) / 8)))
        self.success.update((reward + 1) / 2, retention)
        self.length.update(length, retention)


@dataclass
class Group:
    question: list[int]
    segment: Completion
    outcomes: list[Completion]

    @property
    def downstream_prompt(self):
        return self.segment.tokens + self.question


def aligned_length(length, prompt_length, block_size):
    """Round down when a boundary exists. Keep the available length otherwise."""
    aligned = length - (prompt_length + length) % block_size
    return aligned if aligned >= 0 else length


def collect(generate, question, state, rng, group_size=8, max_response=3072, block_size=16):
    """generate(prompt_ids, n, max_tokens) must sample the current policy at T=1."""
    if not question or group_size < 2 or max_response < 2 or block_size < 1:
        raise ValueError("Expected a prompt, G >= 2, response budget >= 2 and positive block size.")
    cut = rng.randint(0, min(int(state.length.value), max_response - 1))
    cut = aligned_length(cut, len(question), block_size)
    segment = Completion([], [])
    if cut:
        candidates = generate(question, group_size, cut)
        if len(candidates) != group_size:
            raise ValueError("Incomplete upstream group")
        prefixes = []
        for sample in candidates:
            size = len(sample.tokens)
            if size > cut:
                raise ValueError("Upstream sample exceeds budget")
            used = cut if size == cut else aligned_length(size // 2, len(question), block_size)
            prefixes.append(sample.prefix(used))
        # An empty prefix carries no token-level likelihood. Rank nonempty candidates.
        ranked = sorted((c for c in prefixes if c.tokens), key=lambda c: -fmean(c.logprobs))
        if ranked:
            segment = ranked[len(ranked) // 2]

    limit = max_response - len(segment.tokens)
    outcomes = generate(segment.tokens + question, group_size, limit)
    if len(outcomes) != group_size or any(not 0 < len(c.tokens) <= limit for c in outcomes):
        raise ValueError("Incomplete downstream group or invalid response length")
    return Group(question, segment, outcomes)


def normalize(values):
    mean, spread = fmean(values), pstdev(values)
    return [(x - mean) / max(spread, 1e-8) for x in values]


class VLLMSampler:
    """Use the public offline API of a caller-owned stock vLLM engine."""
    def __init__(self, engine):
        self.engine = engine

    def __call__(self, prompt, n, max_tokens):
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=1.0, top_p=1.0, top_k=-1,
                                max_tokens=max_tokens, logprobs=1, detokenize=False)
        output, = self.engine.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)
        return [Completion(list(o.token_ids), [step[t].logprob for t, step in zip(o.token_ids, o.logprobs, strict=True)])
                for o in output.outputs]

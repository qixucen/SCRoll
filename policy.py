"""Single-device training backend and token-level surrogates."""
import torch
from scroll_rollout import Completion


def token_logprobs(model, prompt, response):
    ids = torch.tensor([prompt + response], device=model.get_input_embeddings().weight.device)
    logits = model(ids, use_cache=False).logits[0, len(prompt) - 1:-1].float()
    return -torch.nn.functional.cross_entropy(logits, ids[0, len(prompt):].to(logits.device), reduction="none")


class TorchSampler:
    def __init__(self, model, eos):
        self.model = model
        self.eos = set(eos if isinstance(eos, (tuple, list)) else [eos])

    @torch.inference_mode()
    def __call__(self, prompt, n, max_tokens):
        ids = torch.tensor([prompt] * n, device=self.model.get_input_embeddings().weight.device)
        live = torch.ones(n, device=ids.device, dtype=torch.bool)
        records = [Completion([], []) for _ in range(n)]
        cache = None
        for _ in range(max_tokens):
            out = self.model(ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            probs = out.logits[:, -1].float().log_softmax(-1)
            ids = torch.multinomial(probs.exp(), 1)
            chosen = probs.gather(1, ids).flatten().tolist()
            for j, (t, lp) in enumerate(zip(ids.flatten().tolist(), chosen)):
                if live[j]:
                    records[j].tokens.append(t)
                    records[j].logprobs.append(lp)
                    if t in self.eos:
                        live[j] = False
            if not live.any():
                break
        return records


def kl_estimate(log_ratio):
    # Nonnegative sampled k3 estimate; log_ratio = log(target) - log(sampling policy).
    diff = log_ratio.clamp(-20, 20)
    return diff.expm1() - diff


def upstream_loss(logp, old, advantage):
    ratio = (logp - old).clamp(-20, 20).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)


def downstream_loss(logp, old, advantage):
    weight = (logp - old).detach().clamp(-20, 20).exp().clamp(max=1.28)
    return -weight * advantage * logp

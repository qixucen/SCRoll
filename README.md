# SCRoll

[Skip-Connected Rollouts for Mid-Trajectory Rewards in GRPO](https://aclanthology.org/2026.findings-emnlp.934/) · Findings of EMNLP 2026

SCRoll scores an intermediate reasoning segment using the answers sampled from it. This release pairs the upstream update with the CISPO downstream objective used in the paper.

## Install

Use Python 3.11.

```bash
git clone https://github.com/qixucen/SCRoll.git
cd SCRoll
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run a local training check

```bash
python smoke_test.py
```

The check builds a tiny language model and tokenizer locally. It trains SCRoll for two iterations on each supported data format, checks that the weights changed, and generates a token with each saved checkpoint. The temporary models are cleaned up when the test exits.

## Prepare data

```bash
mkdir -p data
curl --fail --location --retry 3 \
  https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/main/data/dapo-math-17k.parquet \
  -o data/dapo-math-17k.parquet
```

The loader reads chat messages from `prompt` and integer labels from `reward_model.ground_truth`. It uses the tokenizer's chat template when available. For custom data, use JSON Lines with one string prompt and one integer answer per line. Ask the model to put its integer answer on the last line. The verifier accepts a bare integer, `Answer: 42`, or a boxed integer. Overlength prompts are filtered before sampling.

## Train

This command trains with two prompts per rollout batch and writes a Hugging Face checkpoint to a new directory. Choose a small model for the first run.

```bash
python train.py --model Qwen/Qwen2.5-0.5B-Instruct \
  --data data/dapo-math-17k.parquet --output runs/first-scroll \
  --device cuda --prompts 2 --mini-batch 2 \
  --steps 2 --group-size 4 --max-response 128
```

For a larger run, select a paper backbone with `--model Qwen/Qwen2.5-Math-7B` or a local Llama-3.2-3B-Instruct checkpoint. Defaults are 500 rollout batches, 128 prompts per batch, 32 prompts per optimizer update, group size 8, a 1,024-token prompt limit and a 3,072-token combined segment and response limit. The segment and downstream losses each have weight 0.5.

The PyTorch backend samples from the current model. Training uses FP32 parameters and AdamW. The downstream KL penalty uses a frozen reference model. Use `--shard` on a multi-GPU Linux machine to distribute model layers across the visible devices. The trainer prints the mean unshaped outcome reward per rollout batch. The final checkpoint includes the tokenizer and can be loaded with `AutoModelForCausalLM.from_pretrained("runs/first-scroll")`.

### vLLM rollouts on Linux with CUDA

Install the optional engine in the same environment.

```bash
python -m pip install -r requirements.txt 'vllm==0.8.5.post1'
```

For example, on an eight-GPU node with 80 GB per GPU, reserve six devices for training and two for generation.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python train.py \
  --model Qwen/Qwen2.5-Math-7B --data data/dapo-math-17k.parquet \
  --output runs/qwen-math-scroll --shard \
  --backend vllm --rollout-gpus 6,7
```

The worker samples candidate segments from the original question, takes the upper median by mean token NLL, prepends the chosen segment to the question, and samples the downstream group once. Both stages use ordinary generation requests with prefix caching enabled. Each worker loads the current policy snapshot and exits before the optimizer update. Allow temporary disk space for one model snapshot; `TMPDIR` can point to local scratch. This synchronization adds startup and disk I/O per rollout batch. Reported paper throughput and benchmark scores have not been reproduced with this package.

## Sampling conventions

The split is rounded down to a cache-block boundary when feasible. If generation ends before the requested split, the candidate uses half the realized length before alignment. When no block boundary fits, it keeps that available length. Empty segments carry no upstream loss. The return baseline and expected length have independent discounted counts. The signed segment reward is the mean of the same downstream group's correctness rewards. Within-group advantages and the batch of upstream advantages use population standard deviations. CISPO clips its detached token importance weight at 1.28. The trainer prints all available command-line options with `python train.py --help`.

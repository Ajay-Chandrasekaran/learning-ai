# Learning vLLM: progress notes

_Last updated: 28 December 2026_

**Goal:** learn how LLM inference engines work by installing, serving and measuring models with vLLM.

**Status:** `Qwen/Qwen3-0.6B` is being served by vLLM 0.36.0 on a rented RTX 2000 Ada (16 GB).

## What we've done

### 1. Checked the laptop
- Intel i5-13420H, 16 GB RAM, Intel UHD graphics, WSL2.
- No supported GPU for vLLM. The CPU build is possible (AVX2 only, "limited features") but slow.
- `--torch-backend` picks the **PyTorch** build. It does not choose vLLM's own backend.

### 2. Tried AWS (Mumbai, ap-south-1)
- GPU quotas start at 0, are counted in vCPUs, are **per region**, and are separate for spot and on-demand.
- On-demand G/VT quota was approved (8 vCPUs). The spot quota is still 0.
- Added a public subnet in ap-south-1c. A VPC spans a region; each subnet belongs to one AZ.
- g4dn.xlarge and g6.xlarge both failed with **insufficient capacity**. Quota is permission, not availability.
- SSM Session Manager can replace SSH: no inbound ports, but it needs an IAM role and outbound internet access.
- EBS survives a stop. Instance NVMe does not.

### 3. Moved to RunPod
- Ubuntu template, RTX 2000 Ada, 50 GB container disk, global volume at `/workspace`.
- Installed vLLM 0.36.0 with PyTorch 2.14.0 (CUDA 13.2) and started the server in `tmux`.

### Problems we hit

| Problem | Cause | Fix |
|---|---|---|
| `Operation not permitted` during `uv venv` | The template puts caches on the global volume, which can't set file permissions | Move caches to `/root/.cache` |
| `Permission denied (publickey)`, later `Connection refused` | The pod started without the SSH key, and later without an SSH server | Add the key, run `ssh-keygen -A`, start `ssh` |
| "FlashInfer kernels are disabled" | Precompiled kernels are not included with vLLM | `vllm download-kernels` |

## Rebuilding a pod

Everything outside `/workspace` is lost when a pod stops.

```bash
# Keep caches off the global volume
cat >> ~/.bashrc <<'RC'
export UV_CACHE_DIR=/root/.cache/uv
export PIP_CACHE_DIR=/root/.cache/pip
export HF_HOME=/root/.cache/huggingface
RC
source ~/.bashrc

# Install
mkdir -p /root/vllm-001 && cd /root/vllm-001
uv venv --python 3.14 --seed
source .venv/bin/activate
uv pip install vllm --torch-backend=auto
vllm download-kernels

# Check
python -c "import torch, vllm; print(vllm.__version__, torch.cuda.is_available())"
```

Serve:

```bash
tmux new -s vllm
source /root/vllm-001/.venv/bin/activate
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --max-model-len 8192
```

Detach with `Ctrl+B`, then `D`. Return with `tmux attach -t vllm`.

Connect from the laptop with a tunnel, so port 8000 is never public:

```bash
ssh root@<pod-ip> -p <port> -i ~/.ssh/id_ed25519 -L 8000:localhost:8000
```

## What to learn

Links are in [vllm-bookmarks.html](vllm-bookmarks.html), in reading order.

- [ ] Attention, heads, and what K and V are
- [ ] KV cache: what it stores and why it saves work
- [ ] Inference arithmetic: estimating memory and speed
- [ ] Prefill vs decode, time to first token, and tokens per second
- [ ] Continuous batching
- [ ] PagedAttention and prefix caching
- [ ] Quantization: FP8, AWQ, and the accuracy trade-off
- [ ] How vLLM's scheduler and engine fit together

### Exercise: KV cache size

`bytes per token = 2 (K and V) x layers x KV heads x head dimension x bytes per value`

Qwen3-0.6B has 28 layers, 8 KV heads, a head dimension of 128, and 2 bytes per value.

- My estimate per token:
- My estimate of tokens that fit:
- From the vLLM log ([first-run.log](first-run.log)):
  ```
  GPU KV cache size: 113,664 tokens, Maximum concurrency for 8,192 tokens per request: 13.88x
  Extended KV cache to 1776 blocks (12.14 GiB).
  ```
- Why is most of the GPU memory in use for a 1.5 GB model?

## To do

**Next**
- [ ] Send a request with `curl` and read `finish_reason` and `usage`
- [ ] Complete the KV cache exercise
- [ ] Write `client.py` with the OpenAI SDK and streaming
- [ ] Turn the rebuild steps into `setup.sh`

**Then**
- [ ] Write `offline.py` using vLLM's `LLM` class
- [ ] Send many requests at once and watch throughput change
- [ ] Benchmark with `vllm bench serve`, running it on the pod
- [ ] Change `--max-model-len`, `--gpu-memory-utilization` and `--max-num-seqs` one at a time and record the results
- [ ] Serve `Qwen/Qwen3-4B`, then a quantized 8B model
- [ ] Try structured output and tool calling

**Later**
- [ ] Compare with llama.cpp or Ollama on the laptop
- [ ] Run the official vLLM Docker image on EC2 when GPU capacity is available
- [ ] Deploy it on ECS or EKS
- [ ] Monitor `/metrics` with Prometheus and Grafana

## Cost and safety
- **Terminate the pod after each session.** A running pod bills even when idle.
- Keep the RunPod balance above zero, or global volumes can eventually be deleted.
- AWS budget alerts only send emails. They don't stop instances.
- Never commit `.pem` files, private keys or tokens.

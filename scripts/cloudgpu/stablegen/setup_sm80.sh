#!/bin/bash
# D55 StableGen env setup — sm80 (A800-80GB, Ampere), CUDA 12.1 stable stack, non-interactive.
# Base AutoDL image (ubuntu20.04 py38 cu118) + conda py3.12 + torch 2.5.1 cu121.
# ComfyUI TRELLIS.2 nodes pure-torch (flexgemm) — no kernel compilation. bf16 weights (no fp8 on sm80).
# SkinTokens: uv venv py3.11 + torch 2.5.1 cu121 + flash-attn 2.7.4.post1 (sm80 wheels mature).
# Caller: nohup bash setup_sm80.sh > /root/setup.log 2>&1 &  then poll /root/setup.done.
set +e
export DEBIAN_FRONTEND=noninteractive
echo "=== STAGE0 system $(date -u +%FT%TZ) ==="
nvidia-smi
df -h /
source /etc/network_turbo 2>/dev/null && echo "network_turbo ON" || echo "no network_turbo"
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
apt-get install -y aria2 git-lfs >/dev/null 2>&1

echo "=== STAGE1 base torch smoke ==="
python -c "import torch; print('base torch', torch.__version__, 'cap', torch.cuda.get_device_capability(), torch.cuda.get_device_name())"
CAP=$(python -c "import torch; print(torch.cuda.get_device_capability()[0])" 2>/dev/null)
echo "CAP=$CAP (expect 8 for sm80)"

WORK=/root/autodl-tmp; [ -d "$WORK" ] || WORK=/root
mkdir -p "$WORK"

echo "=== STAGE2 ComfyUI env (conda py3.12 + torch 2.5.1 cu121) ==="
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source /root/miniconda3/bin/activate
conda create -n comfy python=3.12 -y 2>&1 | tail -2
conda activate comfy
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -2
python -c "import torch; print('comfy torch', torch.__version__, 'cap', torch.cuda.get_device_capability(), 'bf16', torch.cuda.is_bf16_supported())"
cd "$WORK"
[ -d ComfyUI ] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git 2>&1 | tail -1
cd ComfyUI
pip install -r /root/requirements-comfyui-sm80.txt 2>&1 | tail -3
python -c "import comfy.options, comfy.ldm.trellis2.vae, comfy_extras.nodes_trellis2; print('TRELLIS2 native import OK')" 2>&1 | tail -2
python -c "import transformers; from transformers import Qwen2VLForConditionalGeneration; print('transformers', transformers.__version__, 'Qwen2VL OK')" 2>&1 | tail -2
echo "COMFY_STAGE_RC=$?"

echo "=== STAGE3 SkinTokens env (uv py3.11 + torch 2.5.1 cu121) ==="
cd "$WORK"
[ -d SkinTokens ] || git clone --depth 1 https://github.com/VAST-AI-Research/SkinTokens.git 2>&1 | tail -1
cd SkinTokens
pip install uv 2>&1 | tail -1
uv venv --python 3.11 .venv 2>&1 | tail -1
source .venv/bin/activate
uv pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -2
uv pip install -r requirements.txt 2>&1 | tail -2
# flash-attn sm80: prebuilt wheel expected for torch2.5/cu12/cp311; cap source-build time.
timeout 300 uv pip install flash-attn==2.7.4.post1 --no-build-isolation 2>&1 | tail -2
python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" 2>&1 | tail -1 || echo "FLASH_ATTN_MISSING -> use SDPA fallback"
python -c "import torch, transformers, trimesh, open3d; print('skintokens deps OK torch', torch.__version__)" 2>&1 | tail -1
deactivate 2>/dev/null

echo "=== STAGE4 done $(date -u +%FT%TZ) ==="
conda activate comfy
python -c "import torch; print('FINAL cap', torch.cuda.get_device_capability(), 'vram_GB', round(torch.cuda.get_device_properties(0).total_memory/1e9,1))"
echo "CAP=$CAP" > /root/setup.done
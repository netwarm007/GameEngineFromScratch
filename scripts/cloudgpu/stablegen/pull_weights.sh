#!/bin/bash
# D55 one-click weight pull (~78GB, bf16 — safe for sm80 AND sm120; no fp8 needed).
# Source: huggingface.co if reachable (network_turbo), else hf-mirror.com. aria2c 16-conn resume.
# Run inside comfy conda env (huggingface-cli for Qwen3-0.6B). Caller polls /root/pull.done.
set +e
source /etc/network_turbo 2>/dev/null
WORK=/root/autodl-tmp; [ -d "$WORK" ] || WORK=/root
cd "$WORK"
if curl -s -m 10 -o /dev/null -w "%{http_code}" https://huggingface.co/api/models/microsoft/TRELLIS.2-4B | grep -q 200; then
  BASE=https://huggingface.co; echo "SOURCE: huggingface.co (main)"
else
  BASE=https://hf-mirror.com; echo "SOURCE: hf-mirror.com (fallback)"
fi
export HF_ENDPOINT=$BASE
mkdir -p ComfyUI/models/{diffusion_models,vae,clip_vision,text_encoders,loras}
mkdir -p SkinTokens/experiments/articulation_xl_quantization_256_token_4 SkinTokens/experiments/skin_vae_2_10_32768 SkinTokens/models

fetch() { # repo src_path dest_dir dest_name
  local url="$BASE/$1/resolve/main/$2"
  mkdir -p "$3"
  if [ -f "$3/$4" ]; then echo "SKIP $4"; return; fi
  echo "PULL $4 <- $1/$2"
  if command -v aria2c >/dev/null; then
    aria2c -x16 -s16 -c --file-allocation=none -d "$3" -o "$4" "$url" 2>&1 | tail -2
  else
    wget -c -O "$3/$4" "$url" 2>&1 | tail -2
  fi
}

fetch Comfy-Org/TRELLIS.2 diffusion_models/trellis_2_bf16.safetensors ComfyUI/models/diffusion_models trellis_2_bf16.safetensors
fetch Comfy-Org/TRELLIS.2 vae/trellis_2_shape_vae_bf16.safetensors ComfyUI/models/vae trellis_2_shape_vae_bf16.safetensors
fetch Comfy-Org/TRELLIS.2 vae/trellis_2_texture_vae_bf16.safetensors ComfyUI/models/vae trellis_2_texture_vae_bf16.safetensors
fetch Comfy-Org/TRELLIS.2 clip_vision/dino_v3_vit_l.safetensors ComfyUI/models/clip_vision dino_v3_vit_l.safetensors
fetch Comfy-Org/Qwen-Image-Edit_ComfyUI split_files/diffusion_models/qwen_image_edit_2509_bf16.safetensors ComfyUI/models/diffusion_models qwen_image_edit_2509_bf16.safetensors
fetch Comfy-Org/Qwen-Image_ComfyUI split_files/text_encoders/qwen_2.5_vl_7b.safetensors ComfyUI/models/text_encoders qwen_2.5_vl_7b.safetensors
fetch Comfy-Org/Qwen-Image_ComfyUI split_files/vae/qwen_image_vae.safetensors ComfyUI/models/vae qwen_image_vae.safetensors
fetch Comfy-Org/marigold-v2-0 loras/marigold_v2_albedo.safetensors ComfyUI/models/loras marigold_v2_albedo.safetensors
fetch Comfy-Org/marigold-v2-0 loras/marigold_v2_normals.safetensors ComfyUI/models/loras marigold_v2_normals.safetensors
fetch Comfy-Org/marigold-v2-0 vae/marigold_v2_albedo_vae.safetensors ComfyUI/models/vae marigold_v2_albedo_vae.safetensors
fetch Comfy-Org/marigold-v2-0 vae/marigold_v2_normals_vae.safetensors ComfyUI/models/vae marigold_v2_normals_vae.safetensors
fetch VAST-AI/SkinTokens experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt SkinTokens/experiments/articulation_xl_quantization_256_token_4 grpo_1400.ckpt
fetch VAST-AI/SkinTokens experiments/skin_vae_2_10_32768/last.ckpt SkinTokens/experiments/skin_vae_2_10_32768 last.ckpt

echo "PULL Qwen3-0.6B (SkinTokens backbone)"
huggingface-cli download Qwen/Qwen3-0.6B --local-dir SkinTokens/models/Qwen3-0.6B 2>&1 | tail -2

echo "=== SIZES ==="
du -sh ComfyUI/models/* SkinTokens/experiments/* SkinTokens/models/* 2>/dev/null
echo "DONE $(date -u +%FT%TZ)" > /root/pull.done
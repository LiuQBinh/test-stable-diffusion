#!/usr/bin/env python3
"""
Stable Diffusion 3 Medium via DiffusionPipeline (same entry as HF examples).
Gated on Hugging Face: accept the license and authenticate (see GatedRepoError handler).
"""

import argparse
import os
import sys

import torch
from diffusers import DiffusionPipeline
from huggingface_hub.errors import GatedRepoError


def resolve_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.bfloat16
    return torch.float32


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an image with Stable Diffusion 3 Medium")
    parser.add_argument(
        "--prompt",
        default=(
            "Astronaut in a jungle, cold color palette, muted colors, detailed, 8k"
        ),
        help="Text prompt",
    )
    parser.add_argument(
        "--negative",
        default=(
            "worst quality, low quality, lowres, jpeg artifacts, blurry, "
            "bad anatomy, bad hands, extra fingers, deformed, watermark, text, signature, ugly"
        ),
        help="Negative prompt",
    )
    parser.add_argument(
        "--model",
        default="stabilityai/stable-diffusion-3-medium-diffusers",
        help="HF diffusers repo for SD3 Medium",
    )
    parser.add_argument(
        "--no-token",
        action="store_true",
        help="Do not send HF credentials (will fail for gated models like default SD3 Medium)",
    )
    parser.add_argument("--steps", type=int, default=28, help="Inference steps")
    parser.add_argument("--width", type=int, default=1024, help="Image width (multiple of 8)")
    parser.add_argument("--height", type=int, default=1024, help="Image height (multiple of 8)")
    parser.add_argument("--guidance", type=float, default=7.0, help="Guidance scale")
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=256,
        help="T5 max sequence length",
    )
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        help="Sequential CPU offload (lower peak RAM; not used with CUDA device_map)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (optional)")
    parser.add_argument("--out", default="output.png", help="Output image path")
    args = parser.parse_args()

    device = resolve_device()
    load_dtype = resolve_dtype(device)
    print(f"Device: {device}, torch_dtype: {load_dtype}", flush=True)

    load_kw: dict = {}
    if args.no_token:
        load_kw["token"] = False
    else:
        load_kw["token"] = True

    # HF examples use DiffusionPipeline + bfloat16 + device_map on CUDA. MPS/CPU: no device_map, load then .to().
    if device == "cuda" and not args.cpu_offload:
        load_kw["torch_dtype"] = torch.bfloat16
        load_kw["device_map"] = "cuda"
    else:
        load_kw["torch_dtype"] = load_dtype

    try:
        pipe = DiffusionPipeline.from_pretrained(args.model, **load_kw)
    except GatedRepoError as err:
        hf_token_set = bool(os.environ.get("HF_TOKEN"))
        print(
            "\nThis model is gated on Hugging Face. Do this once (same HF account everywhere):\n"
            "  If you see 403 / 'not in the authorized list': your HF account is not allowlisted yet.\n"
            "  Open the model page while logged in, complete Agree / Request access, wait if approval is needed.\n"
            "  The account that accepts access must be the same as for your token (hf auth whoami).\n"
            "  1) While logged in on huggingface.co, open the model page and click Agree:\n"
            "     https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers\n"
            "  2) Create a token (Read): https://huggingface.co/settings/tokens\n"
            "  3) In this terminal:\n"
            "       huggingface-cli login\n"
            "     Or:  export HF_TOKEN='hf_...'\n"
            "  4) Test: huggingface-cli whoami   (must show your username)\n"
            "  Do not use --no-token for gated models.\n",
            file=sys.stderr,
        )
        print(
            f"  (debug: HF_TOKEN env is {'set' if hf_token_set else 'not set'}; --no-token={args.no_token})\n",
            file=sys.stderr,
        )
        if hf_token_set:
            print(
                "  If you already ran `huggingface-cli login` successfully, HF_TOKEN in your shell may\n"
                "  override the saved login with a wrong/expired token. Try:\n"
                "    unset HF_TOKEN\n"
                "    python generate.py --out output.png\n"
                "  Or set HF_TOKEN to a fresh Read token from https://huggingface.co/settings/tokens\n",
                file=sys.stderr,
            )
        else:
            print(
                "  Fine-grained tokens (hf auth login shows fineGrained) do NOT see all repos by default.\n"
                "  Fix A — edit your token on HF:\n"
                "    https://huggingface.co/settings/tokens → open your token → Repositories → add\n"
                "    stabilityai/stable-diffusion-3-medium-diffusers with Read access → Save.\n"
                "    Then: hf auth login  (paste the same token again if needed)\n"
                "  Fix B — create a new Classic token (Read) instead; it can read any repo your account may access.\n"
                "  Also: open the model page while logged in and click Agree / Access repository if you have not:\n"
                "    https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers\n"
                "  Verify:\n"
                "    huggingface-cli download stabilityai/stable-diffusion-3-medium-diffusers model_index.json --local-dir /tmp/hf-sd3-test\n",
                file=sys.stderr,
            )
        raise SystemExit(1) from err

    if device == "cuda" and not args.cpu_offload:
        pass
    elif args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe = pipe.to(device)

    if device == "mps" and hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    generator = None
    if args.seed is not None:
        gen_device = "cpu" if device == "mps" else device
        generator = torch.Generator(device=gen_device).manual_seed(args.seed)

    print("Generating...", flush=True)
    result = pipe(
        args.prompt,
        negative_prompt=args.negative,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
        max_sequence_length=args.max_sequence_length,
        generator=generator,
    )
    image = result.images[0]
    image.save(args.out)
    print(f"Saved: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

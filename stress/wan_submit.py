#!/usr/bin/env python3
"""Submit Wan 2.2 I2V jobs to a ComfyUI worker, to load a GPU like real work.

Built because the synthetic cuBLAS burner survived 30 minutes at a higher
steady wattage than the user's real workloads, which crash this machine in
minutes. Video diffusion is the actual crash condition: FP16/BF16 tensor-core
work with large, bursty allocations.

Graph is the standard Wan 2.2 I2V two-stage setup: the high-noise expert
denoises the first half of the schedule, the low-noise expert the second, each
with its matching lightx2v 4-step LoRA. Node classes and the CLIPLoader 'wan'
type were verified against /object_info before this was written.

Usage:
  wan_submit.py --port 8189 --count 4 [--width 832 --height 480 --length 81]
  wan_submit.py --port 8189 --watch        # poll until the queue drains
"""
import argparse
import json
import time
import urllib.error
import urllib.request

HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
LORA_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
LORA_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"

POS = ("cinematic shot, slow push in, volumetric light, fine detail, "
       "natural motion, shallow depth of field")
NEG = ("static, blurry, low quality, jpeg artifacts, watermark, text, "
       "distorted, overexposed")


def build(image, width, height, length, steps, seed):
    """Two-stage Wan 2.2 I2V graph in ComfyUI API format."""
    g = {
        # --- loaders -----------------------------------------------------
        "clip":      {"class_type": "CLIPLoader",
                      "inputs": {"clip_name": CLIP, "type": "wan"}},
        "vae":       {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "unet_high": {"class_type": "UNETLoader",
                      "inputs": {"unet_name": HIGH, "weight_dtype": "default"}},
        "unet_low":  {"class_type": "UNETLoader",
                      "inputs": {"unet_name": LOW, "weight_dtype": "default"}},
        "lora_high": {"class_type": "LoraLoaderModelOnly",
                      "inputs": {"model": ["unet_high", 0],
                                 "lora_name": LORA_HIGH, "strength_model": 1.0}},
        "lora_low":  {"class_type": "LoraLoaderModelOnly",
                      "inputs": {"model": ["unet_low", 0],
                                 "lora_name": LORA_LOW, "strength_model": 1.0}},
        "shift_high": {"class_type": "ModelSamplingSD3",
                       "inputs": {"model": ["lora_high", 0], "shift": 8.0}},
        "shift_low":  {"class_type": "ModelSamplingSD3",
                       "inputs": {"model": ["lora_low", 0], "shift": 8.0}},
        # --- conditioning ------------------------------------------------
        "img":  {"class_type": "LoadImage", "inputs": {"image": image}},
        "pos":  {"class_type": "CLIPTextEncode",
                 "inputs": {"clip": ["clip", 0], "text": POS}},
        "neg":  {"class_type": "CLIPTextEncode",
                 "inputs": {"clip": ["clip", 0], "text": NEG}},
        "i2v":  {"class_type": "WanImageToVideo",
                 "inputs": {"positive": ["pos", 0], "negative": ["neg", 0],
                            "vae": ["vae", 0], "width": width, "height": height,
                            "length": length, "batch_size": 1,
                            "start_image": ["img", 0]}},
        # --- two-stage sampling -----------------------------------------
        # High-noise expert takes the first half of the schedule and leaves
        # the latent noisy; the low-noise expert finishes it.
        "k_high": {"class_type": "KSamplerAdvanced",
                   "inputs": {"model": ["shift_high", 0],
                              "positive": ["i2v", 0], "negative": ["i2v", 1],
                              "latent_image": ["i2v", 2],
                              "add_noise": "enable", "noise_seed": seed,
                              "steps": steps, "cfg": 1.0,
                              "sampler_name": "euler", "scheduler": "simple",
                              "start_at_step": 0, "end_at_step": steps // 2,
                              "return_with_leftover_noise": "enable"}},
        "k_low":  {"class_type": "KSamplerAdvanced",
                   "inputs": {"model": ["shift_low", 0],
                              "positive": ["i2v", 0], "negative": ["i2v", 1],
                              "latent_image": ["k_high", 0],
                              "add_noise": "disable", "noise_seed": seed,
                              "steps": steps, "cfg": 1.0,
                              "sampler_name": "euler", "scheduler": "simple",
                              "start_at_step": steps // 2, "end_at_step": steps,
                              "return_with_leftover_noise": "disable"}},
        "dec":    {"class_type": "VAEDecode",
                   "inputs": {"samples": ["k_low", 0], "vae": ["vae", 0]}},
        "save":   {"class_type": "SaveAnimatedWEBP",
                   "inputs": {"images": ["dec", 0], "filename_prefix": "stress_wan",
                              "fps": 16.0, "lossless": False, "quality": 80,
                              "method": "default"}},
    }
    return g


def post(port, path, payload=None):
    url = "http://127.0.0.1:%d%s" % (port, path)
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode() or "{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8189)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--image", default="example.png")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--length", type=int, default=81)
    ap.add_argument("--steps", type=int, default=8)
    # Two 13.31 GiB experts cannot both be resident on a 24 GiB card, so the
    # standard two-stage graph makes ComfyUI swap them mid-sampling and the GPU
    # stalls on PCIe during each swap. --single keeps ONE expert resident for
    # all steps: lower fidelity, but continuous compute and no spilling.
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()

    if a.watch:
        while True:
            try:
                q = post(a.port, "/queue")
            except Exception as exc:
                print("queue poll failed: %s" % str(exc)[:120], flush=True)
                return 1
            r, p = len(q.get("queue_running", [])), len(q.get("queue_pending", []))
            print("  queue running=%d pending=%d" % (r, p), flush=True)
            if r == 0 and p == 0:
                return 0
            time.sleep(20)

    ok = 0
    for i in range(a.count):
        g = build(a.image, a.width, a.height, a.length, a.steps, 1000 + i)
        if a.single:
            # Point the second sampler at the first model and drop the unused
            # low-noise loader/LoRA so it is never staged.
            g["k_low"]["inputs"]["model"] = ["shift_high", 0]
            for dead in ("unet_low", "lora_low", "shift_low"):
                g.pop(dead, None)
        try:
            res = post(a.port, "/prompt", {"prompt": g})
            print("queued %s  (%dx%d, %d frames, %d steps)"
                  % (res.get("prompt_id", "?")[:8], a.width, a.height,
                     a.length, a.steps), flush=True)
            ok += 1
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:700]
            print("REJECTED (%s): %s" % (e.code, body), flush=True)
            break
        except Exception as exc:
            print("ERROR: %s" % str(exc)[:200], flush=True)
            break
    print("submitted %d/%d" % (ok, a.count))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

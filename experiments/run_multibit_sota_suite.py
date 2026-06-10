"""
Unified multibit SOTA suite for radioactive diffusion watermarking.

Primary goals:
  1. Model-level black-box multibit payload recovery across query budgets.
  2. True owner attribution with closed-set + open-set evaluation.
  3. Shared protocol manifest and baseline tier registry.
  4. Table-ready JSON outputs for payload, attribution, robustness, and security.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(os.environ.get("RADIO_WORK_DIR", PROJECT_ROOT))

from baseline_registry import build_baseline_registry
from protocol_alignment import default_caption_file, prompt_batch, sample_prompt_splits
from radioactive.core.lineage_tracker import LineageTracker
from radioactive.core.payload_codec import (
    PayloadCodec,
    PayloadEncoding,
    PayloadRegistry,
    compute_crc_bits,
)
from radioactive.core.radioactivity_detector import (
    compute_auc_and_tpr,
    compute_bit_accuracy,
    compute_watermark_scores,
    full_detection,
    ownership_attribution,
    summarize_bitwise_channel,
)


def P(msg: str) -> None:
    print(msg, flush=True)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _configure_runtime_flags() -> Dict[str, bool]:
    fast_mode = _env_flag("RADIO_FAST_TRAIN", False)
    allow_nondeterministic = _env_flag("RADIO_ALLOW_NONDETERMINISTIC", fast_mode)
    allow_tf32 = _env_flag("RADIO_ALLOW_TF32", fast_mode)
    torch.backends.cudnn.benchmark = allow_nondeterministic
    torch.backends.cudnn.deterministic = not allow_nondeterministic
    if torch.cuda.is_available():
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = allow_tf32
    return {
        "fast_mode": fast_mode,
        "allow_nondeterministic": allow_nondeterministic,
        "allow_tf32": allow_tf32,
    }


RUNTIME_FLAGS = _configure_runtime_flags()

N_TRAIN = 200
LORA_RANK = 16
LORA_LR = 5e-5
LORA_BATCH = 8
LORA_EPOCHS = 50
INFER_STEPS = 50
GUIDANCE = 7.5
GEN_BATCH = 8
BETA = 10.0
RADIO_DELTA = 5.0

pipe = None
_shared: Dict[str, Any] = {}


def safe_gc() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _find_model() -> str:
    env_val = os.environ.get("RADIO_MODEL_DIR")
    if env_val:
        ep = Path(env_val).expanduser()
        if ep.is_dir() and (ep / "vae").is_dir():
            return str(ep.resolve())
    candidates = [
        Path(os.getcwd()) / "model",
        Path(os.getcwd()).parent / "watermark" / "model",
    ]
    for base in candidates:
        for name in ["stable-diffusion-v1-4", "stable-diffusion-v1-5-main",
                     "stable-diffusion-2-1-base"]:
            candidate = base / name
            if (candidate / "vae").is_dir():
                return str(candidate)
    return "runwayml/stable-diffusion-v1-5"


LOCAL_MODEL = _find_model()


def ensure_model() -> None:
    global pipe
    if pipe is not None:
        return
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    P(f"[LOAD] {os.path.basename(LOCAL_MODEL)}")
    pipe = StableDiffusionPipeline.from_pretrained(
        LOCAL_MODEL,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.enable_vae_tiling()
    except Exception:
        pass


def gen_images(n: int, prompt_pool: List[str], seed_off: int, label: str) -> List[Image.Image]:
    imgs: List[Image.Image] = []
    for s in range(0, n, GEN_BATCH):
        e = min(s + GEN_BATCH, n)
        ps = prompt_batch(prompt_pool, s, e)
        gens = [torch.Generator("cpu").manual_seed(seed_off + i) for i in range(s, e)]
        try:
            result = pipe(ps, num_inference_steps=INFER_STEPS, guidance_scale=GUIDANCE, generator=gens)
            imgs.extend(result.images)
        except RuntimeError:
            torch.cuda.empty_cache()
            for i in range(s, e):
                result = pipe(
                    prompt_pool[i % len(prompt_pool)],
                    num_inference_steps=INFER_STEPS,
                    guidance_scale=GUIDANCE,
                    generator=torch.Generator("cpu").manual_seed(seed_off + i),
                )
                imgs.append(result.images[0])
                torch.cuda.empty_cache()
        if e % 20 == 0 or e == n:
            P(f"    [{label}] {e}/{n}")
        safe_gc()
    return imgs


def clone_pipe():
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    src = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
    p = StableDiffusionPipeline(
        vae=pipe.vae,
        text_encoder=pipe.text_encoder,
        tokenizer=pipe.tokenizer,
        unet=copy.deepcopy(src),
        scheduler=DDIMScheduler.from_config(pipe.scheduler.config),
        safety_checker=None,
        feature_extractor=None,
    )
    p = p.to("cuda")
    p.set_progress_bar_config(disable=True)
    return p


def do_lora(
    label: str,
    run_dir: Path,
    train_imgs: List[Image.Image],
    rank: int,
    epochs: int,
    lr: float,
    n_gen: int,
    train_prompts: List[str],
    gen_prompts: List[str],
    carrier_flat: Optional[np.ndarray] = None,
    radio_delta: float = 0.0,
):
    from radioactive.config import RadioactiveConfig
    from radioactive.train.finetune import LoRAFineTuner

    cfg = RadioactiveConfig(
        model_id=LOCAL_MODEL,
        lora_rank=rank,
        lora_alpha=rank,
        lora_epochs=epochs,
        lora_batch_size=LORA_BATCH,
        lora_lr=lr,
        num_inference_steps=INFER_STEPS,
        output_dir=str(run_dir / f"lora_{label}"),
        radio_delta=radio_delta,
        radio_warmup_frac=0.2,
    )
    ft = LoRAFineTuner(cfg)
    p = clone_pipe()
    t0 = time.time()
    p = ft.finetune(
        p,
        images=train_imgs,
        prompts=prompt_batch(train_prompts, 0, len(train_imgs)),
        carrier_flat=carrier_flat,
    )
    P(f"    Train {label} in {time.time() - t0:.0f}s")
    gen = ft.generate(p, gen_prompts, n_images=n_gen) if n_gen > 0 else []
    return p, gen


def free_pipe(p) -> None:
    if hasattr(p, "unet"):
        try:
            p.unet.cpu()
        except Exception:
            pass
    del p
    safe_gc()
    time.sleep(1)


def _partial_attribution_checkpoint(
    run_dir: Path,
    partial_results: Dict[str, Any],
) -> None:
    ckpt_path = run_dir / "checkpoint.json"
    ckpt = ckpt_load(ckpt_path)
    ckpt.setdefault("results", {})
    ckpt["results"]["attribution_suite"] = partial_results
    ckpt_save(ckpt_path, ckpt)


def _estimate_decoy_scaling(
    centered_latents: np.ndarray,
    z_true: np.ndarray,
    rng: np.random.RandomState,
    k_values: List[int],
    sample_cap: int = 100000,
    block_size: int = 2048,
) -> Dict[str, Any]:
    """
    Estimate best-of-K decoy scores without materializing all decoys at once.
    """
    centered = np.asarray(centered_latents, dtype=np.float32)
    z_true_f = np.asarray(z_true, dtype=np.float32)
    best_scores = np.full(centered.shape[0], -np.inf, dtype=np.float32)
    results: Dict[str, Any] = {}

    for K in k_values:
        target = min(int(K), int(sample_cap))
        best_scores.fill(-np.inf)
        processed = 0
        while processed < target:
            cur = min(block_size, target - processed)
            decoys = rng.randn(cur, centered.shape[1]).astype(np.float32)
            decoys /= np.linalg.norm(decoys, axis=1, keepdims=True) + 1e-12
            block_scores = centered @ decoys.T
            best_scores = np.maximum(best_scores, block_scores.max(axis=1))
            processed += cur
            del decoys
            del block_scores
        results[str(K)] = {
            "true_mean_score": float(np.mean(z_true_f)),
            "max_decoy_score": float(np.max(best_scores)),
            "attribution_accuracy": float(np.mean(z_true_f > best_scores)),
            "protocol": "decoy-scaling analytical search space",
            "sampled_decoys": int(target),
        }
        safe_gc()
    return results


def image_psnr(a: Image.Image, b: Image.Image) -> float:
    a_arr = np.asarray(a.convert("RGB"), dtype=np.float64) / 255.0
    b_arr = np.asarray(b.convert("RGB"), dtype=np.float64) / 255.0
    mse = float(np.mean((a_arr - b_arr) ** 2))
    if mse < 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def quality_summary(clean_imgs: List[Image.Image], wm_imgs: List[Image.Image]) -> Dict[str, float]:
    vals = [image_psnr(c, w) for c, w in zip(clean_imgs, wm_imgs)]
    return {
        "psnr_mean": float(np.mean(vals)) if vals else 0.0,
        "psnr_std": float(np.std(vals)) if vals else 0.0,
        "n_pairs": len(vals),
    }


def ensure_shared(
    train_prompts: List[str],
    eval_prompts: List[str],
    clean_prompts: List[str],
    n_clean_eval: int,
    key_seed: int,
) -> None:
    if _shared:
        return
    ensure_model()
    from radioactive.core.latent_carrier import encode_images_batch
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector

    P("\n[SHARED] Generating source and clean images...")
    _shared["source"] = gen_images(N_TRAIN, train_prompts, seed_off=50000, label="source")
    _shared["clean_eval"] = gen_images(n_clean_eval, clean_prompts, seed_off=51000, label="clean_eval")
    clean_latents = encode_images_batch(pipe.vae, _shared["clean_eval"], "cuda", batch_size=16, verbose=False)
    _shared["mu_clean"] = clean_latents.mean(axis=0)
    _shared["injector"] = SemanticRadioactiveInjector(beta=BETA, key_seed=key_seed)
    _shared["train_prompts"] = list(train_prompts)
    _shared["eval_prompts"] = list(eval_prompts)


def ckpt_load(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"phases": {}, "results": {}}


def ckpt_save(path: Path, ckpt: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(ckpt, f, indent=2, ensure_ascii=False, default=str)


def make_capacity_bits(n_bits: int, seed: int, crc_bits: int = 16) -> List[int]:
    rng = np.random.RandomState(seed)
    if n_bits <= 0:
        raise ValueError("n_bits must be positive")
    if n_bits <= crc_bits:
        return [int(x) for x in rng.randint(0, 2, size=n_bits).tolist()]
    payload = [int(x) for x in rng.randint(0, 2, size=n_bits - crc_bits).tolist()]
    crc = compute_crc_bits(payload, crc_bits=crc_bits)
    return payload + crc


def make_text_for_bits(n_bits: int) -> str:
    if n_bits < 48 or (n_bits - 48) % 8 != 0:
        raise ValueError(f"text payload needs n_bits >= 48 and (n_bits - 48) divisible by 8, got {n_bits}")
    n_bytes = (n_bits - 48) // 8
    alphabet = "RadioactiveOwner0123456789"
    chars = [alphabet[i % len(alphabet)] for i in range(max(n_bytes, 1))]
    return "".join(chars)[:n_bytes]


def build_payload_cases(codec: PayloadCodec, logical_bits: List[int], include_semantic: bool) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for n_bits in logical_bits:
        cases.append({
            "case_id": f"raw_{n_bits}",
            "payload_type": "raw",
            "logical_bits": int(n_bits),
            "seed": 1000 + int(n_bits),
        })
    if include_semantic:
        cases.append({
            "case_id": "registry_canonical",
            "payload_type": "registry",
            "logical_bits": codec.owner_bits + codec.version_bits + codec.hash_bits + codec.crc_bits,
            "owner_id": 7,
            "text": "Radioactive Watermark Owner 7",
        })
        for n_bits in logical_bits:
            if n_bits >= 64 and (n_bits - 48) % 8 == 0:
                cases.append({
                    "case_id": f"text_{n_bits}",
                    "payload_type": "text",
                    "logical_bits": int(n_bits),
                    "owner_id": 19,
                    "text": make_text_for_bits(int(n_bits)),
                })
    return cases


def encode_payload_case(codec: PayloadCodec, case: Dict[str, Any]) -> tuple[PayloadEncoding, str, int]:
    payload_type = case["payload_type"]
    if payload_type == "raw":
        raw_bits = make_capacity_bits(int(case["logical_bits"]), seed=int(case["seed"]), crc_bits=codec.crc_bits)
        enc = codec.build_raw_payload(raw_bits)
        return enc, "raw", len(enc.raw_bits)
    if payload_type == "registry":
        enc = codec.build_registry_payload(
            owner_id=int(case["owner_id"]),
            text=str(case["text"]),
            version=1,
        )
        return enc, "registry", len(enc.raw_bits)
    if payload_type == "text":
        enc = codec.build_text_payload(
            owner_id=int(case["owner_id"]),
            text=str(case["text"]),
            version=1,
            compress=False,
        )
        return enc, "text", len(enc.raw_bits)
    raise ValueError(f"Unknown payload_type: {payload_type}")


def carrier_dict(tracker: LineageTracker, n: int) -> Dict[int, np.ndarray]:
    return {i: tracker.get_carrier(i) for i in range(n)}


def topk_from_metrics(per_user: Dict[int, Any], truth: int, ks: List[int]) -> Dict[str, Any]:
    ordered = sorted(per_user.items(), key=lambda kv: kv[1].t_statistic, reverse=True)
    ranked_ids = [uid for uid, _ in ordered]
    out = {
        "ranked_ids": ranked_ids,
        "top1_user": ranked_ids[0] if ranked_ids else None,
        "top1_correct": bool(ranked_ids and ranked_ids[0] == truth),
        "margin_to_second": None,
    }
    if len(ordered) >= 2:
        out["margin_to_second"] = float(ordered[0][1].t_statistic - ordered[1][1].t_statistic)
    for k in ks:
        out[f"top{k}_correct"] = truth in ranked_ids[:k]
    return out


def aggregate_topk(records: List[Dict[str, Any]], ks: List[int]) -> Dict[str, Any]:
    n = len(records)
    summary: Dict[str, Any] = {
        "n_models": n,
        "top1_acc": float(np.mean([r["top1_correct"] for r in records])) if records else 0.0,
        "mean_margin_to_second": (
            float(np.mean([r["margin_to_second"] for r in records if r["margin_to_second"] is not None]))
            if records and any(r["margin_to_second"] is not None for r in records)
            else None
        ),
    }
    for k in ks:
        summary[f"top{k}_acc"] = float(np.mean([r[f"top{k}_correct"] for r in records])) if records else 0.0
    return summary


def run_payload_suite(
    run_dir: Path,
    codec: PayloadCodec,
    registry: PayloadRegistry,
    payload_cases: List[Dict[str, Any]],
    query_budgets: List[int],
    witness_group_sizes: List[int],
    key_seed: int,
) -> Dict[str, Any]:
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector
    from radioactive.core.latent_carrier import encode_images_batch

    ensure_model()
    results: Dict[str, Any] = {}
    clean_eval = _shared["clean_eval"]
    mu_clean = _shared["mu_clean"]
    source = _shared["source"]
    injector: SemanticRadioactiveInjector = _shared["injector"]
    max_queries = max(query_budgets)
    for case in payload_cases:
        enc, payload_type, payload_bit_len = encode_payload_case(codec, case)
        logical_bits = len(enc.raw_bits)
        case_id = str(case["case_id"])
        P(f"\n[PAYLOAD] {case_id} ({payload_type}, logical={logical_bits}, codeword={len(enc.codeword_bits)})")
        max_group = max(witness_group_sizes) if witness_group_sizes else 1
        tracker = LineageTracker(
            key_seed=key_seed,
            n_entities=max(len(enc.codeword_bits) + logical_bits * max_group, len(enc.codeword_bits)),
            latent_dim=16384,
            delta=RADIO_DELTA,
        )
        layout = tracker.plan_payload_layout(
            logical_bits=logical_bits,
            ecc_repeat=enc.ecc_repeat,
            witness_group_size=max_group,
        )
        orth = tracker.orthogonality_report()
        carrier_combined, delta_scale, payload_meta = tracker.build_payload_carrier(
            enc.codeword_bits,
            offset=layout["payload_offset"],
        )
        delta_eff = RADIO_DELTA * delta_scale
        wm_source = injector.watermark_images_with_carrier(pipe.vae, source, carrier_combined.astype(np.float32), beta=BETA)
        quality = quality_summary(source, wm_source)
        pipe_case, gen_case = do_lora(
            label=f"sota_{case_id}",
            run_dir=run_dir,
            train_imgs=wm_source,
            rank=LORA_RANK,
            epochs=LORA_EPOCHS,
            lr=LORA_LR,
            n_gen=max_queries,
            train_prompts=_shared["train_prompts"],
            gen_prompts=_shared["eval_prompts"],
            carrier_flat=carrier_combined,
            radio_delta=delta_eff,
        )
        P(f"    [DECODE] Encoding {len(gen_case)} generated images once for all carriers...")
        gen_latents = encode_images_batch(pipe.vae, gen_case, "cuda", batch_size=16, verbose=True)
        gen_centered = gen_latents - mu_clean[np.newaxis, :]
        carriers_list = [
            tracker.get_carrier(layout["payload_offset"] + k)
            for k in range(len(enc.codeword_bits))
        ]
        carrier_matrix = np.stack(carriers_list, axis=0).astype(np.float64)
        combined_detection = full_detection(
            pipe.vae,
            gen_case,
            clean_eval[: min(len(clean_eval), max_queries)],
            carrier_combined,
            mu_clean,
            alpha=0.01,
            device="cuda",
        )
        query_results: Dict[str, Any] = {}
        for n_q in query_budgets:
            P(f"    [DECODE] query_budget={n_q} | codeword_bits={len(enc.codeword_bits)}")
            gen_subset = gen_case[:n_q]
            proj = gen_centered[:n_q] @ carrier_matrix.T
            mean_scores = proj.mean(axis=0)
            std_scores = proj.std(axis=0)
            llr = mean_scores / (std_scores / np.sqrt(max(n_q, 1)) + 1e-12)
            decoded_bits = [1 if float(v) > 0 else 0 for v in mean_scores]
            bit_result = {
                "decoded_bits": decoded_bits,
                "scores": [float(v) for v in mean_scores],
                "confidence": [abs(float(v)) / (float(s) / np.sqrt(max(n_q, 1)) + 1e-12) for v, s in zip(mean_scores, std_scores)],
            }
            soft_result = {
                "llr": [float(v) for v in llr],
            }
            codeword_summary = summarize_bitwise_channel(
                bit_result["decoded_bits"],
                enc.codeword_bits,
                llr=soft_result["llr"],
            )
            logical = codec.decode_bits(llr=soft_result["llr"])
            logical_bits_now = list(logical["logical_bits"])
            if payload_type == "raw":
                payload_obj = codec.decode_raw_payload(payload_bit_len=payload_bit_len, llr=soft_result["llr"])
            elif payload_type == "registry":
                payload_obj = codec.decode_registry_payload(llr=soft_result["llr"], registry=registry)
            elif payload_type == "text":
                payload_obj = codec.decode_text_payload(payload_bit_len=payload_bit_len, llr=soft_result["llr"])
            else:
                raise ValueError(f"Unknown payload type: {payload_type}")
            logical_summary = summarize_bitwise_channel(
                logical_bits_now,
                enc.raw_bits,
                llr=logical["scores"],
            )
            query_results[str(n_q)] = {
                "codeword": {
                    "decoded_bits": bit_result["decoded_bits"],
                    "scores": bit_result["scores"],
                    "confidence": bit_result["confidence"],
                    "llr": soft_result["llr"],
                    **codeword_summary,
                },
                "logical": {
                    "decoded_bits": logical_bits_now,
                    "scores": logical["scores"],
                    "confidence": logical["confidence"],
                    **logical_summary,
                },
                "payload": {
                    "payload_type": payload_obj.payload_type,
                    "fields": payload_obj.fields,
                    "crc_valid": payload_obj.crc_valid,
                    "payload_recovered": payload_obj.payload_recovered,
                    "resolved_text": payload_obj.resolved_text,
                    "resolved_text_match": payload_obj.resolved_text_match,
                    "ecc_repeat": payload_obj.ecc_repeat,
                    "decode_mode": payload_obj.decode_mode,
                },
            }
        witness_results: Dict[str, Any] = {}
        witness_latent = gen_centered[0]
        for group_size in witness_group_sizes:
            P(f"    [WITNESS] group_size={group_size}")
            witness_groups = tracker.get_grouped_carriers(
                n_bits=logical_bits,
                group_size=group_size,
                offset=layout["witness_offset"],
            )
            grouped_bits = []
            grouped_scores = []
            grouped_conf = []
            for group in witness_groups:
                group_matrix = np.stack(group, axis=0).astype(np.float64)
                group_vals = witness_latent @ group_matrix.T
                agg = float(np.mean(group_vals))
                grouped_scores.append(agg)
                grouped_bits.append(1 if agg > 0 else 0)
                grouped_conf.append(abs(agg) / (float(np.std(group_vals)) + 1e-12) if len(group_vals) > 1 else abs(agg))
            if payload_type == "raw":
                witness_payload = codec.decode_raw_payload(payload_bit_len=payload_bit_len, hard_bits=grouped_bits, repeat=1)
            elif payload_type == "registry":
                witness_payload = codec.decode_registry_payload(hard_bits=grouped_bits, registry=registry, repeat=1)
            elif payload_type == "text":
                witness_payload = codec.decode_text_payload(payload_bit_len=payload_bit_len, hard_bits=grouped_bits, repeat=1)
            else:
                raise ValueError(f"Unknown payload type: {payload_type}")
            witness_summary = summarize_bitwise_channel(
                grouped_bits,
                enc.raw_bits,
                llr=grouped_scores,
            )
            witness_results[f"group_{group_size}"] = {
                "group_size": group_size,
                "decoded_bits": grouped_bits,
                "scores": grouped_scores,
                "confidence": grouped_conf,
                **witness_summary,
                "payload": {
                    "payload_type": witness_payload.payload_type,
                    "fields": witness_payload.fields,
                    "crc_valid": witness_payload.crc_valid,
                    "payload_recovered": witness_payload.payload_recovered,
                    "resolved_text": witness_payload.resolved_text,
                    "resolved_text_match": witness_payload.resolved_text_match,
                    "ecc_repeat": witness_payload.ecc_repeat,
                    "decode_mode": witness_payload.decode_mode,
                },
            }
        results[case_id] = {
            "payload_type": payload_type,
            "case_spec": case,
            "payload_fields": enc.fields,
            "logical_bits": enc.raw_bits,
            "codeword_bits": enc.codeword_bits,
            "layout": layout,
            "training": {
                "delta_eff": delta_eff,
                "payload_carrier_meta": payload_meta,
                "orthogonality": orth,
                "quality": quality,
            },
            "combined_detection": combined_detection.to_dict(),
            "query_budget_results": query_results,
            "single_image_witness": witness_results,
        }
        free_pipe(pipe_case)
        safe_gc()
    return results


def run_attribution_suite(
    run_dir: Path,
    query_budgets: List[int],
    closed_set_sizes: List[int],
    open_set_trials: int,
    key_seed: int,
) -> Dict[str, Any]:
    from radioactive.core.semantic_injector import SemanticRadioactiveInjector

    ensure_model()
    prior_ckpt = ckpt_load(run_dir / "checkpoint.json")
    prior_results = prior_ckpt.get("results", {}).get("attribution_suite", {})
    results: Dict[str, Any] = {
        "closed_set": dict(prior_results.get("closed_set", {})),
        "open_set": dict(prior_results.get("open_set", {})),
    }
    clean_eval = _shared["clean_eval"]
    mu_clean = _shared["mu_clean"]
    source = _shared["source"]
    injector: SemanticRadioactiveInjector = _shared["injector"]
    max_queries = max(query_budgets)
    topk_choices = [1, 3, 5]

    clean_suspicious_pool = gen_images(max(max_queries * open_set_trials, max_queries), _shared["eval_prompts"], 72000, "open_clean")

    for k_owners in closed_set_sizes:
        key = str(k_owners)
        if key in results["closed_set"] and key in results["open_set"]:
            P(f"\n[ATTR] Closed-set owners={k_owners} already present in checkpoint, skipping")
            continue
        P(f"\n[ATTR] Closed-set owners={k_owners}")
        tracker = LineageTracker(
            key_seed=key_seed + k_owners,
            n_entities=k_owners + 1,
            latent_dim=16384,
            delta=RADIO_DELTA,
        )
        carriers = carrier_dict(tracker, k_owners)
        owner_models: List[Dict[str, Any]] = []
        owner_generations: Dict[int, List[Image.Image]] = {}
        for owner_id in range(k_owners):
            owner_carrier = tracker.get_carrier(owner_id)
            wm_source = injector.watermark_images_with_carrier(pipe.vae, source, owner_carrier.astype(np.float32), beta=BETA)
            pipe_owner, gen_owner = do_lora(
                label=f"attr_k{k_owners}_owner{owner_id}",
                run_dir=run_dir,
                train_imgs=wm_source,
                rank=LORA_RANK,
                epochs=LORA_EPOCHS,
                lr=LORA_LR,
                n_gen=max_queries,
                train_prompts=_shared["train_prompts"],
                gen_prompts=_shared["eval_prompts"],
                carrier_flat=owner_carrier,
                radio_delta=RADIO_DELTA,
            )
            owner_generations[owner_id] = gen_owner
            owner_models.append({
                "owner_id": owner_id,
                "quality": quality_summary(source, wm_source),
            })
            free_pipe(pipe_owner)
            del wm_source
            safe_gc()
        closed_result: Dict[str, Any] = {"owners": owner_models, "query_budget_results": {}}
        for n_q in query_budgets:
            records: List[Dict[str, Any]] = []
            for owner_id in range(k_owners):
                attr = ownership_attribution(
                    vae=pipe.vae,
                    suspicious_images=owner_generations[owner_id][:n_q],
                    clean_images=clean_eval[:n_q],
                    carriers=carriers,
                    mu_clean=mu_clean,
                    alpha=0.01,
                    device="cuda",
                )
                ranks = topk_from_metrics(attr["per_user"], truth=owner_id, ks=topk_choices)
                records.append({
                    "owner_id": owner_id,
                    "attributed_user": attr["attributed_user"],
                    **ranks,
                    "per_user_t_stat": {
                        int(uid): float(metrics.t_statistic) for uid, metrics in attr["per_user"].items()
                    },
                    "per_user_auc": {
                        int(uid): float(metrics.auc) for uid, metrics in attr["per_user"].items()
                    },
                })
            closed_result["query_budget_results"][str(n_q)] = {
                "per_owner": records,
                "summary": aggregate_topk(records, ks=topk_choices),
            }
        outsider_carrier = tracker.get_carrier(k_owners)
        outsider_source = injector.watermark_images_with_carrier(pipe.vae, source, outsider_carrier.astype(np.float32), beta=BETA)
        pipe_out, gen_out = do_lora(
            label=f"attr_k{k_owners}_outsider",
            run_dir=run_dir,
            train_imgs=outsider_source,
            rank=LORA_RANK,
            epochs=LORA_EPOCHS,
            lr=LORA_LR,
            n_gen=max_queries * open_set_trials,
            train_prompts=_shared["train_prompts"],
            gen_prompts=_shared["eval_prompts"],
            carrier_flat=outsider_carrier,
            radio_delta=RADIO_DELTA,
        )
        free_pipe(pipe_out)
        del outsider_source
        safe_gc()
        open_result: Dict[str, Any] = {}
        for n_q in query_budgets:
            clean_trial_flags: List[bool] = []
            outsider_trial_flags: List[bool] = []
            clean_margin: List[float] = []
            outsider_margin: List[float] = []
            for trial_idx in range(open_set_trials):
                start = trial_idx * n_q
                end = start + n_q
                clean_subset = clean_suspicious_pool[start:end]
                out_subset = gen_out[start:end]
                attr_clean = ownership_attribution(
                    vae=pipe.vae,
                    suspicious_images=clean_subset,
                    clean_images=clean_eval[:n_q],
                    carriers=carriers,
                    mu_clean=mu_clean,
                    alpha=0.01,
                    device="cuda",
                )
                attr_out = ownership_attribution(
                    vae=pipe.vae,
                    suspicious_images=out_subset,
                    clean_images=clean_eval[:n_q],
                    carriers=carriers,
                    mu_clean=mu_clean,
                    alpha=0.01,
                    device="cuda",
                )
                max_clean = max(m.t_statistic for m in attr_clean["per_user"].values())
                max_out = max(m.t_statistic for m in attr_out["per_user"].values())
                clean_trial_flags.append(any(m.is_radioactive for m in attr_clean["per_user"].values()))
                outsider_trial_flags.append(any(m.is_radioactive for m in attr_out["per_user"].values()))
                clean_margin.append(float(max_clean))
                outsider_margin.append(float(max_out))
            open_result[str(n_q)] = {
                "clean_open_fpr": float(np.mean(clean_trial_flags)) if clean_trial_flags else 0.0,
                "outsider_open_fpr": float(np.mean(outsider_trial_flags)) if outsider_trial_flags else 0.0,
                "clean_max_t_mean": float(np.mean(clean_margin)) if clean_margin else None,
                "outsider_max_t_mean": float(np.mean(outsider_margin)) if outsider_margin else None,
                "n_trials": open_set_trials,
            }
        results["closed_set"][key] = closed_result
        results["open_set"][key] = open_result

        # decoy-scaling protocol aligned with large user search space experiments
        from radioactive.core.latent_carrier import encode_images_batch

        rng = np.random.RandomState(key_seed + 100 + k_owners)
        latents = encode_images_batch(pipe.vae, owner_generations[0][:max_queries], "cuda", batch_size=16, verbose=False)
        centered = np.asarray(latents - mu_clean[np.newaxis, :], dtype=np.float32)
        z_true = centered @ np.asarray(tracker.get_carrier(0), dtype=np.float32)
        results["closed_set"][key]["decoy_scaling"] = _estimate_decoy_scaling(
            centered_latents=centered,
            z_true=z_true,
            rng=rng,
            k_values=[10, 100, 1000, 10000, 100000, 1000000],
        )
        _partial_attribution_checkpoint(run_dir, results)
        del gen_out
        del owner_generations
        del latents
        del centered
        del z_true
        safe_gc()
    return results


def load_json_if_exists(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path).resolve()
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_security_bundle(args) -> Dict[str, Any]:
    return {
        "claim_boundary": {
            "model_level_primary": "Aggregate multibit decode and owner attribution are the primary claims.",
            "image_level_witness": "Single-image witness decode is weaker and reported separately.",
            "key_aware_note": (
                "Key-aware image attack results indicate sample-level evasion under carrier leakage, "
                "not proven model-level watermark removal."
            ),
        },
        "robustness": load_json_if_exists(args.robustness_json),
        "decay": load_json_if_exists(args.decay_json),
        "adaptive": load_json_if_exists(args.adaptive_json),
        "openworld": load_json_if_exists(args.openworld_json),
    }


def build_table_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "payload_table": [],
        "attribution_table": [],
    }
    payload_results = results.get("payload_suite", {})
    for case_id, case_data in payload_results.items():
        for q, q_data in case_data.get("query_budget_results", {}).items():
            summary["payload_table"].append({
                "case_id": case_id,
                "payload_type": case_data["payload_type"],
                "logical_bits": len(case_data["logical_bits"]),
                "codeword_bits": len(case_data["codeword_bits"]),
                "query_budget": int(q),
                "bit_accuracy": q_data["logical"]["bit_accuracy"],
                "bit_error_rate": q_data["logical"]["bit_error_rate"],
                "payload_recovered": q_data["payload"]["payload_recovered"],
                "crc_valid": q_data["payload"]["crc_valid"],
                "mean_abs_llr": q_data["codeword"]["mean_abs_llr"],
                "min_abs_llr": q_data["codeword"]["min_abs_llr"],
                "psnr_mean": case_data["training"]["quality"]["psnr_mean"],
            })
    attr_results = results.get("attribution_suite", {}).get("closed_set", {})
    open_results = results.get("attribution_suite", {}).get("open_set", {})
    for owner_pool, pool_data in attr_results.items():
        for q, q_data in pool_data.get("query_budget_results", {}).items():
            open_row = open_results.get(str(owner_pool), {}).get(str(q), {})
            summary["attribution_table"].append({
                "owners": int(owner_pool),
                "query_budget": int(q),
                "top1_acc": q_data["summary"]["top1_acc"],
                "top3_acc": q_data["summary"].get("top3_acc"),
                "top5_acc": q_data["summary"].get("top5_acc"),
                "mean_margin_to_second": q_data["summary"]["mean_margin_to_second"],
                "clean_open_fpr": open_row.get("clean_open_fpr"),
                "outsider_open_fpr": open_row.get("outsider_open_fpr"),
            })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified multibit SOTA suite")
    parser.add_argument("--phase", nargs="*", default=["payload", "attribution", "report"])
    parser.add_argument("--caption-file", default=os.environ.get("ALIGN_CAPTION_FILE", str(default_caption_file(os.getcwd()))))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("ALIGN_SEED", "2025")))
    parser.add_argument("--key-seed", type=int, default=int(os.environ.get("ALIGN_KEY_SEED", "2025")))
    parser.add_argument("--logical-bits", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--query-budgets", type=int, nargs="+", default=[10, 20, 50, 100, 200, 500])
    parser.add_argument("--witness-group-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--closed-set-owners", type=int, nargs="+", default=[3])
    parser.add_argument("--open-set-trials", type=int, default=5)
    parser.add_argument("--include-semantic-payloads", action="store_true")
    parser.add_argument("--ecc-repeat", type=int, default=3)
    parser.add_argument("--resume-run", default=None)
    parser.add_argument("--robustness-json", default=str(Path(os.getcwd()) / "results" / "security" / "robustness_comparison" / "robustness_comparison.json"))
    parser.add_argument("--decay-json", default=str(Path(os.getcwd()) / "results" / "security" / "decay_curve" / "decay_results.json"))
    parser.add_argument("--adaptive-json", default=str(Path(os.getcwd()) / "results" / "security" / "adaptive_whitebox_v3" / "comparison_summary.json"))
    parser.add_argument("--openworld-json", default=str(Path(os.getcwd()) / "results" / "security" / "critical_experiments" / "all_results.json"))
    parser.add_argument("--print-plan", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ensure_model()
    phases = [p.lower() for p in args.phase]
    base_dir = Path(os.getcwd()) / "results" / "multibit_sota"
    base_dir.mkdir(exist_ok=True)
    run_dir = Path(args.resume_run).resolve() if args.resume_run else base_dir / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.json"
    ckpt = ckpt_load(ckpt_path)

    prompt_splits = sample_prompt_splits(
        args.caption_file,
        seed=args.seed,
        train_count=N_TRAIN,
        eval_count=max(args.query_budgets),
        clean_count=max(max(args.query_budgets), 100),
        carrier_count=max(N_TRAIN, 128),
    )
    manifest = {
        "run_dir": str(run_dir),
        "caption_file": str(Path(args.caption_file).resolve()),
        "caption_sha256": hashlib.sha256(Path(args.caption_file).read_bytes()).hexdigest() if Path(args.caption_file).exists() else "",
        "seed": args.seed,
        "key_seed": args.key_seed,
        "phases": phases,
        "logical_bits": args.logical_bits,
        "query_budgets": args.query_budgets,
        "witness_group_sizes": args.witness_group_sizes,
        "closed_set_owners": args.closed_set_owners,
        "runtime": RUNTIME_FLAGS,
        "protocol": {
            "model": LOCAL_MODEL,
            "train_count": N_TRAIN,
            "eval_count": max(args.query_budgets),
            "clean_count": max(max(args.query_budgets), 100),
            "inference_steps": INFER_STEPS,
            "guidance": GUIDANCE,
            "resolution": 512,
        },
        "baseline_registry": build_baseline_registry(Path(os.getcwd())),
    }
    with (run_dir / "suite_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    if args.print_plan or args.dry_run:
        P(f"[PLAN] phases={phases}")
        P(f"[PLAN] logical_bits={args.logical_bits}")
        P(f"[PLAN] query_budgets={args.query_budgets}")
        P(f"[PLAN] closed_set_owners={args.closed_set_owners}")
    if args.dry_run:
        return

    ensure_shared(
        train_prompts=prompt_splits.train,
        eval_prompts=prompt_splits.eval,
        clean_prompts=prompt_splits.clean,
        n_clean_eval=max(max(args.query_budgets), 100),
        key_seed=args.key_seed,
    )

    registry = PayloadRegistry()
    registry.register(7, "Radioactive Watermark Owner 7")
    registry.register(19, "Radioactive Watermark Owner 19")
    codec = PayloadCodec(ecc_repeat=args.ecc_repeat)

    if "payload" in phases and "payload" not in ckpt["phases"]:
        payload_cases = build_payload_cases(codec, args.logical_bits, include_semantic=args.include_semantic_payloads)
        ckpt["results"]["payload_suite"] = run_payload_suite(
            run_dir=run_dir,
            codec=codec,
            registry=registry,
            payload_cases=payload_cases,
            query_budgets=args.query_budgets,
            witness_group_sizes=args.witness_group_sizes,
            key_seed=args.key_seed,
        )
        ckpt["phases"]["payload"] = datetime.now().isoformat()
        ckpt_save(ckpt_path, ckpt)

    if "attribution" in phases and "attribution" not in ckpt["phases"]:
        ckpt["results"]["attribution_suite"] = run_attribution_suite(
            run_dir=run_dir,
            query_budgets=args.query_budgets,
            closed_set_sizes=args.closed_set_owners,
            open_set_trials=args.open_set_trials,
            key_seed=args.key_seed,
        )
        ckpt["phases"]["attribution"] = datetime.now().isoformat()
        ckpt_save(ckpt_path, ckpt)

    if "security" in phases and "security" not in ckpt["phases"]:
        ckpt["results"]["security_suite"] = build_security_bundle(args)
        ckpt["phases"]["security"] = datetime.now().isoformat()
        ckpt_save(ckpt_path, ckpt)

    if "report" in phases:
        report = build_table_summary(ckpt["results"])
        if "security_suite" not in ckpt["results"]:
            ckpt["results"]["security_suite"] = build_security_bundle(args)
        report["baseline_registry"] = manifest["baseline_registry"]
        report["claim_boundary"] = ckpt["results"]["security_suite"]["claim_boundary"]
        ckpt["results"]["report"] = report
        ckpt["phases"]["report"] = datetime.now().isoformat()
        ckpt_save(ckpt_path, ckpt)
        with (run_dir / "table_ready_summary.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    P(f"[DONE] SOTA suite results: {run_dir}")


if __name__ == "__main__":
    main()

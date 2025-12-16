# benchmark_p5_inference_speed_memory.py
"""
Пункт 5: замеры скорости инференса и потребления памяти при разном batch size
на доступном оборудовании (RTX 2070 Super laptop).

Что меряем:
- latency_ms: среднее время одного forward (мс/батч)
- throughput_img_s: пропускная способность (изображений/сек)
- GPU память (если CUDA): peak allocated и peak reserved (MB)
- CPU RAM (если установлен psutil): peak RSS процесса (MB) во время тайминга

Установка зависимостей:
    pip install torch torchvision transformers pandas
    pip install psutil   # опционально, для CPU RAM

Запуск (CUDA, fp16):
    python benchmark_p5_inference_speed_memory.py --device cuda --precision fp16 --batches 1 2 4 8 --height 512 --width 512

Запуск (CUDA, fp32):
    python benchmark_p5_inference_speed_memory.py --device cuda --precision fp32 --batches 1 2 4 --height 512 --width 512

Выход:
    results_p5_inference.csv
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn

import torchvision

from transformers import (
    SegformerForSemanticSegmentation,
    UperNetForSemanticSegmentation,
    Mask2FormerForUniversalSegmentation,
)

try:
    import psutil  
except Exception:
    psutil = None


@dataclass
class ResultRow:
    model: str
    device: str
    precision: str
    height: int
    width: int
    batch: int
    warmup: int
    iters: int
    status: str  # "OK" | "OOM" | "ERROR"
    latency_ms: Optional[float]
    throughput_img_s: Optional[float]
    gpu_peak_alloc_mb: Optional[float]
    gpu_peak_reserved_mb: Optional[float]
    cpu_peak_rss_mb: Optional[float]
    error: Optional[str]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_cuda_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _cuda_peak_alloc_reserved_mb(device: torch.device) -> Tuple[Optional[float], Optional[float]]:
    if device.type != "cuda":
        return None, None
    alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    return alloc, reserved


def _process_rss_mb() -> Optional[float]:
    if psutil is None:
        return None
    p = psutil.Process(os.getpid())
    return p.memory_info().rss / (1024 ** 2)


def load_models(device: torch.device, precision: str) -> Dict[str, nn.Module]:
    """
    5 моделей (разные семейства, современные, но без "супер-сложных" конфигов):
    1) DeepLabV3 (torchvision)
    2) LR-ASPP MobileNetV3 (torchvision)
    3) UPerNet + Swin-Tiny (HF / openmmlab)
    4) SegFormer-B0 (HF / nvidia)
    5) Mask2Former (HF / facebook) - semantic
    """
    models: Dict[str, nn.Module] = {}

    # torchvision
    m1 = torchvision.models.segmentation.deeplabv3_resnet50(weights="DEFAULT")
    m1.eval().to(device)
    models["torchvision/deeplabv3_resnet50"] = m1

    m2 = torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights="DEFAULT")
    m2.eval().to(device)
    models["torchvision/lraspp_mobilenet_v3_large"] = m2

    # HuggingFace transformers
    m3 = UperNetForSemanticSegmentation.from_pretrained("openmmlab/upernet-swin-tiny")
    m3.eval().to(device)
    models["hf/openmmlab-upernet-swin-tiny"] = m3

    m4 = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    m4.eval().to(device)
    models["hf/nvidia-segformer-b0-ade"] = m4

    m5 = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-small-ade-semantic")
    m5.eval().to(device)
    models["hf/facebook-mask2former-swin-small-ade-semantic"] = m5

    if device.type == "cuda" and precision == "fp16":
        for k in list(models.keys()):
            models[k] = models[k].half()

    return models


@torch.inference_mode()
def _forward(model_name: str, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Приводим выход к скаляру (mean), чтобы вычисления не "выкидывались" оптимизацией.
    """
    if model_name.startswith("torchvision/"):
        out = model(x)          # dict: {"out": (B,C,H,W), ...}
        y = out["out"]
        return y.mean()

    out = model(pixel_values=x)
    if hasattr(out, "logits") and out.logits is not None:
        return out.logits.mean()
    if hasattr(out, "masks_queries_logits") and out.masks_queries_logits is not None:
        return out.masks_queries_logits.mean()

    for v in out.to_tuple():
        if isinstance(v, torch.Tensor):
            return v.mean()
    raise RuntimeError("Не удалось извлечь тензор из выхода модели (unknown output structure).")


def benchmark_model(
    model_name: str,
    model: nn.Module,
    device: torch.device,
    precision: str,
    height: int,
    width: int,
    batch: int,
    warmup: int,
    iters: int,
) -> ResultRow:
    try:
        if precision == "fp16" and device.type == "cuda":
            dtype = torch.float16
        else:
            dtype = torch.float32

        x = torch.randn(batch, 3, height, width, device=device, dtype=dtype)

        _sync(device)
        for _ in range(warmup):
            if device.type == "cuda" and precision == "fp16":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _ = _forward(model_name, model, x)
            else:
                _ = _forward(model_name, model, x)
        _sync(device)

        _reset_cuda_peak(device)

        cpu_peak = _process_rss_mb()
        _sync(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            if device.type == "cuda" and precision == "fp16":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _ = _forward(model_name, model, x)
            else:
                _ = _forward(model_name, model, x)

            rss = _process_rss_mb()
            if rss is not None and (cpu_peak is None or rss > cpu_peak):
                cpu_peak = rss

        _sync(device)
        t1 = time.perf_counter()

        total_s = t1 - t0
        latency_ms = (total_s / iters) * 1000.0
        throughput = (batch * iters) / total_s

        gpu_alloc, gpu_reserved = _cuda_peak_alloc_reserved_mb(device)

        return ResultRow(
            model=model_name,
            device=str(device),
            precision=precision,
            height=height,
            width=width,
            batch=batch,
            warmup=warmup,
            iters=iters,
            status="OK",
            latency_ms=latency_ms,
            throughput_img_s=throughput,
            gpu_peak_alloc_mb=gpu_alloc,
            gpu_peak_reserved_mb=gpu_reserved,
            cpu_peak_rss_mb=cpu_peak,
            error=None,
        )

    except torch.cuda.OutOfMemoryError as e:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return ResultRow(
            model=model_name,
            device=str(device),
            precision=precision,
            height=height,
            width=width,
            batch=batch,
            warmup=warmup,
            iters=iters,
            status="OOM",
            latency_ms=None,
            throughput_img_s=None,
            gpu_peak_alloc_mb=None,
            gpu_peak_reserved_mb=None,
            cpu_peak_rss_mb=_process_rss_mb(),
            error=str(e),
        )
    except Exception as e:
        return ResultRow(
            model=model_name,
            device=str(device),
            precision=precision,
            height=height,
            width=width,
            batch=batch,
            warmup=warmup,
            iters=iters,
            status="ERROR",
            latency_ms=None,
            throughput_img_s=None,
            gpu_peak_alloc_mb=None,
            gpu_peak_reserved_mb=None,
            cpu_peak_rss_mb=_process_rss_mb(),
            error=repr(e),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--precision", type=str, choices=["fp32", "fp16"], default="fp16")
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out_csv", type=str, default="results_p5_inference.csv")
    args = ap.parse_args()

    device = torch.device(args.device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if device.type == "cpu" and args.precision == "fp16":
        print("[WARN] CPU + fp16 обычно не ускоряет и может быть не поддержан. Переключаюсь на fp32.")
        args.precision = "fp32"

    print(f"Device: {device}, precision: {args.precision}")
    if psutil is None:
        print("[INFO] psutil не установлен -> cpu_peak_rss_mb будет пустым (None). "
              "Если нужно мерить RAM, поставь: pip install psutil")

    models = load_models(device, args.precision)

    rows: List[ResultRow] = []
    for model_name, model in models.items():
        for b in args.batches:
            res = benchmark_model(
                model_name=model_name,
                model=model,
                device=device,
                precision=args.precision,
                height=args.height,
                width=args.width,
                batch=b,
                warmup=args.warmup,
                iters=args.iters,
            )
            rows.append(res)

            if res.status == "OK":
                print(f"[OK]  {model_name} | b={b} | {res.latency_ms:.2f} ms | "
                      f"{res.throughput_img_s:.2f} img/s | "
                      f"GPU alloc={res.gpu_peak_alloc_mb} MB | GPU res={res.gpu_peak_reserved_mb} MB | "
                      f"CPU rss={res.cpu_peak_rss_mb} MB")
            else:
                print(f"[{res.status}] {model_name} | b={b} | error={res.error}")

    df = pd.DataFrame([asdict(r) for r in rows])
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved: {args.out_csv}")


if __name__ == "__main__":
    main()

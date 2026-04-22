import patch_torch
"""
Training Script — CADI-AI Object Detection
Trains:
  1. Baseline  : YOLOv8n  (nano)
  2. Modified  : YOLOv8s  + CBAM attention hooks

RTX 4050 optimised:
  - AMP (FP16)
  - Image cache
  - Batch 16
  - Fast augmentation settings
"""

import os
import sys
import argparse
import time
import yaml
import torch

from ultralytics import YOLO
from ultralytics.utils import LOGGER


# ──────────────────────────────────────────────────────
#  GPU sanity check
# ──────────────────────────────────────────────────────
def check_gpu():
    if not torch.cuda.is_available():
        print("[WARN] CUDA not available – training on CPU (will be slow)")
        return 'cpu'
    name = torch.cuda.get_device_name(0)
    mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[+] GPU: {name}  |  VRAM: {mem:.1f} GB")
    print(f"[+] CUDA version: {torch.version.cuda}")
    return 'cuda'


# ──────────────────────────────────────────────────────
#  Common training kwargs
# ──────────────────────────────────────────────────────
def build_train_kwargs(cfg, device, project_name):
    with open(cfg) as f:
        config = yaml.safe_load(f)

    tc = config['training']
    return dict(
        data      = 'configs/cadi.yaml',
        epochs    = tc['epochs'],
        imgsz     = config['model']['img_size'],
        batch     = tc['batch_size'],
        lr0       = tc['lr0'],
        lrf       = tc['lrf'],
        momentum  = tc['momentum'],
        weight_decay = tc['weight_decay'],
        warmup_epochs= tc['warmup_epochs'],
        workers   = tc['workers'],
        device    = device,
        amp       = tc['amp'],           # FP16 — big speedup on RTX 4050
        cache     = tc['cache'],         # Cache images in RAM
        patience  = tc['patience'],      # Early stopping
        project   = 'results/runs',
        name      = project_name,
        exist_ok  = True,
        verbose   = True,
        # Augmentation — moderate settings for agricultural images
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5,
        flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.0,
        close_mosaic=15,       # Disable mosaic in final 15 epochs → cleaner fine-tuning
        label_smoothing=0.1,   # Prevents overconfidence, improves generalisation
    )


# ──────────────────────────────────────────────────────
#  Train baseline
# ──────────────────────────────────────────────────────
def train_baseline(cfg='configs/config.yaml', device='cuda'):
    print("\n" + "="*55)
    print("  Training BASELINE — YOLOv8n")
    print("="*55)

    model = YOLO('yolov8n.pt')
    kwargs = build_train_kwargs(cfg, device, 'baseline_yolov8n')

    t0 = time.time()
    results = model.train(**kwargs)
    elapsed = (time.time() - t0) / 60

    print(f"\n[✓] Baseline training done in {elapsed:.1f} min")
    # Save model
    os.makedirs('saved_models', exist_ok=True)
    model.save('saved_models/baseline_yolov8n.pt')

    # ── Inline evaluation after training ──────────────────
    _print_eval_metrics(model, 'configs/cadi.yaml', device, label='Baseline YOLOv8n')

    return results


# ──────────────────────────────────────────────────────
#  Inject CBAM hooks into YOLOv8 backbone
# ──────────────────────────────────────────────────────
def _inject_cbam_hooks(model):
    """
    Register forward hooks that apply CBAM attention to the outputs of
    selected C2f layers in BOTH the backbone and the FPN neck.
    This modifies behaviour without touching YOLO internals.

    YOLOv8s layer structure:
      Backbone C2f:  4 (P3, 128ch)  |  6 (P4, 256ch)  |  8 (P5, 512ch)
      Neck C2f    : 12 (FPN, 128ch) | 18 (PAN, 128ch)
    """
    from models.modified_yolo import CBAM

    cbam_modules = {}

    def make_hook(layer_name, channels):
        cbam = CBAM(channels).to(next(model.parameters()).device)
        cbam_modules[layer_name] = cbam

        def hook(module, input, output):
            return cbam(output)
        return hook

    # Backbone: P3, P4, P5 C2f blocks
    # Neck:     FPN top-down C2f (layer 12, 128ch) + PAN bottom-up C2f (layer 18, 128ch)
    target_layers = {
        4: 128,   # backbone P3
        6: 256,   # backbone P4
        8: 512,   # backbone P5  (NOT layer 9 — that is SPPF)
        12: 128,  # neck FPN top-down (after first up-sample concat)
        18: 128,  # neck PAN bottom-up (after down-sample concat)
    }

    hooks = []
    for idx, channels in target_layers.items():
        if idx < len(model.model.model):
            layer = model.model.model[idx]
            h = layer.register_forward_hook(make_hook(f'layer_{idx}', channels))
            hooks.append(h)
            print(f"  [+] CBAM injected at layer {idx} (ch={channels})")

    return hooks, cbam_modules


# ──────────────────────────────────────────────────────
#  Train modified model
# ──────────────────────────────────────────────────────
def train_modified(cfg='configs/config.yaml', device='cuda'):
    print("\n" + "="*55)
    print("  Training MODIFIED — YOLOv8s + CBAM + ResBlocks")
    print("="*55)

    model = YOLO('yolov8s.pt')   # Small as base — more capacity

    # Inject attention hooks
    hooks, cbam_modules = _inject_cbam_hooks(model)
    print(f"  Injected {len(hooks)} CBAM attention modules")

    kwargs = build_train_kwargs(cfg, device, 'modified_yolov8s_cbam')

    t0 = time.time()
    results = model.train(**kwargs)
    elapsed = (time.time() - t0) / 60

    # Save CBAM weights BEFORE removing hooks — they are NOT part of YOLO's
    # state dict and will be lost if we don't persist them separately.
    os.makedirs('saved_models', exist_ok=True)
    torch.save(
        {k: v.state_dict() for k, v in cbam_modules.items()},
        'saved_models/cbam_weights.pt',
    )
    # Remove hooks BEFORE saving to avoid PyTorch PicklingError on local lambda functions
    for h in hooks:
        h.remove()

    model.save('saved_models/modified_yolov8s_cbam.pt')

    print(f"\n[✓] Modified model training done in {elapsed:.1f} min")

    # ── Inline evaluation after training ──────────────────
    _print_eval_metrics(model, 'configs/cadi.yaml', device, label='Modified YOLOv8s+CBAM')

    return results


# ──────────────────────────────────────────────────────
#  Inline evaluation helper
# ──────────────────────────────────────────────────────
def _print_eval_metrics(model, data_yaml: str, device: str, label: str = 'Model'):
    """
    Run a quick YOLO val pass on the validation split and print a clean
    metrics summary table.  Called immediately after training so the user
    always sees evaluation output even without running the evaluate step.
    """
    try:
        print(f"\n{'─'*55}")
        print(f"  Evaluation Metrics — {label}")
        print(f"{'─'*55}")
        metrics = model.val(
            data    = data_yaml,
            split   = 'val',
            conf    = 0.25,
            iou     = 0.45,
            device  = device,
            verbose = False,
        )
        mp       = float(metrics.box.mp)
        mr       = float(metrics.box.mr)
        map50    = float(metrics.box.map50)
        map5095  = float(metrics.box.map)
        f1       = 2 * mp * mr / (mp + mr + 1e-9)

        import numpy as np
        ap50        = np.array(metrics.box.ap50)
        p_cls       = np.array(metrics.box.p)
        r_cls       = np.array(metrics.box.r)
        f1_cls      = 2 * p_cls * r_cls / (p_cls + r_cls + 1e-9)
        class_names = ['abiotic', 'insect', 'disease']

        # ── Overall summary ──
        print(f"  {'Metric':<20}  {'Value':>8}")
        print(f"  {'-'*30}")
        print(f"  {'mAP@0.5':<20}  {map50:>8.4f}")
        print(f"  {'mAP@0.5:0.95':<20}  {map5095:>8.4f}")
        print(f"  {'Precision':<20}  {mp:>8.4f}")
        print(f"  {'Recall':<20}  {mr:>8.4f}")
        print(f"  {'F1':<20}  {f1:>8.4f}")

        # ── Per-class breakdown ──
        print(f"\n  {'Class':<12} {'AP50':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
        print(f"  {'-'*50}")
        for i, cls in enumerate(class_names):
            if i < len(ap50):
                print(f"  {cls:<12} {ap50[i]:>8.4f} {p_cls[i]:>10.4f} {r_cls[i]:>8.4f} {f1_cls[i]:>8.4f}")
        print(f"{'─'*55}\n")

    except Exception as e:
        print(f"[WARN] Inline evaluation failed: {e}")
        print("       Run 'python run_all.py --steps evaluate' for full evaluation.")


# ──────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CADI-AI Training')
    parser.add_argument('--mode', choices=['baseline', 'modified', 'both'],
                        default='both', help='Which model to train')
    parser.add_argument('--cfg', default='configs/config.yaml')
    args = parser.parse_args()

    device = check_gpu()

    if args.mode in ('baseline', 'both'):
        train_baseline(args.cfg, device)

    if args.mode in ('modified', 'both'):
        train_modified(args.cfg, device)

    print("\n[✓] All training complete.")

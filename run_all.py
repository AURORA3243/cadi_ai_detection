"""
run_all.py — One-shot pipeline for CADI-AI assignment
Steps:
  1. Explore dataset
  2. Architecture diagram
  3. Train baseline (YOLOv8n)
  4. Train modified (YOLOv8s + CBAM)
  5. Evaluate both & generate all plots/tables
"""

import os
import sys
import argparse

# Ensure project root is on path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Silence torch/ultralytics warnings (patch_torch is optional)
try:
    import patch_torch  # noqa: F401
except ImportError:
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',   default='Data',           # ← capital D (actual folder name)
                        help='Root of CADI-AI dataset')
    parser.add_argument('--steps',  default='all',
                        help='Comma-separated steps: explore,diagram,train,evaluate')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cfg',    default='configs/config.yaml')
    args = parser.parse_args()

    steps   = [s.strip() for s in args.steps.split(',')]
    run_all = 'all' in steps

    os.makedirs('results/plots',  exist_ok=True)
    os.makedirs('saved_models',   exist_ok=True)

    # ── 1. Dataset exploration ────────────────────────────────────────────
    if run_all or 'explore' in steps:
        print("\n" + "=" * 55)
        print("  STEP 1 — Dataset Exploration")
        print("=" * 55)
        from utils.dataset_explorer import explore_dataset, compute_image_stats
        try:
            splits     = explore_dataset(args.data, save_dir='results/plots')
            train_recs = splits.get('train', [])
            if train_recs:
                compute_image_stats(train_recs)
        except RuntimeError as e:
            print(f"[WARN] Dataset exploration skipped: {e}")
            print("       Download the CADI-AI dataset first (see README).")

    # ── 2. Architecture diagram ───────────────────────────────────────────
    if run_all or 'diagram' in steps:
        print("\n" + "=" * 55)
        print("  STEP 2 — Architecture Diagram")
        print("=" * 55)
        from utils.architecture_diagram import build_architecture_diagram
        build_architecture_diagram('results/plots/architecture.png')

    # ── 3. Train ──────────────────────────────────────────────────────────
    if run_all or 'train' in steps:
        print("\n" + "=" * 55)
        print("  STEP 3 — Training")
        print("=" * 55)
        from scripts.train import train_baseline, train_modified, check_gpu
        device = check_gpu()
        train_baseline(cfg=args.cfg, device=device)
        train_modified(cfg=args.cfg, device=device)

    # ── 4. Evaluate ───────────────────────────────────────────────────────
    if run_all or 'evaluate' in steps:
        print("\n" + "=" * 55)
        print("  STEP 4 — Evaluation")
        print("=" * 55)
        from scripts.evaluate import (evaluate_model, plot_pr_curves,
                                      plot_metric_comparison, plot_per_class_f1,
                                      build_comparison_table, iou_analysis,
                                      plot_iou_comparison)
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        baseline_pt = 'saved_models/baseline_yolov8n.pt'
        modified_pt = 'saved_models/modified_yolov8s_cbam.pt'

        if not os.path.exists(baseline_pt) or not os.path.exists(modified_pt):
            print("[WARN] Trained model weights not found — run training first.")
            print(f"       Expected: {baseline_pt}")
            print(f"       Expected: {modified_pt}")
        else:
            res_b, met_b, _ = evaluate_model(baseline_pt, 'configs/cadi.yaml', device)
            res_m, met_m, _ = evaluate_model(modified_pt, 'configs/cadi.yaml', device)

            plot_pr_curves(met_b, met_m, 'results/plots')
            plot_metric_comparison(res_b, res_m, 'results/plots')
            plot_per_class_f1(res_b, res_m, 'results/plots')
            build_comparison_table(res_b, res_m, 'results/plots')

            test_img = os.path.join(args.data, 'test', 'test', 'images')
            test_lbl = os.path.join(args.data, 'test', 'test', 'labels')
            if os.path.exists(test_img):
                ious_b = iou_analysis(baseline_pt, test_img, test_lbl,
                                      device, 'results/plots')
                ious_m = iou_analysis(modified_pt, test_img, test_lbl,
                                      device, 'results/plots')
                plot_iou_comparison(ious_b, ious_m, 'results/plots')
            else:
                print(f"[WARN] IoU analysis skipped — test images not found at {test_img}")

    print("\n[✓✓] Pipeline complete. Check results/ directory.")


if __name__ == '__main__':
    main()

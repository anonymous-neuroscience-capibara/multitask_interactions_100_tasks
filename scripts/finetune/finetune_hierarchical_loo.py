#!/usr/bin/env python
"""Fine-tune leave-one-out checkpoints on the task each one held out.

Command-line wrapper around mtl/hierarchical/finetune.py:
  --train pvector  train only the new task's p_vector row (default);
  --train all      also train the shared matrices and measure forgetting.
"""

import argparse
import json
import logging
from pathlib import Path

import torch

from mtl import tasks as ft
from mtl.hierarchical.finetune import (
    DEFAULT_LOO_DIR,
    TRAIN_MODES,
    finetune,
    load_init_map,
    resolve_single_checkpoint,
    run_sweep,
)
from mtl.log import add_log_level_argument
from mtl.log import setup as setup_logging

logger = logging.getLogger(__name__)


def build_parser():
    """Command-line interface. Separate from main() so the parser can be
    imported and inspected (defaults, docs, tests) without running anything.
    """
    p = argparse.ArgumentParser(
        description="Adapt LOO checkpoints to their held-out task.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--loo-dir",
        type=str,
        default=str(DEFAULT_LOO_DIR),
        help="Directory containing the LOO checkpoints.",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--loo-index",
        type=int,
        default=0,
        help="Fine-tune the single loo_<index>_* checkpoint.",
    )
    g.add_argument(
        "--index",
        type=int,
        default=None,
        help="Fine-tune the index-th checkpoint in sorted order (0..N-1); also "
        "finds the ..._loo<i>_seed<s> naming. Handy for cluster array jobs.",
    )
    g.add_argument(
        "--ckpt-name",
        type=str,
        default=None,
        help="Fine-tune this exact checkpoint folder name.",
    )
    g.add_argument(
        "--all", action="store_true", help="Sweep every checkpoint in --loo-dir."
    )
    p.add_argument(
        "--train",
        choices=TRAIN_MODES,
        default="pvector",
        help="pvector = only the new row (forgetting zero by construction); "
        "all = new row + old rows + shared matrices, forgetting measured.",
    )
    p.add_argument(
        "--init-source",
        type=str,
        default="auto",
        help="'auto' (same output type), 'random-sametype', 'random', 'mean' "
        "(centroid of the trained rows), or a trained task name.",
    )
    p.add_argument(
        "--init-map",
        type=str,
        default=None,
        help="CSV with columns 'task,init_source' giving a per-held-out-task "
        "init source (looked up by each checkpoint's left_out_task; overrides "
        "--init-source per checkpoint, falls back to it if a task is missing).",
    )
    p.add_argument("--sample-size", type=int, default=200)
    p.add_argument("--n-val-trials", type=int, default=256)
    p.add_argument(
        "--test-trials",
        type=int,
        default=256,
        help="Test trials for the new task (and per old task with --train all); "
        "0 = no test split.",
    )
    p.add_argument("--num-epochs", type=int, default=500)
    p.add_argument(
        "--patience",
        type=int,
        default=200,
        help="Early-stop after this many epochs without a val-acc "
        "improvement (0 = disabled).",
    )
    p.add_argument("--lr", "--lr-p", dest="lr", type=float, default=1e-2,
                   help="p_vector learning rate.")
    p.add_argument("--lr-shared", type=float, default=5e-4,
                   help="Shared-matrix learning rate (--train all only).")
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="Adam weight decay (--train all only; must be 0 with pvector).")
    p.add_argument("--grad-clip", type=float, default=10.0,
                   help="Global-norm clip (--train all only; 0 = off).")
    p.add_argument("--curve-trials", type=int, default=32,
                   help="Old-task trials per task for the forgetting curve (--train all).")
    p.add_argument("--curve-every", type=int, default=10,
                   help="Epochs between forgetting-curve points (--train all; 0 = off).")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--finetune-seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument(
        "--old-fs",
        action="store_true",
        help="Restore the pre-2026-10-30 Flanker/Simon (LOO_final_veritat* checkpoints).",
    )
    p.add_argument("--threads", type=int, default=None,
                   help="torch.set_num_threads (default: leave torch's choice).")
    p.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-run checkpoints that already have a result (default is to "
        "skip/resume, with --all or --output-root).",
    )
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Exact output dir (single-checkpoint mode only).",
    )
    p.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Write each checkpoint's result to <output-root>/<checkpoint_name>/ "
        "instead of inside the checkpoint, so the (downloaded) models stay read-only.",
    )
    add_log_level_argument(p)
    return p


def restore_old_flanker_simon():
    """Same patch as score_loo_finetune_test.py --old-fs; mutates the dict the loaders read."""
    from tasks.modifiers import with_delay
    old = {"Flanker": ft.Flanker(ft.duration_params, leak=0.0, noise=0.0),
           "Simon": ft.Simon(ft.duration_params, p_congruent=0.5, noise=0.0)}
    old.update({f"{k}+delay": with_delay(v) for k, v in list(old.items())})
    ft.FOUNDATION_TASKS_MAP.update(old)


def main():
    a = build_parser().parse_args()
    setup_logging(a.log_level)
    if a.train == "pvector" and a.weight_decay:
        raise SystemExit("--weight-decay would move the frozen rows; it needs --train all.")
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.old_fs:
        restore_old_flanker_simon()

    loo_dir = Path(a.loo_dir)

    init_map = {}
    if a.init_map:
        init_map = load_init_map(a.init_map)
        logger.info(f"loaded init map for {len(init_map)} tasks from {a.init_map}")
    output_root = Path(a.output_root) if a.output_root else None
    if output_root:
        output_root.mkdir(parents=True, exist_ok=True)

    def init_for(ckpt_dir):
        """Per-checkpoint init source: --init-map by left_out_task, else --init-source."""
        if not init_map:
            return a.init_source
        held = json.loads((ckpt_dir / "metadata.json").read_text())["left_out_task"]
        return init_map.get(held, a.init_source)

    def run_one(ckpt_dir, output_dir=None):
        return finetune(
            ckpt_dir=ckpt_dir,
            sample_size=a.sample_size,
            n_val_trials=a.n_val_trials,
            num_epochs=a.num_epochs,
            lr=a.lr,
            batch_size=a.batch_size,
            finetune_seed=a.finetune_seed,
            eval_every=a.eval_every,
            init_source=init_for(ckpt_dir),
            use_gpu=a.use_gpu,
            output_dir=output_dir,
            patience=a.patience,
            train=a.train,
            lr_shared=a.lr_shared,
            weight_decay=a.weight_decay,
            grad_clip=a.grad_clip,
            test_trials=a.test_trials,
            curve_trials=a.curve_trials,
            curve_every=a.curve_every,
            extra_info={"old_fs": a.old_fs},
        )

    if a.all:
        run_sweep(loo_dir, init_for, run_one, output_root,
                  skip_existing=not a.no_skip_existing, train=a.train)
        return

    ckpt_dir = resolve_single_checkpoint(loo_dir, a.ckpt_name, a.loo_index, a.index)
    logger.info(f"checkpoint: {ckpt_dir}")
    output_dir = a.output_dir
    if output_dir is None and output_root is not None:
        output_dir = output_root / ckpt_dir.name
        if (output_dir / "results.json").exists() and not a.no_skip_existing:
            logger.info(f"{output_dir} already done; skipping")
            return
    run_one(ckpt_dir, output_dir=output_dir)


if __name__ == "__main__":
    main()

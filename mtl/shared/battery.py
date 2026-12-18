"""Choosing which tasks a run trains on.

Arm-independent: both the flat and the hierarchical joint runs take the same
--tasks / --leave-out semantics, and both need every run to agree on task order
so a task index means the same thing across checkpoints.
"""

import logging

import numpy as np

from mtl import tasks as ft

logger = logging.getLogger(__name__)


def balanced_subset(k, seed):
    """k battery tasks (battery order), dealt so every task is held out equally often.

    Shuffle r = seed // n_piles cuts the battery into equal piles; seed % n_piles picks
    the pile to train on (k divides the battery) or to hold out (100-k divides it).
    """
    all_names = list(ft.FOUNDATION_TASKS_MAP)
    n = len(all_names)
    if n % k == 0:
        n_piles, train_on_pile = n // k, True
    elif 0 < n - k and n % (n - k) == 0:
        n_piles, train_on_pile = n // (n - k), False
    else:
        raise SystemExit(f"--subset-size {k}: neither k nor {n}-k divides {n}")
    order = np.random.RandomState(1000 * k + seed // n_piles).permutation(n)
    pile = set(np.array_split(order, n_piles)[seed % n_piles].tolist())
    return [m for i, m in enumerate(all_names) if (i in pile) == train_on_pile]


def resolve_battery(a):
    """Choose the tasks this run trains on.

    Returns (all_names, names, tasks, left_out). The --tasks, --subset-size and
    --leave-out paths keep battery order, so a task's index means the same thing
    across runs; the three flags are mutually exclusive. left_out=None means the
    full battery.
    """
    all_names = list(ft.FOUNDATION_TASKS_MAP)

    left_out = None
    if a.leave_out:
        if a.leave_out not in ft.FOUNDATION_TASKS_MAP:
            raise SystemExit(f"--leave-out '{a.leave_out}' is not in the battery")
        left_out = a.leave_out

    subset_size = getattr(a, "subset_size", 0)
    if subset_size:
        if left_out is not None or a.tasks:
            raise SystemExit("--subset-size excludes --tasks and --leave-out")
        a.tasks = ",".join(balanced_subset(subset_size, a.subset_seed))

    if a.tasks:
        if left_out is not None:
            raise SystemExit("--tasks and --leave-out are mutually exclusive")
        subset = [t.strip() for t in a.tasks.split(",") if t.strip()]
        bad = [t for t in subset if t not in ft.FOUNDATION_TASKS_MAP]
        if bad:
            raise SystemExit(f"--tasks names not in the battery: {bad}")
        if len(set(subset)) != len(subset):
            raise SystemExit("--tasks contains duplicates")
        names = [n for n in all_names if n in set(subset)]
        logger.info(f"SUBSET: {len(names)} tasks: {names}")
    else:
        names = [n for n in all_names if n != left_out]

    tasks = [ft.FOUNDATION_TASKS_MAP[n] for n in names]
    return all_names, names, tasks, left_out


def single_output_dim(tasks):
    """The battery's common readout width.

    The flat arm has ONE D for every task, so a disagreement here is a battery bug
    rather than something to pad around. Checked before the loaders are built, so a
    bad --tasks list fails in a second instead of after the trial generation.
    """
    out_dims = {t.output_dim for t in tasks}
    if len(out_dims) != 1:
        raise SystemExit(f"tasks disagree on output_dim: {sorted(out_dims)}")
    return out_dims.pop()


__all__ = ["resolve_battery", "single_output_dim"]

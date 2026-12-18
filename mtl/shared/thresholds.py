"""Epochs-to-threshold: the first epoch at which a run reaches a given accuracy."""


def field_names(threshold):
    """0.8 -> ('epochs_to_80', 'reached_80'); 0.95 -> ('epochs_to_95', 'reached_95')."""
    pct = f"{threshold * 100:g}".replace(".", "_")
    return f"epochs_to_{pct}", f"reached_{pct}"


def crossing_epoch(acc, eval_epochs, threshold):
    """First epoch at which acc >= threshold, or None. Mirrors epochs_to_first_perfect.

    `eval_epochs` maps a position in `acc` to a real epoch number, for runs scored on
    an --eval-interval grid; pass None when `acc` is per-epoch and the epoch is just
    the 1-based index.
    """
    for i, v in enumerate(acc):
        if v >= threshold:
            if eval_epochs is not None:
                return int(eval_epochs[i])
            return i + 1
    return None


__all__ = ["crossing_epoch", "field_names"]

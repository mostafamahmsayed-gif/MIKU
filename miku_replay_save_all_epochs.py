"""Replay cached Whisper head training into a new directory, saving every epoch.

Place beside finetune_whisper_cached.py. Uses its unchanged cache, training
logic, preprocessing, split and seed. Does not access test recordings.
"""
import sys

import finetune_whisper_cached as base


ORIGINAL_OUT = base.OUT
base.OUT = base.ROOT / "models" / "whisper_head_cached" / "seed_42_all_epochs_replay"
original_save = base.save


def save_with_epoch_snapshot(path, obj):
    if path.name == "latest.pt":
        report = obj["history"][-1]
        assert report["epoch"] == obj["epoch"]
        snapshot = {
            "head": obj["head"],
            "signature": obj["signature"],
            "validation": report,
        }
        original_save(base.OUT / f"epoch_{obj['epoch']:02d}_head.pt", snapshot)
    original_save(path, obj)


base.save = save_with_epoch_snapshot


if __name__ == "__main__":
    original_best = ORIGINAL_OUT / "best_head.pt"
    if not original_best.exists():
        raise SystemExit(f"Original checkpoint missing: {original_best}")
    ck = base.torch.load(original_best, map_location="cpu", weights_only=True)
    report = ck["validation"]
    if report["epoch"] != 5 or abs(report["accuracy"] - 477 / 555) > 1e-12:
        raise SystemExit("Original best is not the reported epoch 5; inspect before replay")
    if len(sys.argv) != 1:
        raise SystemExit("Run without arguments; fixed replay uses --threads 4 --epochs 10")
    sys.argv = [sys.argv[0], "train", "--threads", "4", "--epochs", "10"]
    print("Original best preserved:", original_best, flush=True)
    print("Saving all replayed epochs to:", base.OUT, flush=True)
    base.main()

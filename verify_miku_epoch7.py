"""Verify saved epoch-7 Whisper head on cached validation and six WAVs.

Run beside finetune_whisper_cached.py in the existing venv_whisper_accent.
Only train/validation metadata and audio are opened; test data are excluded.
"""
import json
from pathlib import Path

import numpy as np
from torch import nn

import finetune_whisper_cached as m


def main():
    m.torch.set_num_threads(4)
    rows, model, cfg, signature = m.setup()
    ckpt_path = (m.ROOT / "models/whisper_head_cached/seed_42_all_epochs_replay"
                 / "epoch_07_head.pt")
    checkpoint = m.torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert checkpoint["signature"]["cache"] == signature, "Cache/checkpoint signature mismatch"
    report = checkpoint["validation"]
    assert report["epoch"] == 7 and abs(report["accuracy"] - 477 / 555) < 1e-12
    x = np.load(m.BASE / "activations.npy", mmap_mode="r")
    done = np.load(m.BASE / "done.npy", mmap_mode="r")
    assert x.shape == m.SHAPE and done.shape == (2444,) and done.all()

    head = model.accent_classifier
    original_fusion = head.layer_weights.detach().clone()
    head.classifier = nn.Linear(cfg["accent_proj_size"], len(m.LABELS))
    head.load_state_dict(checkpoint["head"], strict=True)
    m.torch.testing.assert_close(head.layer_weights, original_fusion, rtol=0, atol=0)
    model.eval()

    confusion = np.zeros((3, 3), dtype=np.int64)
    with m.torch.inference_mode():
        for first in range(1889, 2444, 8):
            last = min(first + 8, 2444)
            z = m.torch.from_numpy(np.array(x[first:last], copy=True))
            logits = m.classify(head, z)
            assert m.torch.isfinite(logits).all()
            truth = [m.LABELS[r["accent"]] for r in rows[first:last]]
            predictions = logits.argmax(-1).tolist()
            np.add.at(confusion, (truth, predictions), 1)
    assert confusion.tolist() == report["confusion_matrix"], (
        "Saved checkpoint does not reproduce its validation confusion matrix", confusion)
    print("Saved epoch 7 vs cached validation: PASS")
    print("Accuracy:", int(np.trace(confusion)), "/", int(confusion.sum()))
    print("Confusion matrix:", json.dumps(confusion.tolist()))

    fe = m.WhisperFeatureExtractor(**json.loads(
        (m.DIR / "processor_config.json").read_text())["feature_extractor"])
    examples = []
    for label in m.LABELS:
        matching = [i for i in range(1889, 2444) if rows[i]["accent"] == label]
        examples.extend((matching[0], matching[-1]))
    with m.torch.inference_mode():
        for i in examples:
            r = rows[i]
            path = Path(r["audio_path"])
            if not path.is_absolute():
                path = m.ROOT / path
            assert m.sha(path) == r["wav_sha256"], path
            audio, sr = m.sf.read(path, dtype="float32")
            assert sr == 16000 and audio.ndim == 1 and 0 < len(audio) <= 480000
            features = fe(audio, sampling_rate=sr, return_tensors="pt").input_features
            direct = model(features)
            cached = m.classify(head, m.torch.from_numpy(np.array(x[i:i+1], copy=True)))
            assert direct.shape == cached.shape == (1, 3)
            m.torch.testing.assert_close(direct, cached, rtol=1e-4, atol=1e-4)
            print(f"Audio/cache logits: PASS | {r['accent']} | validation row {i}")
    print("Status: EPOCH 7 VALIDATION AND END-TO-END PARITY PASS | test evaluated: NO")


if __name__ == "__main__":
    main()

"""Frozen epoch-7 diagnostic evaluation on the previously seen 555 test WAVs.

The test set was already used for Method A comparisons; this is NOT a fresh
acceptance test and must not be used to tune the model or decision threshold.
Run beside finetune_whisper_cached.py in venv_whisper_accent on Windows.
"""
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from torch import nn

import finetune_whisper_cached as m


LABELS = tuple(m.LABELS)
OUT = m.ROOT / "results" / "whisper_head_cached_epoch07_diagnostic_555"
HEAD = (m.ROOT / "models" / "whisper_head_cached"
        / "seed_42_all_epochs_replay" / "epoch_07_head.pt")


def main():
    m.torch.set_num_threads(4)
    dev, model, cfg, signature = m.setup()
    ck = m.torch.load(HEAD, map_location="cpu", weights_only=True)
    assert ck["signature"]["cache"] == signature
    assert ck["validation"]["epoch"] == 7
    assert ck["validation"]["confusion_matrix"] == [[169, 21, 12], [11, 171, 21], [7, 6, 137]]
    original_fusion = model.accent_classifier.layer_weights.detach().clone()
    model.accent_classifier.classifier = nn.Linear(cfg["accent_proj_size"], 3)
    model.accent_classifier.load_state_dict(ck["head"], strict=True)
    m.torch.testing.assert_close(model.accent_classifier.layer_weights,
                                 original_fusion, rtol=0, atol=0)
    model.eval()
    with (m.ROOT / "dataset_whisper_2999" / "metadata.csv").open(
            encoding="utf-8-sig", newline="") as f:
        test = [r for r in csv.DictReader(f) if r["split"] == "test"]
    assert Counter(r["accent"] for r in test) == {
        "american": 202, "english": 203, "scottish": 150}
    assert len(test) == 555 and len(dev) == 2444
    dev_ids = {r["source_client_id"] for r in dev}
    dev_pcm = {r["pcm_sha256"] for r in dev}
    assert not dev_ids.intersection(r["source_client_id"] for r in test)
    assert not dev_pcm.intersection(r["pcm_sha256"] for r in test)
    assert len({r["pcm_sha256"] for r in test}) == 555
    assert not OUT.exists(), f"Preserving existing result directory: {OUT}"
    print("Frozen epoch 7 | validation 477/555 | diagnostic test 555", flush=True)
    print("The test set was seen in Method A; do not tune against this run.", flush=True)
    print("Checkpoint SHA256:", m.sha(HEAD), flush=True)
    fe = m.WhisperFeatureExtractor(**json.loads(
        (m.DIR / "processor_config.json").read_text())["feature_extractor"])
    cm = np.zeros((3, 3), dtype=np.int64)
    predictions = []
    start = time.perf_counter()
    with m.torch.inference_mode():
        for index, row in enumerate(test, 1):
            path = Path(row["audio_path"])
            if not path.is_absolute():
                path = m.ROOT / path
            assert m.sha(path) == row["wav_sha256"], path
            audio, sr = m.sf.read(path, dtype="float32")
            assert sr == 16000 and audio.ndim == 1 and 0 < len(audio) <= 480000
            features = fe(audio, sampling_rate=sr, return_tensors="pt").input_features
            logits = model(features)
            assert logits.shape == (1, 3) and m.torch.isfinite(logits).all()
            prob = logits.softmax(-1)[0].tolist()
            true = m.LABELS[row["accent"]]
            predicted = int(np.argmax(prob))
            cm[true, predicted] += 1
            predictions.append({
                "index": index - 1, "source_client_id": row["source_client_id"],
                "source_clip": row["source_clip"], "wav_sha256": row["wav_sha256"],
                "truth": row["accent"], "prediction": LABELS[predicted],
                "prob_american": prob[0], "prob_english": prob[1],
                "prob_scottish": prob[2],
            })
            if index == 1 or index % 25 == 0 or index == len(test):
                print(f"Processed {index}/555 | {time.perf_counter()-start:.1f}s", flush=True)
    tp = np.diag(cm)
    recall = tp / cm.sum(axis=1)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    f1 = 2 * tp / np.maximum(cm.sum(axis=0) + cm.sum(axis=1), 1)
    result = {
        "status": "DIAGNOSTIC ONLY: test set previously seen in Method A",
        "checkpoint": str(HEAD), "checkpoint_sha256": m.sha(HEAD),
        "source_encoder_sha256": m.EXPECTED,
        "metadata_sha256": signature["metadata"],
        "class_order": list(LABELS), "n": len(test), "correct": int(tp.sum()),
        "overall_accuracy": float(tp.sum()/cm.sum()),
        "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
        "per_class": {
            k: {"n": int(cm[i].sum()), "speakers": len({r["source_client_id"]
                   for r in test if r["accent"] == k}), "recall": float(recall[i]),
                "precision": float(precision[i]), "f1": float(f1[i])}
            for i, k in enumerate(LABELS)
        },
        "confusion_matrix": cm.tolist(),
        "elapsed_seconds": time.perf_counter() - start,
    }
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (OUT / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps(result, indent=2), flush=True)
    print("Status: DIAGNOSTIC PASS (execution; fresh acceptance test still needed)", flush=True)


if __name__ == "__main__":
    main()

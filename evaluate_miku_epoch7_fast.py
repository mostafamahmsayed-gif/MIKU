"""Resume-safe epoch-7 diagnostic evaluation with a validation-only CPU benchmark.

Run beside finetune_whisper_cached.py in venv_whisper_accent. The frozen model,
30-second feature extraction, and test labels are unchanged. The 555 test WAVs
were previously evaluated with Method A; this is a diagnostic comparison.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from torch import nn

import finetune_whisper_cached as m

LABELS = tuple(m.LABELS)
HEAD = (m.ROOT / "models/whisper_head_cached/seed_42_all_epochs_replay"
        / "epoch_07_head.pt")
OUT = m.ROOT / "results/whisper_head_cached_epoch07_diagnostic_fast_555"


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temp.replace(path)


def benchmark(model, fe, dev, manual_threads):
    if manual_threads:
        m.torch.set_num_threads(manual_threads)
        print("CPU threads:", manual_threads, "(manual)", flush=True)
        return
    examples = []
    for label in LABELS:
        r = next(r for r in dev[1889:] if r["accent"] == label)
        path = Path(r["audio_path"])
        if not path.is_absolute():
            path = m.ROOT / path
        assert m.sha(path) == r["wav_sha256"]
        audio, sr = m.sf.read(path, dtype="float32")
        assert sr == 16000 and audio.ndim == 1 and 0 < len(audio) <= 480000
        examples.append(fe(audio, sampling_rate=sr, return_tensors="pt").input_features)
    times = {}
    with m.torch.inference_mode():
        for threads in (4, 8, 12):
            m.torch.set_num_threads(threads)
            model(examples[0])  # Warm up without using test audio.
            start = time.perf_counter()
            for features in examples:
                model(features)
            times[threads] = time.perf_counter() - start
            print(f"Validation-only speed: {threads} threads, "
                  f"{times[threads]:.2f}s / 3 clips", flush=True)
    winner = min(times, key=times.get)
    m.torch.set_num_threads(winner)
    print("CPU threads selected:", winner, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, choices=(4, 8, 12),
                        help="Skip benchmark and force this thread count")
    args = parser.parse_args()
    m.torch.set_num_threads(4)
    dev, model, cfg, sig = m.setup()
    checkpoint = m.torch.load(HEAD, map_location="cpu", weights_only=True)
    assert checkpoint["signature"]["cache"] == sig
    assert checkpoint["validation"]["epoch"] == 7
    assert checkpoint["validation"]["confusion_matrix"] == [
        [169, 21, 12], [11, 171, 21], [7, 6, 137]]
    original_fusion = model.accent_classifier.layer_weights.detach().clone()
    model.accent_classifier.classifier = nn.Linear(cfg["accent_proj_size"], 3)
    model.accent_classifier.load_state_dict(checkpoint["head"], strict=True)
    m.torch.testing.assert_close(model.accent_classifier.layer_weights,
                                 original_fusion, rtol=0, atol=0)
    model.eval()
    with (m.ROOT / "dataset_whisper_2999/metadata.csv").open(
            encoding="utf-8-sig", newline="") as f:
        test = [r for r in csv.DictReader(f) if r["split"] == "test"]
    assert Counter(r["accent"] for r in test) == {
        "american": 202, "english": 203, "scottish": 150}
    assert len(dev) == 2444 and len(test) == 555
    assert not {r["source_client_id"] for r in dev} & {r["source_client_id"] for r in test}
    assert not {r["pcm_sha256"] for r in dev} & {r["pcm_sha256"] for r in test}
    assert len({r["pcm_sha256"] for r in test}) == 555
    head_hash = m.sha(HEAD)
    fe = m.WhisperFeatureExtractor(**json.loads(
        (m.DIR / "processor_config.json").read_text())["feature_extractor"])

    OUT.mkdir(parents=True, exist_ok=True)
    progress_path = OUT / "progress.json"
    if (OUT / "report.json").exists():
        raise SystemExit(f"Completed report already exists: {OUT / 'report.json'}")
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        assert progress["checkpoint_sha256"] == head_hash
        assert progress["metadata_sha256"] == sig["metadata"]
        records = progress["predictions"]
        assert len(records) <= len(test)
        for i, saved in enumerate(records):
            assert saved["index"] == i
            assert saved["wav_sha256"] == test[i]["wav_sha256"]
            assert saved["truth"] == test[i]["accent"]
    else:
        records = []
    print("Frozen epoch 7 | diagnostic test: 555 | already saved:", len(records), flush=True)
    print("Prior Method A used these test clips; do not tune on this run.", flush=True)
    benchmark(model, fe, dev, args.threads)

    start = time.perf_counter()
    with m.torch.inference_mode():
        for i in range(len(records), len(test)):
            row = test[i]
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
            pred = int(np.argmax(prob))
            records.append({
                "index": i, "source_client_id": row["source_client_id"],
                "source_clip": row["source_clip"], "wav_sha256": row["wav_sha256"],
                "truth": row["accent"], "prediction": LABELS[pred],
                "prob_american": prob[0], "prob_english": prob[1],
                "prob_scottish": prob[2],
            })
            if (i + 1) % 25 == 0 or i + 1 == len(test):
                atomic_json(progress_path, {
                    "checkpoint_sha256": head_hash, "metadata_sha256": sig["metadata"],
                    "predictions": records})
                print(f"Saved {i+1}/555 | {time.perf_counter()-start:.1f}s "
                      "this run", flush=True)
    cm = np.zeros((3, 3), dtype=np.int64)
    for record in records:
        cm[m.LABELS[record["truth"]], m.LABELS[record["prediction"]]] += 1
    tp = np.diag(cm)
    recall = tp / cm.sum(1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    report = {
        "status": "DIAGNOSTIC ONLY: test set previously used in Method A",
        "checkpoint_sha256": head_hash, "source_encoder_sha256": m.EXPECTED,
        "metadata_sha256": sig["metadata"], "class_order": list(LABELS),
        "n": 555, "correct": int(tp.sum()),
        "overall_accuracy": float(tp.sum()/555),
        "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
        "per_class": {label: {
            "n": int(cm[j].sum()), "speakers": len({r["source_client_id"]
                for r in test if r["accent"] == label}),
            "recall": float(recall[j]), "precision": float(precision[j]),
            "f1": float(f1[j])} for j, label in enumerate(LABELS)},
        "confusion_matrix": cm.tolist(),
    }
    with (OUT / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    atomic_json(OUT / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    print("Status: DIAGNOSTIC PASS | fresh acceptance set still needed", flush=True)


if __name__ == "__main__":
    main()

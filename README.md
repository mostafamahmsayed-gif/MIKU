# MIKU — Accent Coach

MIKU is a student capstone project exploring accent recognition and pronunciation feedback on a Raspberry Pi. The target accent classes in these development scripts are American, English, and Scottish.

## Repository scope

This repository contains 60 recovered Python development scripts from the project archive dated 27 November 2026. They cover data preparation, speaker and duplicate checks, feature extraction, classifier training, fine-tuning, and evaluation.

**This is the model-development source archive, not a complete runnable snapshot of the Raspberry Pi application.** The latest GUI and application modules (`miku.py`, `recorder.py`, `audio_engine.py`, `assessment_engine.py`, and `voice_engine.py`) were not included in the recovered archive. Model weights, audio datasets, feature caches, and experimental result files are also not included.

## Guide for evaluators

| Area | Example source files |
| --- | --- |
| Data preparation | `prepare_whisper_dataset.py`, `split_dataset_4047_701515.py` |
| Speaker and duplicate checks | `audit_cv21_fresh_speakers_v2.py`, `screen_independent_near_duplicates.py` |
| Feature extraction | `extract_whisper_embeddings.py`, `extract_fta_activations_windows.py` |
| Classifier training | `train_whisper_classifiers.py`, `train_mlp_4047_701515.py` |
| Fine-tuning | `finetune_whisper_head.py`, `finetune_whisper_cached.py` |
| Evaluation | `evaluate_independent_600.py`, `evaluate_miku_epoch7_fast.py` |

Some scripts represent historical experiments and alternative model configurations. They are not one sequential pipeline, and their presence does not establish final model performance.

## Setup and limitations

The scripts are preserved unchanged. Many resolve data and model paths relative to their own directory, so review each script's paths and required inputs before running it. Several use Python 3.11's `hashlib.file_digest`.

`requirements-development.txt` lists external packages identified from imports. Versions have not been reconstructed or tested as a compatible environment. Install the appropriate PyTorch build for your machine and restore the required datasets, weights, metadata, and caches before running the relevant experiment. Dataset access may require your own provider account and acceptance of the provider's terms.

All 60 source files passed Python syntax parsing during repository preparation. Training, inference, hardware operation, and end-to-end reproduction were not run because the required assets are absent.

## Provenance

Source: `MIKU_Realigned_Master_Handoff_Package_2026-11-27.zip`, recovered from the project's previously saved files. Original Python source content is unchanged. `SHA256SUMS.txt` lists checksums for the recovered source files. Private conversation transcripts and terminal logs have not been included.

## Download and contribute

Use **Code → Download ZIP**, or clone this repository with Git. Keep the script files together because several import each other. Review the script guide and missing-assets notes above before attempting an experiment.

To propose improvements, fork the repository, create a branch, make a focused change, and open a pull request describing what changed and how you tested it. Use Issues for bugs and setup questions. Do not commit access tokens, personal recordings, or third-party datasets and model weights without their applicable permissions.

A complete Raspberry Pi installation guide and runnable application release remain pending recovery of the actual device application and its model assets.

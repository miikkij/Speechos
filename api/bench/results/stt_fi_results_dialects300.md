# Finnish STT benchmark — dialects300

Date 2026-12-23 · seed=1234 · n≤300/dataset · device=cuda · faster-whisper compute=float16, beam=5, vad_filter=True

| Model | Dataset | n | clip avg (s) | WER | CER | RTF | lat.med (s) | lat.p95 (s) | cold (s) | License | Train overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| fi-dialects | skn-dialects | 300 | 15.0 | 21.8% | 9.03% | 0.148 | 2.07 | 4.52 | 2.01 | Apache-2.0 | in-domain: SKN train split in training data (test municipalities clean) |
| fi-dialects | fleurs | 300 | 12.7 | 7.7% | 1.72% | 0.153 | 1.89 | 3.21 | 3.13 | Apache-2.0 |  |
| fi-whisper-v3 | skn-dialects | 300 | 15.0 | 53.7% | 19.37% | 0.170 | 2.69 | 4.42 | 3.08 | Apache-2.0 |  |
| fi-whisper-v3 | fleurs | 300 | 12.7 | 6.2% | 1.43% | 0.145 | 1.69 | 3.49 | 2.30 | Apache-2.0 | in-domain: FLEURS-fi train split in training data (test clean) |
| large-v3 | skn-dialects | 300 | 15.0 | 38.9% | 18.38% | 0.161 | 2.23 | 5.13 | 1.83 | MIT |  |
| large-v3 | fleurs | 300 | 12.7 | 7.5% | 1.53% | 0.118 | 1.44 | 2.57 | 1.78 | MIT |  |

Model and dataset revisions: `model_revision` / `dataset_revision` in the JSON. WER/CER on normalized text. ⚠ LEAK rows: the eval split was in that model's training data — not a valid comparison.

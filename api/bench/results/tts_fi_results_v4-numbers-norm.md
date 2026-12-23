# Finnish TTS benchmark — v4-numbers-norm

Date 2026-12-23 · 10 sentences (0 short) × seeds [0, 1, 2] · judge Systran/faster-whisper-large-v3@edaa852ec7e145841d8ffdb056a99866b5f0a478 (beam 5, VAD) · device cuda · ref voice `reference_finnish.wav`

| Engine | runs | CER mean ± sd | WER mean ± sd | short CER | catastr./run | RTF | TTFA med (s) | TTFA short (s) | utmos22 | VRAM (GB) | local | License |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| piper-fi | 3 | 17.94% ± 1.40% | 26.6% ± 2.7% | 0.0% | 2.3 | 0.094 | 0.47 | 0.00 | 3.32 | 0.6 | yes | engine GPL-3.0 (piper-tts 1.4); voice data CC0, fine-tuned from lessac (Blizzard-2013 data licence) |
| supertonic-f1 | 3 | 14.97% ± 0.74% | 24.0% ± 1.8% | 0.0% | 3.0 | 0.470 | 2.64 | 0.00 | 4.04 | 0.6 | yes | code MIT, model OpenRAIL-M |
| supertonic-m1 | 3 | 15.22% ± 0.97% | 23.4% ± 1.6% | 0.0% | 3.0 | 0.735 | 4.21 | 0.00 | 3.92 | 0.6 | yes | code MIT, model OpenRAIL-M |

- CER/WER: round-trip TTS → STT judge, corpus-level per run; ± = sd across seeds (stability).
- catastr./run: sentences with CER > 30% (repetition, truncation, babble).
- TTFA = time to first audio chunk via the engine API (= full synthesis for non-streaming).
- UTMOS22/UTMOSv2: English-trained naturalness predictors — relative ranking only.
- VRAM: peak torch allocation while the engine ran (includes UTMOS activations, excludes the CT2 judge).
- Revisions and per-sentence transcripts: see the JSON.

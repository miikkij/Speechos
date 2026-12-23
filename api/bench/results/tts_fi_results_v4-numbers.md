# Finnish TTS benchmark — v4-numbers

Date 2026-12-23 · 10 sentences (0 short) × seeds [0, 1, 2] · judge Systran/faster-whisper-large-v3@edaa852ec7e145841d8ffdb056a99866b5f0a478 (beam 5, VAD) · device cuda · ref voice `reference_finnish.wav`

| Engine | runs | CER mean ± sd | WER mean ± sd | short CER | catastr./run | RTF | TTFA med (s) | TTFA short (s) | utmos22 | VRAM (GB) | local | License |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| piper-fi | 3 | 10.20% ± 3.60% | 17.7% ± 4.8% | 0.0% | 1.3 | 0.198 | 0.96 | 0.00 | 3.29 | 0.6 | yes | engine GPL-3.0 (piper-tts 1.4); voice data CC0, fine-tuned from lessac (Blizzard-2013 data licence) |
| supertonic-f1 | 3 | 6.04% ± 2.90% | 16.1% ± 1.8% | 0.0% | 0.7 | 0.581 | 2.97 | 0.00 | 4.03 | 0.6 | yes | code MIT, model OpenRAIL-M |
| supertonic-m1 | 3 | 6.80% ± 0.82% | 15.6% ± 1.6% | 0.0% | 1.0 | 0.409 | 2.02 | 0.00 | 3.80 | 0.6 | yes | code MIT, model OpenRAIL-M |

- CER/WER: round-trip TTS → STT judge, corpus-level per run; ± = sd across seeds (stability).
- catastr./run: sentences with CER > 30% (repetition, truncation, babble).
- TTFA = time to first audio chunk via the engine API (= full synthesis for non-streaming).
- UTMOS22/UTMOSv2: English-trained naturalness predictors — relative ranking only.
- VRAM: peak torch allocation while the engine ran (includes UTMOS activations, excludes the CT2 judge).
- Revisions and per-sentence transcripts: see the JSON.

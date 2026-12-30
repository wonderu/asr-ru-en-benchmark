# Russian, English and mixed speech: a recogniser benchmark

*[Русская версия](README.ru.md)*

Which open speech recogniser copes with Russian speech that has English words inside, and what does it
cost on an ordinary processor? This repository holds everything needed to repeat the comparison: the
scripts, the 199 recordings and every text each engine wrote.

## Results

Share of wrong words (WER), four threads of a 2.1 GHz Xeon, no GPU. Synthetic sets are the average of clean,
10 dB and 5 dB noise. Everything, including dictation modes and noise levels: [results/2026-12-30.md](results/2026-12-30.md);
every recognised text: [results/2026-12-30.json](results/2026-12-30.json).

| Model | Mixed | Russian | English | Real voices, ru | Real voices, en | CPU s per audio s | RAM peak |
|---|---|---|---|---|---|---|---|
| GigaAM-v4 | **1.5 %** | 2.1 % | 1.1 % | 2.2 % | 4.4 % | 0.20 | 1.7 GB |
| GigaAM Multilingual v2 | 2.4 % | **0.2 %** | 0.6 % | **2.0 %** | 3.3 % | 0.52 | 4.8 GB |
| Whisper large-v3 | 3.1 % | 7.1 % | **0.0 %** | 3.2 % | **2.3 %** | 4.54 | 4.0 GB |
| Whisper large-v3-turbo | 3.3 % | 7.3 % | 0.2 % | 3.3 % | 3.1 % | 3.24 | 2.1 GB |
| tinyasr | 6.8 % | 6.8 % | 0.2 % | 4.9 % | 5.9 % | **0.05** | **0.1 GB** |
| Whisper small | 13.4 % | 16.2 % | 0.5 % | 9.6 % | 4.7 % | 1.21 | 1.2 GB |
| Parakeet v3 | 17.5 % | 5.9 % | **0.0 %** | 4.4 % | 4.0 % | 0.39 | 5.6 GB |

Parakeet is fine on one language, but writes English words inside a Russian phrase in Cyrillic. Large Whisper
is flawless on our clean mixed phrases and invents text in strong noise.

## Repeat it

Linux x86-64 or ARM; needs `git`, `cargo`, `gcc`, `curl`, `ffmpeg` and `uv`. Downloads about 13 GB.

```bash
./setup.sh                      # once: builds the recognisers into .work/ at pinned versions
.work/venv/bin/python run.py    # about 3 hours on 4 cores; writes results/<date>.json and .md
```

Close other heavy programs first: the engines run one after another, and processor time and waits are
measured. `--engines`, `--sets`, `--threads` and `--snr` narrow a run (`run.py --help`).
`--merge a.json b.json` joins results of one machine and scores their texts again, for example after a
change in `phrases.jsonl`.

## Engines

| Name | What runs |
|---|---|
| `gigaam` | [GigaAM-v4](https://github.com/salute-developers/GigaAM) `v4_rnnt`, PyTorch |
| `gigaam-multilingual` | [GigaAM Multilingual v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) `multilingual_v2_rnnt`, PyTorch |
| `tinyasr` | [tinyasr](https://github.com/dkaraush/tinyasr), model `en-ru-uk`, INT4 |
| `parakeet` | [Parakeet TDT 0.6b v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), NeMo 3.0.0 |
| `whisper-*` | [Whisper](https://github.com/openai/whisper) `small`, `large-v3-turbo`, `large-v3` through faster-whisper, INT8 |

Whisper and tinyasr are told the language (Russian for mixed phrases). GigaAM-v4 and Parakeet take none,
GigaAM Multilingual detects it (`gigaam-multilingual-ru-en` is told that the speech is Russian-English). All
other settings are the defaults. The precision differs, so this compares ready-to-run packages, not
architectures on equal terms.

`*-live` engines are dictation. tinyasr streams by itself. For GigaAM and Parakeet `-live` recognises the
phrase so far again every second. `gigaam-stream-160`, `-320` and `-640` (and `gigaam-multilingual-stream-640`) are GigaAM's own streaming mode
with that many milliseconds of future context. Whisper has no `-live`: one pass takes longer than a second.
`tinyasr-live-hint` also gets the list of the English terms in the set, so its result is a best case.
The live engines do not run on FLEURS.

## Recordings

| Set | Recordings | What |
|---|---|---|
| `mixed` | 40 | Russian phrases with English inside, synthetic voices |
| `ru` | 19 | fully Russian phrases of the same kind, synthetic voices |
| `en` | 20 | their English counterparts, synthetic voices |
| `fleurs-ru`, `fleurs-en` | 60 + 60 | real people reading, from Google's [FLEURS](https://huggingface.co/datasets/google/fleurs) test split |
| `meme` | 1 | «Смотря какой fabric…», for fun; not in the repository, see below; not part of any other number |

`mixed` has ten phrases of each kind: `brand` (equipment names), `term` (work terms), `screen` (texts from a
machine's screen) and `phrase` (a whole English sentence).

Synthetic recordings run three times: clean and with workshop noise at 10 and 5 dB. The noise is computed in
`noise.py` from the phrase id, so it is the same every time. FLEURS runs as recorded. Its phrases are a
random pick (fixed seed, half women and half men) among those without digits, number words or letters of
another alphabet, so that writing "5" or "five" cannot decide a result.

The `meme` line is a real person mixing the languages: a famous moment of
[an old interview](https://www.youtube.com/watch?v=kOhQUGPIJTU). The clip is not ours, so it is not here and a run
skips it. To include it, save the sentence «Смотря какой fabric, смотря откуда приходит fabric, смотря сколько
details» as `audio/meme-01.flac` (16 kHz, mono).

To add a phrase: a line in `phrases.jsonl` and a 16 kHz mono FLAC in `audio/`.

## The numbers

- **WER**: share of wrong words, ignoring case, punctuation, hyphens and `ё`/`е`.
- An English term written as it sounds ("Сименс", "рут коуз") is **not** an error: the word was heard, and a
  glossary can fix the spelling. The accepted spellings are in the `also` field of `phrases.jsonl`. The list was
  extended with what the engines wrote, and all are scored with the same list. A different word ("фермер" for
  "firmware") is an error, and so is a whole English sentence written in Cyrillic.
- **Terms, Latin / heard**: English terms written exactly as in the reference / also counting `also`.
- **CPU s per audio s**: processor time of all threads. 0.5 means half a core while someone speaks.
- **Wait after speech**: from the last sound to the final text.
- **RAM**: resident memory of the engine's process, read from `/proc`.

## Is Parakeet run correctly?

Its result on mixed speech surprised us, so `checks/parakeet.py` looks for a mistake of ours:

- `same`: [onnx-asr](https://github.com/istupakov/onnx-asr), which shares no code with NeMo, on the same recordings:
  352 of 358 texts are identical, the other six differ only in a space next to a dash.
- `fleurs`: the whole FLEURS test split, 1422 recordings: 5.56 % wrong words in Russian and 5.43 % in English.
  [NVIDIA reports](https://arxiv.org/abs/2509.14128) 5.51 % and 4.85 %; the English gap is probably text normalisation.

So the model runs as intended. It makes no error on the English set even in noise; it fails when the languages mix.

## Limits

- Most voices are synthetic and read clearly. The mixed phrases have no real voices, except the one meme.
- The noise is modelled; a real workshop also has echo and other people talking.
- The sets are small. A gap of a few tenths of a percent means nothing.
- No GPU was used; the order by speed may differ there.
- FLEURS is public, so any model may have seen it in training.

## Licence

The code is MIT. The recordings are not: see [audio/LICENSE.md](audio/LICENSE.md). The synthetic ones are for
non-commercial use with attribution to [elevenlabs.io](https://elevenlabs.io); FLEURS is CC BY 4.0. The author is
not affiliated with any maker of these models.

"""Is Parakeet run correctly? Two independent answers.

    uv venv .work/onnx-venv && uv pip install -p .work/onnx-venv/bin/python "onnx-asr[cpu,hub]==0.13.0" soundfile
    .work/onnx-venv/bin/python checks/parakeet.py same results/2026-12-30.json   # ONNX port against our NeMo texts
    .work/onnx-venv/bin/python checks/parakeet.py fleurs FLEURS_DIR              # against NVIDIA's own numbers

``same`` recognises this benchmark's recordings with onnx-asr, which shares no code with NeMo, and counts
identical texts. ``fleurs`` recognises the whole FLEURS test split for Russian and English (4 hours of
speech) from FLEURS_DIR/{ru_ru,en_us}/{test.tsv,audio/test/*.wav}; NVIDIA reports 5.51 % and 4.85 %
(https://arxiv.org/abs/2509.14128, table 11).
"""

import csv
import json
import sys
import tempfile
from pathlib import Path

import onnx_asr
import soundfile as sf

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from run import prepare  # noqa: E402
from scoring import errors, words  # noqa: E402

LEVELS = ["clean", "10", "5"]


def same(model, results: Path) -> None:
    report = json.loads(results.read_text())
    ours = next(r for r in report["results"] if r["engine"] == "parakeet")["rows"]
    phrases = [json.loads(line) for line in (ROOT / "phrases.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        prepare(phrases, LEVELS, Path(tmp))
        different = []
        for row in ours:
            text = model.recognize(f"{tmp}/{row['id']}-{row['level']}.wav")
            if text != row["text"]:
                different.append((row["id"], row["level"], row["text"], text))
    print(f"{len(ours) - len(different)} of {len(ours)} texts are identical")
    for item in different:
        print(*item, sep="\n  ")


def fleurs(model, folder: Path) -> None:
    for name in ("ru_ru", "en_us"):
        wrong = total = count = 0
        with (folder / name / "test.tsv").open() as file:
            for _, wav, _, reference, *_ in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
                audio, rate = sf.read(folder / name / "audio/test" / wav, dtype="float32")
                expected, heard = words(reference), words(model.recognize(audio, sample_rate=rate))
                wrong, total, count = wrong + errors(expected, heard), total + len(expected), count + 1
        print(f"{name}: {count} recordings, {wrong} of {total} words wrong, {100 * wrong / total:.2f} %", flush=True)


if __name__ == "__main__":
    recogniser = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
    {"same": same, "fleurs": fleurs}[sys.argv[1]](recogniser, Path(sys.argv[2]))

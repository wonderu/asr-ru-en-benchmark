"""Compare recognisers on Russian, English and mixed speech: errors, English terms, CPU and memory.

    ./setup.sh                                  # once: builds the recognisers into .work/
    .work/venv/bin/python run.py                # every engine, every set, 4 threads: ~3 hours
    .work/venv/bin/python run.py --engines gigaam tinyasr-live --threads 4 --snr clean

One engine runs at a time, as a separate process that loads its model once. CPU time and memory are
read from ``/proc`` (Linux), from outside the engine, so all are measured the same way.
"""

import argparse
import json
import os
import subprocess
import tempfile
import time
import wave
from datetime import date
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import soundfile as sf

from noise import RATE, mix
from scoring import score

HERE = Path(__file__).parent
WORK = HERE / ".work"
SETS = ("mixed", "meme", "ru", "en", "fleurs-ru", "fleurs-en")
ENGINES = (
    *("gigaam", "gigaam-live", "gigaam-stream-160", "gigaam-stream-320", "gigaam-stream-640"),
    *("gigaam-multilingual", "gigaam-multilingual-live", "gigaam-multilingual-stream-640"),
    "gigaam-multilingual-ru-en",
    *("parakeet", "parakeet-live", "tinyasr", "tinyasr-live", "tinyasr-live-hint"),
    *("whisper-small", "whisper-large-v3-turbo", "whisper-large-v3"),
)


def command(engine: str, threads: int, hint: str) -> list[str]:
    mode = "live" if "live" in engine else "file"
    if engine.startswith("gigaam"):
        model = "multilingual_v2_rnnt" if "multilingual" in engine else "v4_rnnt"
        mode = engine.rsplit("-", 1)[1] if "stream" in engine else "ru-en" if engine.endswith("ru-en") else mode
        return [str(WORK / "venv/bin/python"), str(HERE / "gigaam_worker.py"), model, str(threads), mode]
    if engine.startswith("parakeet"):
        python, model = str(WORK / "parakeet-venv/bin/python"), str(WORK / "parakeet-tdt-0.6b-v3.nemo")
        return [python, str(HERE / "parakeet_worker.py"), model, str(threads), mode]
    if engine.startswith("whisper"):
        python, model = str(WORK / "whisper-venv/bin/python"), str(WORK / engine.removesuffix("-live"))
        return [python, str(HERE / "whisper_worker.py"), model, str(threads), mode]
    paths = [str(WORK / name) for name in ("tinyasr_worker", "en-ru-uk.tzf", "vad.onnx")]
    return [*paths, str(threads), mode, hint if engine.endswith("hint") else ""]


def cpu_seconds(pid: int) -> float:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def memory_mb(pid: int, key: str) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) // 1024
    return 0


def text_of(lines: list[str]) -> str:
    """The final text out of a worker's output lines (a windowed worker's object, or tinyasr's words and events)."""
    done: list[str] = []
    for line in lines:
        data = json.loads(line)
        if isinstance(data, dict):
            return str(data.get("text", ""))
        for item in data:
            if item.get("type") == "replace":
                done = []
            if item.get("type") in ("commit", "replace"):
                done += [w["text"] for w in item["words"]]
            elif "type" not in item:
                done.append(item["text"])
    return " ".join(done)


class Worker:
    def __init__(self, engine: str, threads: int, hint: str) -> None:
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
        started = time.monotonic()
        self.process = subprocess.Popen(
            command(engine, threads, hint), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
        )
        while self.read() != "ready":
            pass
        self.load_seconds = time.monotonic() - started
        self.pid = self.process.pid
        self.idle_mb = memory_mb(self.pid, "VmRSS")

    def read(self) -> str:
        assert self.process.stdout
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit(f"the engine stopped: exit code {self.process.wait()}")
        return line.strip()

    def recognise(self, path: Path, lang: str) -> tuple[str, float, float]:
        """Text, CPU seconds and the wait after the end of speech."""
        assert self.process.stdin
        before = cpu_seconds(self.pid)
        self.process.stdin.write(f"{lang} {path}\n")
        self.process.stdin.flush()
        lines: list[str] = []
        while not (line := self.read()).startswith('{"done"'):
            lines.append(line)
        return text_of(lines), cpu_seconds(self.pid) - before, json.loads(line)["done"]

    def close(self) -> int:
        peak = memory_mb(self.pid, "VmHWM")
        assert self.process.stdin
        self.process.stdin.close()
        self.process.wait()
        return peak


def write_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((audio * 32767).astype("<i2").tobytes())


def audio_of(phrase: dict[str, Any]) -> Path:
    return HERE / "audio" / f"{phrase['id']}.flac"


def levels_of(phrase: dict[str, Any], levels: list[str]) -> list[str]:
    """Noise is added to studio-clean synthetic voices only; real speech stays as recorded."""
    return levels if phrase["source"] == "elevenlabs" else [level for level in levels if level == "clean"]


def prepare(phrases: list[dict[str, Any]], levels: list[str], folder: Path) -> dict[str, float]:
    seconds = {}
    for phrase in phrases:
        speech, rate = sf.read(audio_of(phrase), dtype="float32")
        assert rate == RATE, phrase["id"]
        seconds[phrase["id"]] = len(speech) / RATE
        for level in levels_of(phrase, levels):
            write_wav(
                folder / f"{phrase['id']}-{level}.wav",
                mix(speech, None if level == "clean" else float(level), phrase["id"]),
            )
    return seconds


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = {key: sum(r[key] for r in rows) for key in ("errors", "words", "terms", "latin", "heard")}

    def share(count: int) -> float | None:
        return round(100 * count / total["terms"], 1) if total["terms"] else None

    return {
        "phrases": len(rows),
        "errors": total["errors"],
        "words": total["words"],
        "perfect": sum(r["errors"] == 0 for r in rows),
        "wer": round(100 * total["errors"] / total["words"], 1),
        "terms": total["terms"],
        "terms_latin": share(total["latin"]),
        "terms_heard": share(total["heard"]),
    }


def run(engine: str, threads: int, phrases: list[dict[str, Any]], levels: list[str], folder: Path,
        seconds: dict[str, float]) -> dict[str, Any]:  # fmt: skip
    hint = ", ".join(sorted({t["term"] for p in phrases if p["kind"] != "phrase" for t in p["terms"]}))
    worker = Worker(engine, threads, hint)
    worker.recognise(folder / f"{phrases[0]['id']}-{levels[0]}.wav", phrases[0]["lang"])  # warm-up, not counted
    rows = []
    for level in levels:
        for phrase in phrases:
            if level not in levels_of(phrase, levels):
                continue
            text, cpu, wait = worker.recognise(folder / f"{phrase['id']}-{level}.wav", phrase["lang"])
            row = {"seconds": round(seconds[phrase["id"]], 2), "cpu": round(cpu, 3), "wait": round(wait, 3)}
            row |= {key: phrase[key] for key in ("id", "set", "kind")}
            rows.append({**row, "level": level, "text": text, **score(phrase, text)})
    return {
        "engine": engine,
        "threads": threads,
        "load_seconds": round(worker.load_seconds, 1),
        "idle_mb": worker.idle_mb,
        "peak_mb": worker.close(),
        **summaries(rows),
        "rows": rows,
    }


def cost(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "cpu_per_audio_second": round(sum(r["cpu"] for r in rows) / sum(r["seconds"] for r in rows), 3),
        "wait_median": median(r["wait"] for r in rows),
        "wait_max": max(r["wait"] for r in rows),
    }


def summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def by_level(part: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            level: summary([r for r in part if r["level"] == level])
            for level in dict.fromkeys(r["level"] for r in part)
        }

    def by(key: str) -> dict[str, Any]:
        return {value: summary([r for r in rows if r[key] == value]) for value in dict.fromkeys(r[key] for r in rows)}

    short = [r for r in rows if r["set"] in ("mixed", "ru", "en")]
    long = [r for r in rows if r["set"].startswith("fleurs")]
    return {
        "cost": {name: cost(part) for name, part in (("short", short), ("long", long)) if part},
        "sets": by("set"),
        "kinds": by("kind"),
        "set_levels": {
            name: by_level([r for r in rows if r["set"] == name]) for name in dict.fromkeys(r["set"] for r in rows)
        },
    }


def merged(paths: list[Path], phrases: list[dict[str, Any]]) -> dict[str, Any]:
    """Earlier results in one report, their texts scored again with today's ``phrases.jsonl``."""
    reports = [json.loads(path.read_text()) for path in paths]
    machines = {(r["cpu"], r["cores"]) for r in reports}
    if len(machines) > 1:
        raise SystemExit(f"the results come from different machines: {machines}")
    known = {p["id"]: p for p in phrases}
    results = [result for report in reports for result in report["results"]]
    for result in results:
        rows = [{**r, **score(known[r["id"]], r["text"])} for r in result.pop("rows") if r["id"] in known]
        result.update(summaries(rows))
        result["rows"] = rows
    return {**reports[0], "results": results}


def table(results: list[dict[str, Any]]) -> str:
    out = ["## Wrong words", "", "| Engine | " + " | ".join(SETS) + " |", "|---" * (len(SETS) + 1) + "|"]
    for r in results:
        cells = [f"{r['sets'][s]['wer']} %" if s in r["sets"] else "" for s in SETS]
        out.append(f"| {r['engine']} | " + " | ".join(cells) + " |")
    out += [
        "",
        "## By noise level",
        "",
        "| Engine | Set | Noise | Wrong / all words | WER | Perfect | Terms, Latin | Terms, heard |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        for name, levels in r["set_levels"].items():
            for level, s in levels.items():
                noise = level if level == "clean" else f"{level} dB"
                terms = [f"{s[k]} %" if s["terms"] else "" for k in ("terms_latin", "terms_heard")]
                out.append(
                    f"| {r['engine']} | {name} | {noise} | {s['errors']} / {s['words']} | {s['wer']} % "
                    f"| {s['perfect']}/{s['phrases']} | {terms[0]} | {terms[1]} |"
                )
    out += [
        "",
        "## Cost",
        "",
        "Short: our phrases of 2 to 7 seconds. Long: FLEURS, about 10 seconds each.",
        "",
        "| Engine | Threads | CPU s per audio s, short / long | Wait after speech, short: median / max | RAM idle "
        "| RAM peak | Load |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        cpu = " / ".join(f"{part['cpu_per_audio_second']:.2f}" for part in r["cost"].values())
        wait = next(iter(r["cost"].values()), {"wait_median": 0, "wait_max": 0})
        out.append(
            f"| {r['engine']} | {r['threads']} | {cpu} | {wait['wait_median']:.2f} / {wait['wait_max']:.2f} s "
            f"| {r['idle_mb']} MB | {r['peak_mb']} MB | {r['load_seconds']} s |"
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    parser.add_argument("--threads", nargs="+", type=int, default=[4])
    parser.add_argument("--snr", nargs="+", default=["clean", "10", "5"], help="'clean' or a level in dB")
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    parser.add_argument("--merge", nargs="+", type=Path, help="join and rescore these result files, run nothing")
    parser.add_argument("--out", type=Path, default=HERE / "results" / f"{date.today()}.json")
    args = parser.parse_args()
    phrases = [json.loads(line) for line in (HERE / "phrases.jsonl").read_text().splitlines()]
    phrases = [p for p in phrases if p["set"] in args.sets]
    for phrase in [p for p in phrases if not args.merge and not audio_of(p).exists()]:
        print(f"skipped, no recording: {phrase['id']} ({phrase['source']})")
        phrases.remove(phrase)
    if args.merge:
        report = merged(args.merge, phrases)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            seconds = prepare(phrases, args.snr, Path(tmp))
            results = []
            for threads in args.threads:
                for engine in args.engines:
                    results.append(run(engine, threads, phrases, args.snr, Path(tmp), seconds))
                    print(f"{engine} on {threads} thread(s): done", flush=True)
        info = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((x.split(":")[1].strip() for x in info if x.startswith("model name")), "unknown")
        report = {"date": str(date.today()), "cpu": cpu, "cores": os.cpu_count(), "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    text = f"# {report['date']}, {report['cpu']}, {report['cores']} cores\n\n{table(report['results'])}\n"
    args.out.with_suffix(".md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()

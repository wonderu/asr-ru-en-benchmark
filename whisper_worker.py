"""Local Whisper worker of the benchmark (faster-whisper, int8 on the processor).

    python whisper_worker.py MODEL_DIR THREADS file|live

The language comes from ``phrases.jsonl``: Russian for mixed phrases. Everything else is
faster-whisper's default. The loop is in ``windowed.py``.
"""

import sys

from windowed import serve


def main() -> None:
    from faster_whisper import WhisperModel

    model = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", cpu_threads=int(sys.argv[2]))

    def recognise(path: str, lang: str) -> str:
        segments, _ = model.transcribe(path, language=lang)
        return " ".join(segment.text.strip() for segment in segments)

    serve(recognise, live=sys.argv[3] == "live")


if __name__ == "__main__":
    main()

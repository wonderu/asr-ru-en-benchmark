"""Worker loop for engines that cannot stream: one ``LANG PATH`` per stdin line.

``live`` costs what windowed dictation costs: once per second of speech the whole phrase so far is
recognised again, and once more when speech ends. The text is the last pass.

Same protocol as ``tinyasr_worker.c``: ``ready``, then per file ``{"text": ...}`` and
``{"done": seconds}``.
"""

import json
import sys
import tempfile
import time
import wave
from collections.abc import Callable, Iterator
from contextlib import contextmanager


@contextmanager
def beginnings(path: str) -> Iterator[Iterator[str]]:
    """The phrase cut off after 1 s, 2 s, ... as WAV files."""
    with wave.open(path) as source, tempfile.NamedTemporaryFile(suffix=".wav") as part:
        frames, rate = source.readframes(source.getnframes()), source.getframerate()

        def cuts() -> Iterator[str]:
            for end in range(rate * 2, len(frames), rate * 2):
                with wave.open(part.name, "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(rate)
                    out.writeframes(frames[:end])
                yield part.name

        yield cuts()


def serve(recognise: Callable[[str, str], str], *, live: bool) -> None:
    def run(path: str, lang: str) -> tuple[str, float]:
        if live:
            with beginnings(path) as parts:
                for part in parts:
                    recognise(part, lang)
        started = time.monotonic()
        return recognise(path, lang), time.monotonic() - started

    serve_timed(run)


def serve_timed(run: Callable[[str, str], tuple[str, float]]) -> None:
    """``run`` gives the text and the seconds spent after the end of speech."""
    print("ready", flush=True)
    for line in sys.stdin:
        lang, path = line.strip().split(" ", 1)
        text, done = run(path, lang)
        print(json.dumps({"text": text}, ensure_ascii=False))
        print(json.dumps({"done": round(done, 4)}), flush=True)

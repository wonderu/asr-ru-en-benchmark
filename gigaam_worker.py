"""GigaAM worker of the benchmark; the loop is in ``windowed.py``.

    python gigaam_worker.py MODEL THREADS file|live|160|320|640|ru-en

A number is the model's own streaming mode with that many milliseconds of future context: the phrase
arrives in packets of 0.1 s and nothing is recognised twice.

It reads the ``e2e`` head (punctuation, Latin letters). GigaAM-v4 takes no language. GigaAM Multilingual
finds it itself, except in ``ru-en``: there it is told that the speech is Russian and English.
"""

import sys
import time
from typing import Any

from windowed import serve, serve_timed

PACKET = 1600


def text_of(result: Any) -> str:
    if isinstance(result, dict):
        result = result.get("e2e") or result.get("raw")
    return result if isinstance(result, str) else str(getattr(result, "text", ""))


def main() -> None:
    import gigaam
    import torch

    torch.set_num_threads(int(sys.argv[2]))
    if sys.argv[3].isdigit():
        stream = gigaam.load_model(sys.argv[1], streaming=True, future_context_ms=int(sys.argv[3]))

        def run(path: str, lang: str) -> tuple[str, float]:
            stream.reset_state()
            packets = gigaam.load_audio(path).split(PACKET)
            text = "".join(text_of(stream.transcribe_partial(packet)) for packet in packets[:-1])
            started = time.monotonic()
            text += text_of(stream.transcribe_partial(packets[-1])) + text_of(stream.flush())
            return text, time.monotonic() - started

        return serve_timed(run)
    model = gigaam.load_model(sys.argv[1])
    options = {"language": "ru-en"} if sys.argv[3] == "ru-en" else {}
    serve(lambda path, lang: text_of(model.transcribe(path, **options)), live=sys.argv[3] == "live")


if __name__ == "__main__":
    main()

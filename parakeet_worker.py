"""Parakeet worker of the benchmark; the loop is in ``windowed.py``.

    python parakeet_worker.py MODEL.nemo THREADS file|live

NeMo exactly as in the model card: ``ASRModel`` and ``transcribe()`` with default decoding. Parakeet v3
finds the language itself and takes none, so the language is ignored. ``checks/`` compares this worker
with an independent ONNX implementation and with NVIDIA's published numbers.
"""

import logging
import sys


def main() -> None:
    import nemo.collections.asr as nemo_asr
    import torch

    from windowed import serve

    torch.set_num_threads(int(sys.argv[2]))
    model = nemo_asr.models.ASRModel.restore_from(sys.argv[1], map_location="cpu")
    model.eval()
    logging.disable(logging.WARNING)

    def recognise(path: str, lang: str) -> str:
        return str(model.transcribe([path], batch_size=1, verbose=False)[0].text)

    serve(recognise, live=sys.argv[3] == "live")


if __name__ == "__main__":
    main()

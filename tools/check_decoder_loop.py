"""Compares the decoder of make_decoder_loop.py with homr's own, step by step, on the staffs of recorded photos.

Run it after each update of onnxruntime, with a Python that has onnxruntime and NumPy:
    check_decoder_loop.py <folder with homr's models> <recordings> [<photo name>...]

The tokens must be the same. A staff takes about 5 s.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

VERSION = "617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx"
LOOP = Path(__file__).resolve().parent.parent / "models" / f"decoder_loop_{VERSION}"
NAMES = ["rhythms", "pitchs", "lifts", "articulations", "slurs"]
# The outputs of homr's decoder in the order of the loop's tokens: those of NAMES, then the position.
SCORES = [0, 1, 2, 4, 5, 3]
STEPS, LAYERS, END = 608, 8, 2


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def step_by_step(decoder: ort.InferenceSession, context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cache = [np.zeros((1, 8, 0, 64), np.float32)] * (4 * LAYERS)
    last, tokens, coordinates = [1, 0, 0, 0, 0], [], []
    for step in range(STEPS):
        feeds = {name: np.array([[value]], np.int64) for name, value in zip(NAMES, last)}
        feeds |= {f"cache_in{i}": values for i, values in enumerate(cache)}
        feeds |= {"context": context if step == 0 else context[:, :1], "cache_len": np.array([step])}
        outputs = decoder.run(None, feeds)
        cache = outputs[7:]
        tokens.append([int(outputs[i][0, -1].argmax()) for i in SCORES])
        coordinates.append(outputs[6].reshape(2))
        if tokens[-1][0] == END:
            break
        last = tokens[-1][:5]
    return np.array(tokens), np.array(coordinates)


def main() -> None:
    models, recordings, photos = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    encoder = session(models / f"encoder_pytorch_model_{VERSION}")
    old, new = session(models / f"decoder_pytorch_model_{VERSION}"), session(LOOP)
    staffs = other = 0
    for name in photos or sorted(folder.name for folder in recordings.iterdir()):
        arrays = np.load(recordings / name / "photo/1/staffImages.npz")
        # Each image is recorded more than once.
        images = {array.tobytes(): array for array in arrays.values() if array.shape == (256, 1280)}
        for number, image in enumerate(images.values(), 1):
            pixels = ((image / 255 - 0.7931) / 0.1738).astype(np.float32)[None, None]
            context = encoder.run(None, {"input": pixels})[0]
            tokens, coordinates = step_by_step(old, context)
            new_tokens, new_coordinates = new.run(None, {"context": context})
            staffs += 1
            if np.array_equal(tokens, new_tokens):
                apart = np.abs(coordinates - new_coordinates).max()
                print(f"{name}, staff {number}: the same {len(tokens)} steps, coordinates {apart:.5f} pixels apart")
            else:
                other += 1
                print(f"{name}, staff {number}: OTHER TOKENS")
    print(f"{staffs} staffs, {other} with other tokens")
    sys.exit(bool(other) or staffs == 0)


main()

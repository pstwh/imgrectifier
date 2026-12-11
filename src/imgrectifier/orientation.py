import numpy as np

from .imaging import model_input


def orientation_windows(height, width):
    windows = [(0, 0, height, width)]
    crop_h, crop_w = int(height * 0.6), int(width * 0.6)
    for y0 in (0, height - crop_h):
        for x0 in (0, width - crop_w):
            windows.append((y0, x0, crop_h, crop_w))
    return windows


def orientation_inputs(image, windows, size=448):
    if image.dtype not in (np.uint8, np.float32):
        image = image.astype(np.float32)
    image = np.ascontiguousarray(image)
    return np.stack([model_input(image, (x0, y0, x0 + w - 1, y0 + h - 1), size) for y0, x0, h, w in windows])


def orientation_batch(image, size=448):
    height, width = image.shape[:2]
    return orientation_inputs(image, orientation_windows(height, width), size=size)


def log_softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def decide(logits, min_confidence=0.0, flip_confidence=None):
    log_probs = log_softmax(logits.astype(np.float32)).sum(axis=0)
    best = int(log_probs.argmax())
    confidence = float(np.exp(log_probs[best] / len(logits)))
    required = flip_confidence if (best == 2 and flip_confidence is not None) else min_confidence
    return (best if confidence >= required else 0), confidence


def predict(runner, image, min_confidence=0.0, flip_confidence=None, fast_confidence=0.985):
    height, width = image.shape[:2]
    windows = orientation_windows(height, width)
    if runner.device == "cpu" and fast_confidence is not None and fast_confidence < 1.0:
        first_batch = orientation_inputs(image, windows[:1])
        first_logits = runner.run("orientation", first_batch)[0]
        first_turns, first_conf = decide(first_logits, min_confidence, flip_confidence)
        if first_conf >= fast_confidence:
            return first_turns, first_conf
        rest_logits = runner.run("orientation", orientation_inputs(image, windows[1:]))[0]
        logits = np.concatenate([first_logits, rest_logits], axis=0)
        return decide(logits, min_confidence, flip_confidence)
    logits = runner.run("orientation", orientation_inputs(image, windows))[0]
    return decide(logits, min_confidence, flip_confidence)

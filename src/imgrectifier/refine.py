import cv2
import numpy as np

PHOTO_SIZE = 640
VIEW_SIZE = 448


def extrapolate(flow, pad):
    left = flow[..., :1] + (flow[..., :1] - flow[..., 8:9]) / 8 * np.arange(pad, 0, -1, dtype=np.float32)
    right = flow[..., -1:] + (flow[..., -1:] - flow[..., -9:-8]) / 8 * np.arange(1, pad + 1, dtype=np.float32)
    flow = np.concatenate([left, flow, right], axis=-1)
    steps = np.arange(pad, 0, -1, dtype=np.float32)[:, None]
    top = flow[..., :1, :] + (flow[..., :1, :] - flow[..., 8:9, :]) / 8 * steps
    bottom = flow[..., -1:, :] + (flow[..., -1:, :] - flow[..., -9:-8, :]) / 8 * steps[::-1]
    return np.concatenate([top, flow, bottom], axis=-2)


def sample_channels(field, map_x, map_y, border):
    return np.stack([cv2.remap(np.ascontiguousarray(channel), map_x, map_y, cv2.INTER_LINEAR, borderMode=border) for channel in field])


def aligned_grid(size, source):
    axis = np.arange(size, dtype=np.float32) * np.float32((source - 1) / (size - 1))
    return np.meshgrid(axis, axis)


class MeshRefiner:
    def __init__(self, runner, config):
        self.runner = runner
        self.names = sorted(name for name in runner.files() if name.startswith("refiner"))
        self.margin = config.get("refine_margin", 0.12)
        self.iterations = config.get("refine_iterations", 3)

    @property
    def available(self):
        return bool(self.names)

    def step(self, photo, flow):
        size = flow.shape[-1]
        pad = int(round(self.margin * (size - 1)))
        padded = extrapolate(flow, pad)
        full = size + 2 * pad
        view_x, view_y = aligned_grid(VIEW_SIZE, full)
        view_flow = sample_channels(padded, view_x, view_y, cv2.BORDER_REPLICATE)
        rectified = cv2.remap(photo, view_flow[0] * (PHOTO_SIZE - 1), view_flow[1] * (PHOTO_SIZE - 1), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        feed = {"rectified": rectified.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255),
                "flow": view_flow[None].astype(np.float32)}
        outputs = self.runner.run_feeds([(name, feed) for name in self.names])
        identity_x, identity_y = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
        refined = []
        for output in outputs:
            residual = output[0][0]
            cells = residual.shape[-1]
            axis = (pad + np.arange(size, dtype=np.float32)) / np.float32(full - 1) * np.float32(cells - 1)
            crop_x, crop_y = np.meshgrid(axis, axis)
            residual = sample_channels(residual, crop_x, crop_y, cv2.BORDER_REPLICATE) * np.float32((full - 1) / (size - 1))
            map_x = (identity_x + residual[0] * (size - 1) + pad).astype(np.float32)
            map_y = (identity_y + residual[1] * (size - 1) + pad).astype(np.float32)
            refined.append(sample_channels(padded, map_x, map_y, cv2.BORDER_REPLICATE))
        return (sum(refined) / np.float32(len(refined))).astype(np.float32)

    def refine(self, image, flow, iterations=None):
        photo = cv2.resize(image, (PHOTO_SIZE, PHOTO_SIZE), interpolation=cv2.INTER_AREA)
        flow = np.ascontiguousarray(flow, dtype=np.float32)
        for _ in range(self.iterations if iterations is None else iterations):
            flow = self.step(photo, flow)
        return flow

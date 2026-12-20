from collections import deque
from dataclasses import dataclass


@dataclass
class Frame:
    time: float
    image: object
    landmarks: object
    mouth_shape: tuple[float, float] | None


class PhraseCapture:
    def __init__(self, pause=0.65, threshold=0.018):
        self.pause = pause
        self.threshold = threshold
        self.pre_roll = deque()
        self.frames = []
        self.last_shape = None
        self.last_motion = None
        self.motion_count = 0
        self.manual = False

    @property
    def active(self):
        return self.manual or bool(self.frames)

    def start_manual(self):
        self.finish()
        self.manual = True

    def finish(self):
        frames = self.frames
        self.frames = []
        self.pre_roll.clear()
        self.last_shape = self.last_motion = None
        self.motion_count = 0
        self.manual = False
        if len(frames) >= 5 and frames[-1].time - frames[0].time >= 0.25:
            return frames
        return None

    def update(self, frame, automatic):
        if self.manual:
            self.frames.append(frame)
        elif not automatic:
            return None
        else:
            shape = frame.mouth_shape
            if shape is not None and self.last_shape is not None:
                delta = max(abs(a - b) for a, b in zip(shape, self.last_shape))
                if delta >= self.threshold:
                    if self.last_motion is None or frame.time - self.last_motion > 0.25:
                        self.motion_count = 0
                    self.last_motion = frame.time
                    self.motion_count += 1
            self.last_shape = shape

            if self.frames:
                self.frames.append(frame)
                if frame.time - self.last_motion >= self.pause:
                    cutoff = self.last_motion + 0.16
                    self.frames = [sample for sample in self.frames if sample.time <= cutoff]
                    return self.finish()
            else:
                self.pre_roll.append(frame)
                while frame.time - self.pre_roll[0].time > 0.32:
                    self.pre_roll.popleft()
                if self.motion_count >= 3:
                    self.frames = list(self.pre_roll)
                    self.pre_roll.clear()
        if self.frames and frame.time - self.frames[0].time >= 7.0:
            return self.finish()
        return None


def resample_frames(frames, fps=25):
    """Choose the nearest captured frame at each model timestep."""
    start = frames[0].time
    count = round((frames[-1].time - start) * fps) + 1
    index = 0
    samples = []
    for step in range(count):
        target = start + step / fps
        while index + 1 < len(frames):
            midpoint = (frames[index].time + frames[index + 1].time) / 2
            if target < midpoint:
                break
            index += 1
        samples.append(frames[index])
    return samples

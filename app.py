"""Read English lip movements from a webcam or short video."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import sys
import textwrap
from time import perf_counter

from segments import PhraseCapture

WINDOW = "Vision to Chat"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    source.add_argument("--video", type=Path, help="Transcribe one saved clip, up to 15 seconds.")
    source.add_argument("--check", action="store_true", help="Load the tracker and checkpoint, then exit.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads (default: 4).")
    parser.add_argument("--manual", action="store_true", help="Start with automatic capture paused.")
    parser.add_argument("--pause", type=float, default=0.65, help="Quiet seconds to end an automatic phrase.")
    parser.add_argument("--motion", type=float, default=0.018, help="Mouth movement threshold. Lower is more sensitive.")
    args = parser.parse_args()
    if args.threads < 1 or not math.isfinite(args.pause) or not 0.25 <= args.pause <= 3:
        parser.error("--threads must be positive and --pause must be between 0.25 and 3.")
    if not math.isfinite(args.motion) or not 0 < args.motion <= 1:
        parser.error("--motion must be greater than 0 and at most 1.")
    return args


def limit_size(cv, image):
    height, width = image.shape[:2]
    if width <= 640:
        return image
    return cv.resize(image, (640, max(1, round(height * 640 / width))), interpolation=cv.INTER_AREA)


def transcribe_file(cv, path, tracker, reader):
    capture = cv.VideoCapture(str(path.resolve()))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video {path}.")
        fps = capture.get(cv.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Could not determine the clip's frame rate.")
        frames = []
        index = 0
        next_sample = 0.0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            timestamp = index / fps
            index += 1
            if timestamp >= 15:
                raise RuntimeError("Use a clip shorter than 15 seconds.")
            if timestamp >= next_sample:
                frames.append(tracker.track(limit_size(cv, image), timestamp))
                next_sample = (math.floor(timestamp * 25 + 1e-8) + 1) / 25
    finally:
        capture.release()
    if len(frames) < 5:
        raise RuntimeError("The video clip is too short.")
    transcript = reader.transcribe(frames)
    if not transcript:
        raise RuntimeError("No phrase recognized. Check that the face is visible throughout the clip.")
    print(transcript)


def draw_preview(cv, image, frame, captions, status, automatic):
    preview = cv.flip(image, 1)
    height, width = preview.shape[:2]
    if frame.landmarks is not None:
        x, y = frame.landmarks[-1]
        cv.circle(preview, (width - 1 - round(float(x)), round(float(y))), 4, (45, 210, 135), -1)
    if width < 640:
        preview = cv.resize(preview, (640, round(height * 640 / width)))
        height = preview.shape[0]
    panel = cv.copyMakeBorder(preview, 0, 147, 0, 0, cv.BORDER_CONSTANT, value=(22, 22, 22))
    color = (235, 235, 235)
    font = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(panel, status, (16, height + 24), font, 0.59, (125, 228, 169), 1, cv.LINE_AA)
    lines = textwrap.wrap("  ".join(captions), width=68)[-3:]
    for index, line in enumerate(lines):
        cv.putText(panel, line, (16, height + 50 + 22 * index), font, 0.53, color, 1, cv.LINE_AA)
    mode = "on" if automatic else "off"
    controls = f"SPACE Manual capture   A Auto ({mode})   C Clear   Q Quit"
    cv.putText(panel, controls, (16, height + 128), font, 0.5, color, 1, cv.LINE_AA)
    cv.imshow(WINDOW, panel)


def run_camera(cv, args, tracker, reader):
    capture = cv.VideoCapture(args.camera)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open webcam {args.camera}. Try --camera 1 or check camera permissions.")

    capture.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    capture.set(cv.CAP_PROP_FPS, 30)
    phrases = PhraseCapture(args.pause, args.motion)
    automatic = not args.manual
    captions = deque(maxlen=8)
    jobs = deque()
    status = ""
    executor = ThreadPoolExecutor(max_workers=1)

    def submit(frames):
        nonlocal status
        if frames is None:
            status = "Capture was too short"
        elif len(jobs) >= 2:
            status = "Still transcribing. Repeat that phrase."
        else:
            jobs.append(executor.submit(reader.transcribe, frames))
            status = ""

    try:
        cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)
        started = perf_counter()
        next_sample = 0.0
        frame = None
        while True:
            ok, image = capture.read()
            if not ok:
                raise RuntimeError("The webcam stopped sending frames.")
            image = limit_size(cv, image)
            elapsed = perf_counter() - started
            if elapsed >= next_sample or frame is None:
                frame = tracker.track(image, elapsed)
                next_sample = (math.floor(elapsed * 25) + 1) / 25
                completed = phrases.update(frame, automatic)
                if completed is not None:
                    submit(completed)

            while jobs and jobs[0].done():
                try:
                    text = jobs.popleft().result()
                except Exception as error:
                    print(f"Inference error: {error}", file=sys.stderr)
                    status = "Inference error. See the terminal."
                else:
                    if text:
                        captions.append(text)
                        print(text, flush=True)
                    else:
                        status = "No phrase recognized. Try again facing the webcam."

            if phrases.active:
                label = "Capturing phrase..."
            elif status:
                label = status
            elif jobs:
                label = "Transcribing..."
            elif frame.landmarks is None:
                label = "Look straight at the camera"
            else:
                label = "Ready" if automatic else "Press Space to start a phrase"

            draw_preview(cv, image, frame, captions, label, automatic)
            key = cv.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                if phrases.manual:
                    submit(phrases.finish())
                else:
                    phrases.start_manual()
                    status = ""
            elif key == ord("a"):
                phrases.finish()
                automatic = not automatic
                status = ""
            elif key == ord("c"):
                captions.clear()
                status = ""
    finally:
        capture.release()
        cv.destroyAllWindows()
        executor.shutdown(wait=True, cancel_futures=True)


def main():
    args = parse_args()
    print("Loading the pretrained model...", file=sys.stderr, flush=True)
    try:
        import cv2 as cv
        from lip_reader import FaceTracker, LipReader, check_assets
    except ImportError as error:
        sys.exit(f"Could not import an app dependency. Follow README.md to install it. ({error})")

    tracker = None
    try:
        check_assets()
        reader = LipReader(args.device, args.threads)
        tracker = FaceTracker()
        print(f"Model ready on {reader.device}.", file=sys.stderr, flush=True)
        if args.video:
            transcribe_file(cv, args.video, tracker, reader)
        elif not args.check:
            run_camera(cv, args, tracker, reader)
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError, RuntimeError, ValueError, cv.error) as error:
        sys.exit(str(error))
    finally:
        if tracker is not None:
            tracker.close()


if __name__ == "__main__":
    main()

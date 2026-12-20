"""Local MediaPipe tracking and Auto-AVSR inference."""

from argparse import Namespace
import sys

import cv2
import mediapipe as mp
import numpy as np
import torch

from segments import Frame, resample_frames
from setup_models import CHECKPOINT, CHECKPOINT_SIZE, FACE_MODEL, FACE_MODEL_SIZE, SOURCE


def check_assets():
    if (
        not (SOURCE / "lightning.py").is_file()
        or not FACE_MODEL.is_file()
        or FACE_MODEL.stat().st_size != FACE_MODEL_SIZE
        or not CHECKPOINT.is_file()
        or CHECKPOINT.stat().st_size != CHECKPOINT_SIZE
    ):
        raise RuntimeError("Model files are missing. Run python setup_models.py first.")


class FaceTracker:
    def __init__(self):
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.tracker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.last_ms = -1

    def close(self):
        self.tracker.close()

    def track(self, bgr, timestamp):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        millis = max(self.last_ms + 1, round(timestamp * 1000))
        self.last_ms = millis
        faces = self.tracker.detect_for_video(image, millis).face_landmarks
        if not faces:
            return Frame(timestamp, rgb, None, None)

        height, width = rgb.shape[:2]
        points = np.array([(p.x * width, p.y * height) for p in faces[0]], dtype=np.float32)
        right_eye = points[[33, 133, 159, 145]].mean(axis=0)
        left_eye = points[[362, 263, 386, 374]].mean(axis=0)
        eye_distance = float(np.linalg.norm(left_eye - right_eye))
        if eye_distance < 12:
            return Frame(timestamp, rgb, None, None)

        mouth_center = points[[61, 291, 0, 17]].mean(axis=0)
        landmarks = np.stack([right_eye, left_eye, points[1], mouth_center])
        aperture = float(np.linalg.norm(points[13] - points[14])) / eye_distance
        mouth_width = float(np.linalg.norm(points[61] - points[291])) / eye_distance
        return Frame(timestamp, rgb, landmarks, (aperture, mouth_width))


class LipReader:
    def __init__(self, device, threads):
        sys.path.insert(0, str(SOURCE))
        from datamodule.transforms import VideoTransform
        from lightning import ModelModule, get_beam_search_decoder
        from preparation.detectors.mediapipe.video_process import VideoProcess

        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch installation. Use --device cpu.")
        torch.set_num_threads(threads)
        self.process_video = VideoProcess(convert_gray=False)
        self.transform = VideoTransform(subset="test")
        module = ModelModule(Namespace(modality="video"))
        weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        module.model.load_state_dict(weights)
        del weights
        self.model = module.model.eval().to(self.device)
        self.text = module.text_transform
        self.decoder = get_beam_search_decoder(self.model, module.token_list, beam_size=10)

    @torch.inference_mode()
    def transcribe(self, captured):
        frames = resample_frames(captured)
        landmarks = [frame.landmarks for frame in frames]
        if sum(points is not None for points in landmarks) < max(4, len(frames) // 2):
            return ""
        try:
            video = self.process_video([frame.image for frame in frames], landmarks)
        except (OverflowError, ValueError):
            # Poorly aligned faces can produce mouth crops outside the model's field of view.
            return ""
        sample = self.transform(torch.from_numpy(video).permute(0, 3, 1, 2))
        features = self.model.frontend(sample.unsqueeze(0).to(self.device))
        features, _ = self.model.encoder(self.model.proj_encoder(features), None)
        hypotheses = self.decoder(features.squeeze(0))
        if not hypotheses:
            return ""
        tokens = hypotheses[0].yseq[1:].cpu()
        return self.text.post_process(tokens).replace("<eos>", "").strip()

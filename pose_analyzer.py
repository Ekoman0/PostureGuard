"""
PostureGuard - Pose Analyzer (MediaPipe Tasks API 0.10+)
MediaPipe Pose Landmarker kullanarak iskelet tespiti ve trigonometrik açı hesaplamaları.
"""
import math
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components.containers import landmark as mp_landmark

# Landmark indeksleri (MediaPipe Pose)
IDX = {
    "nose":           0,
    "left_eye":       1,
    "right_eye":      2,
    "left_ear":       7,
    "right_ear":      8,
    "left_shoulder":  11,
    "right_shoulder": 12,
    "left_elbow":     13,
    "right_elbow":    14,
    "left_wrist":     15,
    "right_wrist":    16,
    "left_hip":       23,
    "right_hip":      24,
    "left_knee":      25,
    "right_knee":     26,
}

# Skeleton bağlantıları (görselleştirme için)
CONNECTIONS = [
    ("left_ear", "left_shoulder"),
    ("right_ear", "right_shoulder"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_elbow"),
    ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"),
    ("right_hip", "right_knee"),
]


@dataclass
class PostureMetrics:
    """Tek bir karedeki duruş ölçümleri."""
    neck_angle: float               # Öne başlık açısı (°) – dikeye göre kulak-omuz
    trunk_angle: float              # Gövde açısı (°) – kulak–omuz–kalça
    shoulder_asymmetry: float       # Normalize omuz Y farkı
    visibility_score: float         # Anahtar landmark görünürlük ortalaması

    left_ear: Optional[Tuple[float, float]] = None
    right_ear: Optional[Tuple[float, float]] = None
    left_shoulder: Optional[Tuple[float, float]] = None
    right_shoulder: Optional[Tuple[float, float]] = None
    left_hip: Optional[Tuple[float, float]] = None
    right_hip: Optional[Tuple[float, float]] = None
    nose: Optional[Tuple[float, float]] = None
    all_landmarks: Optional[list] = None   # ham normalize landmark listesi


# ── Trigonometri yardımcıları ─────────────────────────────────────────

def _angle_3points(a, b, c) -> float:
    """B noktasındaki açıyı hesapla (BA ve BC vektörleri arasında)."""
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
    return math.degrees(math.acos(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)))


def _angle_to_vertical(top, bottom) -> float:
    """top→bottom vektörünün dikey eksene açısını hesapla."""
    vec = np.array(top, float) - np.array(bottom, float)
    vert = np.array([0.0, -1.0])   # görüntü koord: yukarı = -Y
    denom = np.linalg.norm(vec) + 1e-8
    return math.degrees(math.acos(np.clip(np.dot(vec, vert) / denom, -1.0, 1.0)))


# ── Ana sınıf ────────────────────────────────────────────────────────

class PoseAnalyzer:
    """MediaPipe Tasks PoseLandmarker wrapper."""

    # Model dosyasını internetten indirmeden doğrudan pip ile gelen modeli kullan
    _MODEL_PATH_CANDIDATES = [
        r"C:\Users\Ekoman\AppData\Local\Programs\Python\Python312\Lib\site-packages\mediapipe\modules\pose_landmark\pose_landmark_full.tflite",
    ]
    _DOWNLOAD_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

    def __init__(self):
        model_path = self._get_model()
        base_opts = mp_python.BaseOptions(model_asset_path=model_path)
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
        self._frame_ts   = 0
        self._last_result = None

    # ── Public API ────────────────────────────────────────────────────

    def analyze_frame(self, frame: np.ndarray) -> Optional[PostureMetrics]:
        """BGR frame → PostureMetrics | None."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts += 33   # ~30fps timestamp
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts)
        self._last_result = result

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None

        lms = result.pose_landmarks[0]   # ilk kişi
        world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None

        def xy(name) -> Tuple[float, float]:
            lm = lms[IDX[name]]
            return (lm.x, lm.y)

        def vis(name) -> float:
            lm = lms[IDX[name]]
            return getattr(lm, "visibility", 1.0)

        l_ear = xy("left_ear");    r_ear = xy("right_ear")
        l_sh  = xy("left_shoulder"); r_sh = xy("right_shoulder")
        l_hip = xy("left_hip");    r_hip = xy("right_hip")
        nose  = xy("nose")

        mid_ear = ((l_ear[0]+r_ear[0])/2, (l_ear[1]+r_ear[1])/2)
        mid_sh  = ((l_sh[0]+r_sh[0])/2,   (l_sh[1]+r_sh[1])/2)
        mid_hip = ((l_hip[0]+r_hip[0])/2, (l_hip[1]+r_hip[1])/2)

        neck_angle         = _angle_to_vertical(mid_ear, mid_sh)
        trunk_angle        = _angle_3points(mid_ear, mid_sh, mid_hip)
        shoulder_asymmetry = abs(l_sh[1] - r_sh[1])

        key_vis = [vis("left_ear"), vis("right_ear"),
                   vis("left_shoulder"), vis("right_shoulder"),
                   vis("left_hip"), vis("right_hip")]
        visibility_score = sum(key_vis) / len(key_vis)

        return PostureMetrics(
            neck_angle=neck_angle,
            trunk_angle=trunk_angle,
            shoulder_asymmetry=shoulder_asymmetry,
            visibility_score=visibility_score,
            left_ear=l_ear, right_ear=r_ear,
            left_shoulder=l_sh, right_shoulder=r_sh,
            left_hip=l_hip, right_hip=r_hip,
            nose=nose,
            all_landmarks=lms,
        )

    def draw_landmarks(self, frame: np.ndarray) -> np.ndarray:
        """İskelet bağlantılarını frame üzerine çizer."""
        if not self._last_result or not self._last_result.pose_landmarks:
            return frame
        h, w = frame.shape[:2]
        lms = self._last_result.pose_landmarks[0]

        # Bağlantılar
        for (a, b) in CONNECTIONS:
            pa = lms[IDX[a]];  pb = lms[IDX[b]]
            x1, y1 = int(pa.x * w), int(pa.y * h)
            x2, y2 = int(pb.x * w), int(pb.y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (120, 120, 220), 2, cv2.LINE_AA)

        # Landmark noktaları
        key_ids = list(IDX.values())
        for i, lm in enumerate(lms):
            if i not in key_ids:
                continue
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (220, 220, 255), -1)
            cv2.circle(frame, (cx, cy), 5, (80, 80, 200), 1)

        return frame

    def release(self):
        self._landmarker.close()

    # ── Model yükleme ─────────────────────────────────────────────────

    @classmethod
    def _get_model(cls) -> str:
        import os, urllib.request, pathlib
        local = pathlib.Path.home() / ".posture_guard_model.task"
        if local.exists():
            return str(local)
        print("[PoseAnalyzer] Model indiriliyor (~30 MB)…")
        urllib.request.urlretrieve(cls._DOWNLOAD_URL, local)
        print("[PoseAnalyzer] Model indirildi:", local)
        return str(local)

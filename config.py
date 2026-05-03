"""
PostureGuard - Configuration Management
Kullanıcı tercihlerini ve eşik değerlerini yönetir.
"""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

CONFIG_PATH = Path.home() / ".posture_guard_config.json"


@dataclass
class PostureConfig:
    # ── Açı eşik değerleri ──────────────────────────────────────────
    neck_angle_warning: float = 15.0        # Boyun açısı uyarı eşiği (°)
    neck_angle_bad: float = 25.0            # Boyun açısı bozuk eşiği (°)
    trunk_angle_warning: float = 160.0      # Gövde açısı uyarı eşiği (°), altı = kötü
    trunk_angle_bad: float = 145.0          # Gövde açısı bozuk eşiği (°)
    shoulder_asymmetry_warning: float = 0.04  # Omuz asimetrisi uyarı (normalize)
    shoulder_asymmetry_bad: float = 0.07      # Omuz asimetrisi bozuk (normalize)

    # ── Uyarı ayarları ──────────────────────────────────────────────
    alert_duration_seconds: int = 600       # Kaç saniye sonra uyarı (10 dk)
    break_reminder_minutes: int = 50        # Mola hatırlatıcı (dakika)

    # ── Uygulama ayarları ───────────────────────────────────────────
    camera_index: int = 0
    sound_enabled: bool = True
    notification_enabled: bool = True
    show_landmarks: bool = True
    show_angles: bool = True
    language: str = "tr"

    # ── Kalibrasyon ─────────────────────────────────────────────────
    calibrated: bool = False
    calibration_neck_offset: float = 0.0
    calibration_trunk_offset: float = 0.0

    def save(self):
        try:
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[Config] Kayıt hatası: {e}")

    @classmethod
    def load(cls) -> 'PostureConfig':
        if CONFIG_PATH.exists():
            try:
                with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
                return cls(**valid)
            except Exception as e:
                print(f"[Config] Yükleme hatası: {e}")
        return cls()

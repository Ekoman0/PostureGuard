"""
PostureGuard - Alert System
Windows bildirimleri, sesli uyarılar ve görsel flash overlay yönetimi.
"""
import threading
import time
from config import PostureConfig

try:
    from plyer import notification as _plyer_notify
    PLYER_OK = True
except ImportError:
    PLYER_OK = False

try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    PYGAME_OK = True
except Exception:
    PYGAME_OK = False

try:
    import winsound
    WINSOUND_OK = True
except ImportError:
    WINSOUND_OK = False


class AlertSystem:
    """Posture uyarılarını ve mola hatırlatmalarını yönetir."""

    def __init__(self, config: PostureConfig):
        self.config = config
        self._sound = None
        self._build_sound()

    # ── Public ────────────────────────────────────────────────────────

    def trigger_bad_posture(self, minutes: float):
        """Kötü duruş uyarısı tetikler (async)."""
        threading.Thread(
            target=self._send_posture_alert,
            args=(minutes,),
            daemon=True
        ).start()

    def trigger_break_reminder(self):
        """Mola hatırlatıcı gönderir (async)."""
        threading.Thread(
            target=self._send_break_alert,
            daemon=True
        ).start()

    def play_beep(self):
        """Anlık bip sesi."""
        threading.Thread(target=self._beep, daemon=True).start()

    # ── Internal ──────────────────────────────────────────────────────

    def _build_sound(self):
        if not PYGAME_OK:
            return
        try:
            import numpy as np
            sr, dur, freq = 44100, 0.6, 880
            t    = np.linspace(0, dur, int(sr * dur), False)
            fade = np.linspace(1, 0, int(sr * dur))          # fade-out
            wave = (np.sin(2 * 3.14159 * freq * t) * fade * 28000).astype(np.int16)
            stereo = np.column_stack([wave, wave])
            self._sound = pygame.sndarray.make_sound(stereo)
        except Exception:
            self._sound = None

    def _beep(self):
        if not self.config.sound_enabled:
            return
        try:
            if PYGAME_OK and self._sound:
                self._sound.play()
                return
        except Exception:
            pass
        try:
            if WINSOUND_OK:
                import winsound
                winsound.Beep(880, 500)
        except Exception:
            pass

    def _send_posture_alert(self, minutes: float):
        self._beep()
        time.sleep(0.1)
        self._beep()
        if self.config.notification_enabled:
            msg = (
                f"⚠️ {minutes:.0f} dakikadır bozuk duruş tespit edildi!\n"
                "• Sırtını düzelt ve omuzları geri çek\n"
                "• Ekranı göz hizasına getir\n"
                "• Çeneyi içeri çek, boynu uzat"
            )
            self._notify("🧍 Duruş Uyarısı – PostureGuard", msg, timeout=10)

    def _send_break_alert(self):
        self._beep()
        if self.config.notification_enabled:
            msg = (
                f"☕ {self.config.break_reminder_minutes} dakika çalıştın.\n"
                "Ayağa kalk, biraz yürü ve göz egzersizi yap (20-20-20 kuralı)."
            )
            self._notify("🏃 Mola Zamanı! – PostureGuard", msg, timeout=12)

    def _notify(self, title: str, msg: str, timeout: int = 8):
        try:
            if PLYER_OK:
                _plyer_notify.notify(
                    title=title,
                    message=msg,
                    app_name="PostureGuard",
                    timeout=timeout,
                )
        except Exception:
            pass

"""
PostureGuard - Posture Tracker
Duruş durumunu zaman içinde takip eder, uyarı zamanlamasını yönetir.
"""
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from pose_analyzer import PostureMetrics
from config import PostureConfig


class PostureState(Enum):
    GOOD         = "good"
    WARNING      = "warning"
    BAD          = "bad"
    NO_DETECTION = "no_detection"


@dataclass
class PostureRecord:
    timestamp: float
    state: PostureState
    neck_angle: float
    trunk_angle: float
    shoulder_asymmetry: float


@dataclass
class AlertEvent:
    timestamp: float
    duration: float          # Alert tetiklendiğinde geçen kötü duruş süresi
    avg_neck_angle: float
    avg_trunk_angle: float


class PostureTracker:
    """Duruş geçmişini tutar, uyarı mantığını yönetir."""

    def __init__(self, config: PostureConfig):
        self.config = config

        self.current_state = PostureState.NO_DETECTION
        self.posture_score  = 100.0

        # Kötü duruş zamanlayıcı
        self._bad_start: Optional[float] = None
        self.bad_duration   = 0.0          # anlık birikim (saniye)
        self._last_alert_time: Optional[float] = None

        # Oturum istatistikleri
        self.session_start  = time.time()
        self.good_time      = 0.0
        self.warning_time   = 0.0
        self.bad_time       = 0.0
        self._last_update   = time.time()

        # Geçmiş & uyarılar
        self.records: deque = deque(maxlen=7200)   # ~2 saat @ ~1fps
        self.alerts: List[AlertEvent] = []
        self.score_history: deque = deque(maxlen=600)

        # Mola hatırlatıcı
        self._last_break_reminder = time.time()
        self.break_due = False

        # Alert flag (UI tarafından tüketilir)
        self.alert_pending = False

    # ── Public API ─────────────────────────────────────────────────────

    def update(self, metrics: Optional[PostureMetrics]) -> tuple:
        """
        Yeni metriklerle durumu günceller.
        Returns: (PostureState, alert_triggered: bool, break_due: bool)
        """
        now = time.time()
        dt  = now - self._last_update
        self._last_update = now

        # Tespit yok veya görünürlük düşükse
        if metrics is None or metrics.visibility_score < 0.35:
            self.current_state = PostureState.NO_DETECTION
            self._bad_start = None
            self.bad_duration = 0.0
            return PostureState.NO_DETECTION, False, False

        state = self._classify(metrics)
        self.current_state = state

        # Zaman biriktiricileri
        if state == PostureState.GOOD:
            self.good_time += dt
        elif state == PostureState.WARNING:
            self.warning_time += dt
        elif state == PostureState.BAD:
            self.bad_time += dt

        # Kötü duruş sayacı
        alert_triggered = False
        if state in (PostureState.BAD, PostureState.WARNING):
            if self._bad_start is None:
                self._bad_start = now
            self.bad_duration = now - self._bad_start

            cooldown = 300  # aynı uyarı min. 5 dk arayla
            alert_ready = (
                self._last_alert_time is None
                or now - self._last_alert_time > cooldown
            )
            if self.bad_duration >= self.config.alert_duration_seconds and alert_ready:
                alert_triggered = True
                self.alert_pending = True
                self._last_alert_time = now
                recent = [r for r in self.records
                          if now - r.timestamp <= self.config.alert_duration_seconds]
                avg_neck  = (sum(r.neck_angle  for r in recent) / max(len(recent), 1))
                avg_trunk = (sum(r.trunk_angle for r in recent) / max(len(recent), 1))
                self.alerts.append(AlertEvent(now, self.bad_duration, avg_neck, avg_trunk))
        else:
            self._bad_start   = None
            self.bad_duration = 0.0

        # Skor güncelle
        self._update_score(state)

        # Kayıt ekle
        self.records.append(PostureRecord(
            timestamp=now, state=state,
            neck_angle=metrics.neck_angle,
            trunk_angle=metrics.trunk_angle,
            shoulder_asymmetry=metrics.shoulder_asymmetry,
        ))

        # Mola hatırlatıcı
        break_due = False
        elapsed_since_break = now - self._last_break_reminder
        if elapsed_since_break >= self.config.break_reminder_minutes * 60:
            self.break_due = True
            break_due = True
            self._last_break_reminder = now

        return state, alert_triggered, break_due

    def acknowledge_break(self):
        self.break_due = False
        self._last_break_reminder = time.time()

    def get_stats(self) -> dict:
        total = max(self.good_time + self.warning_time + self.bad_time, 1.0)
        session_elapsed = time.time() - self.session_start
        return {
            "session_duration":   session_elapsed,
            "good_pct":           self.good_time    / total * 100,
            "warning_pct":        self.warning_time / total * 100,
            "bad_pct":            self.bad_time     / total * 100,
            "total_alerts":       len(self.alerts),
            "current_score":      self.posture_score,
            "bad_duration":       self.bad_duration,
        }

    def reset_session(self):
        self.session_start  = time.time()
        self.good_time      = 0.0
        self.warning_time   = 0.0
        self.bad_time       = 0.0
        self.bad_duration   = 0.0
        self._bad_start     = None
        self._last_alert_time = None
        self.posture_score  = 100.0
        self.alert_pending  = False
        self.break_due      = False
        self._last_break_reminder = time.time()
        self.records.clear()
        self.alerts.clear()
        self.score_history.clear()

    def calibrate(self, metrics: PostureMetrics):
        """Mevcut pozisyonu 'iyi duruş' referansı olarak ayarla."""
        self.config.calibrated = True
        self.config.calibration_neck_offset  = metrics.neck_angle
        self.config.calibration_trunk_offset = metrics.trunk_angle - 180.0
        self.config.save()

    # ── Internal ───────────────────────────────────────────────────────

    def _classify(self, metrics: PostureMetrics) -> PostureState:
        neck  = metrics.neck_angle
        trunk = metrics.trunk_angle
        asym  = metrics.shoulder_asymmetry

        # Kalibrasyon offsetlerini uygula
        if self.config.calibrated:
            neck  = max(0.0, neck  - self.config.calibration_neck_offset)
            trunk = trunk - self.config.calibration_trunk_offset

        is_bad = (
            neck  > self.config.neck_angle_bad
            or trunk < self.config.trunk_angle_bad
            or asym  > self.config.shoulder_asymmetry_bad
        )
        is_warn = (
            neck  > self.config.neck_angle_warning
            or trunk < self.config.trunk_angle_warning
            or asym  > self.config.shoulder_asymmetry_warning
        )

        if is_bad:
            return PostureState.BAD
        if is_warn:
            return PostureState.WARNING
        return PostureState.GOOD

    def _update_score(self, state: PostureState):
        targets = {
            PostureState.GOOD:    100.0,
            PostureState.WARNING:  62.0,
            PostureState.BAD:      20.0,
        }
        target = targets.get(state, 70.0)
        # Üstel yumuşatma
        self.posture_score += (target - self.posture_score) * 0.04
        self.posture_score  = max(0.0, min(100.0, self.posture_score))
        self.score_history.append((time.time(), self.posture_score))

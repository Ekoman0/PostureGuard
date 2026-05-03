"""
PostureGuard – Ana Giriş Noktası
Kamera thread'i + CustomTkinter GUI entegrasyonu.
"""
import sys
import time
import queue
import threading
import cv2
import numpy as np

from config import PostureConfig
from pose_analyzer import PoseAnalyzer
from posture_tracker import PostureTracker, PostureState
from alert_system import AlertSystem
from ui_overlay import render_overlay
from dashboard import PostureDashboard


class CameraWorker:
    """
    Ayrı thread'de çalışır:
    - Kameradan frame okur
    - Pose analizi yapar
    - Duruşu günceller
    - GUI queue'larına veri gönderir
    """

    def __init__(self, frame_q: queue.Queue, cmd_q: queue.Queue, config: PostureConfig):
        self.frame_q = frame_q
        self.cmd_q   = cmd_q
        self.config  = config

        self.analyzer = PoseAnalyzer()
        self.tracker  = PostureTracker(config)
        self.alerts   = AlertSystem(config)

        self._running   = False
        self._paused    = False
        self._calibrate_next = False
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None

        self._stats_tick   = 0   # istatistik gönderme sayacı
        self._chart_tick   = 0   # grafik gönderme sayacı

    def start(self):
        if self._running:
            return
        self._cap = cv2.VideoCapture(self.config.camera_index, cv2.CAP_DSHOW)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        self._cap.set(cv2.CAP_PROP_FPS,           30)
        self._running = True
        self._paused  = False
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def shutdown(self):
        self._running = False
        if self._cap:
            self._cap.release()
        self.analyzer.release()

    def request_calibrate(self):
        self._calibrate_next = True

    def reset_session(self):
        self.tracker.reset_session()

    # ── İç döngü ───────────────────────────────────────────────────────

    def _loop(self):
        while self._running:
            # Komut kuyruğu işle
            self._process_commands()

            if self._paused or not self._cap or not self._cap.isOpened():
                time.sleep(0.05)
                continue

            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            # Yatay çevir (ayna)
            frame = cv2.flip(frame, 1)

            # Pose analiz
            metrics = self.analyzer.analyze_frame(frame)

            # Kalibrasyon
            if self._calibrate_next and metrics:
                self.tracker.calibrate(metrics)
                self._calibrate_next = False

            # Tracker güncelle
            state, alert_triggered, break_due = self.tracker.update(metrics)
            score    = self.tracker.posture_score
            bad_dur  = self.tracker.bad_duration

            # Uyarılar
            if alert_triggered:
                mins = bad_dur / 60
                self.alerts.trigger_bad_posture(mins)
                self._send({"kind": "alert", "minutes": mins})

            if break_due:
                self.alerts.trigger_break_reminder()

            # İskelet overlay çiz (varsa)
            if metrics and self.config.show_landmarks:
                self.analyzer.draw_landmarks(frame)

            # UI overlay
            frame = render_overlay(frame, metrics, state, score, bad_dur, self.config)

            # BGR → RGB, GUI'ye gönder
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            payload = {
                "kind":         "frame",
                "image":        rgb,
                "metrics":      metrics,
                "state":        state,
                "score":        score,
                "bad_duration": bad_dur,
            }
            self._send(payload)

            # Periyodik istatistik
            self._stats_tick += 1
            if self._stats_tick >= 30:   # ~1 sn
                self._send({"kind": "stats", **self.tracker.get_stats()})
                self._stats_tick = 0

            self._chart_tick += 1
            if self._chart_tick >= 90:   # ~3 sn
                scores = list(self.tracker.score_history)
                self._send({"kind": "score_history", "scores": scores})
                self._chart_tick = 0

    def _send(self, data):
        """Non-blocking put; kuyruğun dolmasını önle."""
        try:
            self.frame_q.put_nowait(data)
        except queue.Full:
            pass

    def _process_commands(self):
        while True:
            try:
                cmd = self.cmd_q.get_nowait()
                if cmd == "start":
                    if self._paused:
                        self._paused = False
                    elif not self._running:
                        self.start()
                elif cmd == "stop":
                    self._paused = True
                elif cmd == "calibrate":
                    self._calibrate_next = True
                elif cmd == "reset":
                    self.tracker.reset_session()
            except queue.Empty:
                break


def main():
    config = PostureConfig.load()

    frame_q: queue.Queue = queue.Queue(maxsize=4)
    cmd_q:   queue.Queue = queue.Queue(maxsize=16)

    worker = CameraWorker(frame_q, cmd_q, config)
    worker.start()

    app = PostureDashboard(frame_q, cmd_q, config)

    def on_close():
        worker.shutdown()
        config.save()
        app.destroy()

    app.protocol("WM_DELETE_WINDOW", on_close)
    app.mainloop()


if __name__ == "__main__":
    main()

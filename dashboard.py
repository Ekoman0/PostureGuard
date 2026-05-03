"""
PostureGuard - Main Dashboard (CustomTkinter)
Premium dark-mode GUI: canlı kamera, istatistikler, ayarlar.
"""
import time
import queue
import threading
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

from config import PostureConfig
from posture_tracker import PostureState

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Renk paleti ──────────────────────────────────────────────────────────
BG       = "#0D1117"
SURFACE  = "#161B22"
SURFACE2 = "#1C2230"
ACCENT   = "#7C5CFC"
ACCENT2  = "#00D4FF"
GREEN    = "#3DDC84"
ORANGE   = "#F0A500"
RED      = "#E84040"
TEXT     = "#E6EDF3"
DIMTEXT  = "#8B949E"
BORDER   = "#30363D"


class StatCard(ctk.CTkFrame):
    def __init__(self, parent, title, value="--", unit="", color=TEXT, **kw):
        super().__init__(parent, fg_color=SURFACE2, corner_radius=12,
                         border_width=1, border_color=BORDER, **kw)
        ctk.CTkLabel(self, text=title, font=("Inter", 11), text_color=DIMTEXT).pack(pady=(10, 0))
        self._val_lbl = ctk.CTkLabel(self, text=value, font=("Inter", 26, "bold"),
                                      text_color=color)
        self._val_lbl.pack()
        ctk.CTkLabel(self, text=unit, font=("Inter", 10), text_color=DIMTEXT).pack(pady=(0, 10))

    def update(self, value: str, color: str = TEXT):
        self._val_lbl.configure(text=value, text_color=color)


class PostureDashboard(ctk.CTk):
    def __init__(self, frame_queue: queue.Queue, cmd_queue: queue.Queue, config: PostureConfig):
        super().__init__()
        self.frame_queue = frame_queue
        self.cmd_queue   = cmd_queue
        self.config      = config

        self.title("PostureGuard – Ergonomi Asistanı")
        self.geometry("1280x780")
        self.minsize(1100, 680)
        self.configure(fg_color=BG)

        self._alert_visible = False
        self._last_state    = PostureState.NO_DETECTION

        self._build_ui()
        self._tick()

    # ── UI İnşası ────────────────────────────────────────────────────

    def _build_ui(self):
        # Başlık barı
        hdr = ctk.CTkFrame(self, fg_color=SURFACE, height=56, corner_radius=0)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="🧍 PostureGuard",
                     font=("Inter", 18, "bold"), text_color=ACCENT2).pack(side="left", padx=20, pady=10)
        self._status_badge = ctk.CTkLabel(hdr, text="● Başlatılıyor…",
                                           font=("Inter", 13), text_color=DIMTEXT)
        self._status_badge.pack(side="left", padx=10)

        # Kontrol butonları
        btn_kw = dict(width=110, height=32, font=("Inter", 12, "bold"), corner_radius=8)
        self._start_btn = ctk.CTkButton(hdr, text="▶ Başlat", fg_color=GREEN,
                                         text_color=BG, command=self._on_start, **btn_kw)
        self._start_btn.pack(side="right", padx=6, pady=10)
        self._stop_btn  = ctk.CTkButton(hdr, text="■ Durdur", fg_color=RED,
                                         text_color=TEXT, command=self._on_stop, **btn_kw)
        self._stop_btn.pack(side="right", padx=6, pady=10)
        ctk.CTkButton(hdr, text="🎯 Kalibre Et", fg_color=ACCENT,
                      text_color=TEXT, command=self._on_calibrate, **btn_kw).pack(side="right", padx=6, pady=10)
        ctk.CTkButton(hdr, text="↺ Sıfırla", fg_color=SURFACE2,
                      text_color=DIMTEXT, command=self._on_reset, **btn_kw).pack(side="right", padx=2, pady=10)

        # Tab view
        tabs = ctk.CTkTabview(self, fg_color=BG, segmented_button_fg_color=SURFACE,
                               segmented_button_selected_color=ACCENT,
                               segmented_button_selected_hover_color=ACCENT,
                               text_color=TEXT)
        tabs.pack(fill="both", expand=True, padx=12, pady=8)

        tabs.add("📹 Canlı")
        tabs.add("📊 İstatistik")
        tabs.add("⚙️ Ayarlar")

        self._build_live_tab(tabs.tab("📹 Canlı"))
        self._build_stats_tab(tabs.tab("📊 İstatistik"))
        self._build_settings_tab(tabs.tab("⚙️ Ayarlar"))

        # Alt uyarı banner (başlangıçta gizli)
        self._alert_banner = ctk.CTkFrame(self, fg_color=RED, height=42, corner_radius=0)
        self._alert_lbl    = ctk.CTkLabel(self._alert_banner,
                                           text="⚠️ 10 dakikadır bozuk duruş! Sırtını düzelt.",
                                           font=("Inter", 14, "bold"), text_color="white")
        self._alert_lbl.pack(side="left", padx=16)
        ctk.CTkButton(self._alert_banner, text="Tamam", width=70, height=28,
                      fg_color="white", text_color=RED,
                      command=self._dismiss_alert).pack(side="right", padx=12)

    def _build_live_tab(self, parent):
        cols = ctk.CTkFrame(parent, fg_color=BG)
        cols.pack(fill="both", expand=True)

        # Sol: kamera
        cam_frame = ctk.CTkFrame(cols, fg_color=SURFACE, corner_radius=14,
                                  border_width=1, border_color=BORDER)
        cam_frame.pack(side="left", fill="both", expand=True, padx=(0, 6), pady=4)

        self._cam_label = tk.Label(cam_frame, bg="#0D1117", text="Kamera bekleniyor…",
                                   fg=DIMTEXT, font=("Inter", 13))
        self._cam_label.pack(fill="both", expand=True, padx=4, pady=4)

        # Sağ: stat kartlar
        right = ctk.CTkFrame(cols, fg_color=BG, width=220)
        right.pack(side="right", fill="y", padx=(6, 0), pady=4)
        right.pack_propagate(False)

        self._card_score = StatCard(right, "Duruş Skoru", color=GREEN)
        self._card_score.pack(fill="x", pady=5)
        self._card_neck  = StatCard(right, "Boyun Açısı", unit="derece", color=TEXT)
        self._card_neck.pack(fill="x", pady=5)
        self._card_trunk = StatCard(right, "Sırt Açısı", unit="derece", color=TEXT)
        self._card_trunk.pack(fill="x", pady=5)
        self._card_asym  = StatCard(right, "Omuz Asimetrisi", unit="%", color=TEXT)
        self._card_asym.pack(fill="x", pady=5)
        self._card_time  = StatCard(right, "Bozuk Duruş", unit="dk:sn", color=ORANGE)
        self._card_time.pack(fill="x", pady=5)

    def _build_stats_tab(self, parent):
        top = ctk.CTkFrame(parent, fg_color=BG)
        top.pack(fill="x", pady=6)
        self._scard_good = StatCard(top, "İyi Duruş", color=GREEN, width=180)
        self._scard_good.pack(side="left", padx=6, expand=True, fill="x")
        self._scard_warn = StatCard(top, "Uyarı", color=ORANGE, width=180)
        self._scard_warn.pack(side="left", padx=6, expand=True, fill="x")
        self._scard_bad  = StatCard(top, "Bozuk", color=RED, width=180)
        self._scard_bad.pack(side="left", padx=6, expand=True, fill="x")
        self._scard_alerts = StatCard(top, "Toplam Uyarı", color=ACCENT2, width=180)
        self._scard_alerts.pack(side="left", padx=6, expand=True, fill="x")
        self._scard_sess = StatCard(top, "Oturum Süresi", unit="dk", color=TEXT, width=180)
        self._scard_sess.pack(side="left", padx=6, expand=True, fill="x")

        # Grafik
        chart_frame = ctk.CTkFrame(parent, fg_color=SURFACE, corner_radius=14,
                                    border_width=1, border_color=BORDER)
        chart_frame.pack(fill="both", expand=True, pady=6)

        self._fig, self._ax = plt.subplots(figsize=(9, 3.2), facecolor=SURFACE)
        self._ax.set_facecolor(SURFACE2)
        self._ax.tick_params(colors=DIMTEXT, labelsize=8)
        for sp in self._ax.spines.values():
            sp.set_color(BORDER)
        self._ax.set_xlabel("Zaman (s)", color=DIMTEXT, fontsize=8)
        self._ax.set_ylabel("Skor", color=DIMTEXT, fontsize=8)
        self._ax.set_ylim(0, 105)
        self._ax.set_title("Duruş Skoru – Oturum Geçmişi", color=TEXT, fontsize=10)
        self._line, = self._ax.plot([], [], color=ACCENT, linewidth=1.5, alpha=0.9)
        self._fig.tight_layout(pad=1.2)

        self._canvas = FigureCanvasTkAgg(self._fig, master=chart_frame)
        self._canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

    def _build_settings_tab(self, parent):
        sf = ctk.CTkScrollableFrame(parent, fg_color=BG)
        sf.pack(fill="both", expand=True)

        def section(title):
            ctk.CTkLabel(sf, text=title, font=("Inter", 13, "bold"),
                         text_color=ACCENT2).pack(anchor="w", padx=16, pady=(16, 4))
            ctk.CTkFrame(sf, fg_color=BORDER, height=1).pack(fill="x", padx=16, pady=(0, 8))

        def slider_row(label, attr, from_, to, step=1.0, fmt="{:.0f}°"):
            row = ctk.CTkFrame(sf, fg_color=SURFACE2, corner_radius=10)
            row.pack(fill="x", padx=16, pady=4)
            ctk.CTkLabel(row, text=label, font=("Inter", 12), text_color=TEXT,
                         width=220, anchor="w").pack(side="left", padx=12, pady=10)
            val_lbl = ctk.CTkLabel(row, text=fmt.format(getattr(self.config, attr)),
                                   font=("Inter", 12, "bold"), text_color=ACCENT2, width=60)
            val_lbl.pack(side="right", padx=12)

            def on_change(v, a=attr, lbl=val_lbl, f=fmt):
                setattr(self.config, a, float(v))
                lbl.configure(text=f.format(float(v)))

            sl = ctk.CTkSlider(row, from_=from_, to=to, number_of_steps=int((to-from_)/step),
                               button_color=ACCENT, progress_color=ACCENT,
                               command=on_change)
            sl.set(getattr(self.config, attr))
            sl.pack(side="right", padx=8, fill="x", expand=True)

        section("🦴 Boyun Açısı Eşikleri")
        slider_row("Uyarı Eşiği", "neck_angle_warning", 5, 40)
        slider_row("Bozuk Eşiği", "neck_angle_bad",    10, 50)

        section("🧱 Sırt Açısı Eşikleri")
        slider_row("Uyarı Eşiği (min)", "trunk_angle_warning", 120, 175, fmt="{:.0f}°")
        slider_row("Bozuk Eşiği (min)", "trunk_angle_bad",     100, 160, fmt="{:.0f}°")

        section("⏱️ Uyarı & Mola")
        slider_row("Uyarı Süresi (dk)", "alert_duration_seconds", 60, 1200, 60, "{:.0f}s")
        slider_row("Mola Hatırlatıcı (dk)", "break_reminder_minutes", 10, 90, 5, "{:.0f}dk")

        section("🔊 Bildirimler")
        sw_row = ctk.CTkFrame(sf, fg_color=SURFACE2, corner_radius=10)
        sw_row.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(sw_row, text="Ses Uyarıları", font=("Inter", 12),
                     text_color=TEXT).pack(side="left", padx=12, pady=10)
        self._sw_sound = ctk.CTkSwitch(sw_row, text="", onvalue=True, offvalue=False,
                                        progress_color=ACCENT)
        self._sw_sound.pack(side="right", padx=12)
        if self.config.sound_enabled: self._sw_sound.select()

        sw_row2 = ctk.CTkFrame(sf, fg_color=SURFACE2, corner_radius=10)
        sw_row2.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(sw_row2, text="Windows Bildirimleri", font=("Inter", 12),
                     text_color=TEXT).pack(side="left", padx=12, pady=10)
        self._sw_notif = ctk.CTkSwitch(sw_row2, text="", onvalue=True, offvalue=False,
                                        progress_color=ACCENT)
        self._sw_notif.pack(side="right", padx=12)
        if self.config.notification_enabled: self._sw_notif.select()

        ctk.CTkButton(sf, text="💾  Ayarları Kaydet", font=("Inter", 13, "bold"),
                      fg_color=ACCENT, text_color=TEXT, height=40, corner_radius=10,
                      command=self._save_settings).pack(padx=16, pady=20, fill="x")

    # ── Komut butonları ──────────────────────────────────────────────

    def _on_start(self):
        self.cmd_queue.put("start")
        self._status_badge.configure(text="● Çalışıyor", text_color=GREEN)

    def _on_stop(self):
        self.cmd_queue.put("stop")
        self._status_badge.configure(text="● Duraklatıldı", text_color=ORANGE)

    def _on_calibrate(self):
        self.cmd_queue.put("calibrate")
        messagebox.showinfo("Kalibrasyon",
                            "Şu an dik oturun ve bekleyin.\n"
                            "Mevcut pozisyon 'iyi duruş' olarak kaydedilecek.")

    def _on_reset(self):
        self.cmd_queue.put("reset")

    def _dismiss_alert(self):
        self._alert_banner.pack_forget()
        self._alert_visible = False

    def _save_settings(self):
        self.config.sound_enabled        = bool(self._sw_sound.get())
        self.config.notification_enabled = bool(self._sw_notif.get())
        self.config.save()
        messagebox.showinfo("Kayıt", "Ayarlar kaydedildi ✓")

    # ── Periyodik güncelleme ─────────────────────────────────────────

    def _tick(self):
        self._poll_frame()
        self.after(33, self._tick)   # ~30 fps UI güncelleme

    def _poll_frame(self):
        try:
            data = self.frame_queue.get_nowait()
        except queue.Empty:
            return

        kind = data.get("kind")
        if kind == "frame":
            self._update_camera(data)
        elif kind == "stats":
            self._update_stats(data)
        elif kind == "alert":
            self._show_alert(data.get("minutes", 0))
        elif kind == "score_history":
            self._update_chart(data.get("scores", []))

    def _update_camera(self, data):
        import PIL.Image, PIL.ImageTk
        img_array = data["image"]   # RGB numpy array
        pil_img = PIL.Image.fromarray(img_array)

        # Kamera alanına sığdır
        w_avail = self._cam_label.winfo_width()  or 800
        h_avail = self._cam_label.winfo_height() or 500
        pil_img.thumbnail((w_avail, h_avail), PIL.Image.LANCZOS)

        photo = PIL.ImageTk.PhotoImage(pil_img)
        self._cam_label.configure(image=photo, text="")
        self._cam_label._photo = photo   # GC'den koru

        # Metrik kartları güncelle
        metrics = data.get("metrics")
        state   = data.get("state", PostureState.NO_DETECTION)
        score   = data.get("score", 0.0)
        bad_dur = data.get("bad_duration", 0.0)

        sc = GREEN if score > 70 else (ORANGE if score > 40 else RED)
        self._card_score.update(f"{score:.0f}", sc)

        if metrics:
            nc = GREEN if metrics.neck_angle < self.config.neck_angle_warning else (ORANGE if metrics.neck_angle < self.config.neck_angle_bad else RED)
            tc = GREEN if metrics.trunk_angle > self.config.trunk_angle_warning else (ORANGE if metrics.trunk_angle > self.config.trunk_angle_bad else RED)
            ac = GREEN if metrics.shoulder_asymmetry < self.config.shoulder_asymmetry_warning else ORANGE
            self._card_neck.update(f"{metrics.neck_angle:.1f}", nc)
            self._card_trunk.update(f"{metrics.trunk_angle:.1f}", tc)
            self._card_asym.update(f"{metrics.shoulder_asymmetry*100:.1f}", ac)

        mins = int(bad_dur // 60); secs = int(bad_dur % 60)
        self._card_time.update(f"{mins:02d}:{secs:02d}", ORANGE if bad_dur > 60 else TEXT)

        st_color = {PostureState.GOOD: GREEN, PostureState.WARNING: ORANGE,
                    PostureState.BAD: RED, PostureState.NO_DETECTION: DIMTEXT}
        st_text  = {PostureState.GOOD: "● Duruş İyi", PostureState.WARNING: "● Uyarı",
                    PostureState.BAD: "● Bozuk Duruş", PostureState.NO_DETECTION: "● Tespit Yok"}
        self._status_badge.configure(text=st_text.get(state, ""), text_color=st_color.get(state, DIMTEXT))

    def _update_stats(self, data):
        self._scard_good.update(f"{data['good_pct']:.1f}", GREEN)
        self._scard_warn.update(f"{data['warning_pct']:.1f}", ORANGE)
        self._scard_bad.update(f"{data['bad_pct']:.1f}", RED)
        self._scard_alerts.update(str(data['total_alerts']), ACCENT2)
        mins = int(data['session_duration'] // 60)
        self._scard_sess.update(str(mins), TEXT)

    def _update_chart(self, scores):
        if not scores:
            return
        times, vals = zip(*scores) if scores else ([], [])
        t0 = times[0] if times else 0
        xs = [t - t0 for t in times]
        self._line.set_data(xs, vals)
        self._ax.set_xlim(0, max(xs[-1], 10) if xs else 10)
        try:
            self._canvas.draw_idle()
        except Exception:
            pass

    def _show_alert(self, minutes: float):
        self._alert_lbl.configure(
            text=f"⚠️ {minutes:.0f} dakikadır bozuk duruş! Sırtını düzelt ve omuzlarını geri çek.")
        if not self._alert_visible:
            self._alert_banner.pack(fill="x", side="bottom")
            self._alert_visible = True

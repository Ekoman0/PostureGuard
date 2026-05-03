"""
PostureGuard - UI Overlay
OpenCV kamera görüntüsü üzerine duruş bilgilerini çizer.
"""
import cv2
import numpy as np
from typing import Optional

from pose_analyzer import PostureMetrics
from posture_tracker import PostureState
from config import PostureConfig

# BGR renk paleti
_C = {
    "good":    (95,  210, 130),   # yeşil
    "warn":    (50,  180, 255),   # turuncu
    "bad":     (55,   55, 230),   # kırmızı
    "neutral": (160, 160, 160),   # gri
    "panel":   (18,   20,  28),   # koyu panel
    "white":   (240, 240, 245),
    "dim":     (100, 105, 120),
}

_LABELS = {
    PostureState.GOOD:         ("DURUŞ: İYİ",    "good"),
    PostureState.WARNING:      ("DURUŞ: UYARI",  "warn"),
    PostureState.BAD:          ("DURUŞ: BOZUK",  "bad"),
    PostureState.NO_DETECTION: ("TESPIT YOK",    "neutral"),
}

_FONT  = cv2.FONT_HERSHEY_SIMPLEX
_FONTB = cv2.FONT_HERSHEY_DUPLEX


def render_overlay(
    frame: np.ndarray,
    metrics: Optional[PostureMetrics],
    state: PostureState,
    score: float,
    bad_duration: float,
    config: PostureConfig,
) -> np.ndarray:
    """
    Kamera frame'i üzerine tüm UI katmanlarını çizer ve döndürür.
    Orijinal frame'i değiştirmez (kopya üzerinde çalışır).
    """
    out = frame.copy()
    h, w = out.shape[:2]

    label, color_key = _LABELS[state]
    col = _C[color_key]

    # ── 1. Üst bar ───────────────────────────────────────────────────
    _filled_rect(out, 0, 0, w, 58, _C["panel"], alpha=0.88)

    # Duruş durumu
    cv2.putText(out, label, (14, 38), _FONTB, 0.85, col, 2, cv2.LINE_AA)

    # Skor metni
    score_str = f"Skor: {score:.0f} / 100"
    cv2.putText(out, score_str, (w - 185, 38), _FONT, 0.68, col, 1, cv2.LINE_AA)

    # ── 2. Skor çubuğu ───────────────────────────────────────────────
    _score_bar(out, x=14, y=64, width=220, height=10, score=score, color=col)

    # ── 3. Metrik paneli (sol alt) ───────────────────────────────────
    if metrics and config.show_angles:
        _metrics_panel(out, metrics, config, h, w)

    # ── 4. Kötü duruş sayacı (sağ alt) ──────────────────────────────
    if bad_duration > 20 and state in (PostureState.BAD, PostureState.WARNING):
        _bad_timer(out, bad_duration, state, w, h, config)

    # ── 5. Kritik uyarı flash ────────────────────────────────────────
    if state == PostureState.BAD and bad_duration >= config.alert_duration_seconds:
        out = _critical_flash(out, h, w)

    return out


# ── Yardımcı çizim fonksiyonları ─────────────────────────────────────

def _filled_rect(img, x1, y1, x2, y2, color, alpha=0.7):
    """Yarı şeffaf dolu dikdörtgen."""
    sub = img[y1:y2, x1:x2]
    overlay = sub.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, sub, 1 - alpha, 0, sub)
    img[y1:y2, x1:x2] = sub


def _score_bar(img, x, y, width, height, score, color):
    """Gradyan skor çubuğu."""
    # Arka plan
    cv2.rectangle(img, (x, y), (x + width, y + height), (45, 48, 60), -1)
    # Dolu kısım
    filled = max(2, int(width * score / 100))
    cv2.rectangle(img, (x, y), (x + filled, y + height), color, -1)
    # Çerçeve
    cv2.rectangle(img, (x, y), (x + width, y + height), (80, 85, 100), 1)


def _metrics_panel(img, metrics: PostureMetrics, config: PostureConfig, h, w):
    """Boyun, sırt ve omuz açı değerlerini gösterir."""
    px, py = 14, h - 140
    pw, ph = 255, 125
    _filled_rect(img, px - 4, py - 8, px + pw, py + ph, _C["panel"], alpha=0.80)

    items = [
        ("Boyun Açısı",     f"{metrics.neck_angle:.1f}°",
         _col_threshold(metrics.neck_angle,
                        config.neck_angle_warning, config.neck_angle_bad, invert=False)),
        ("Sırt Açısı",      f"{metrics.trunk_angle:.1f}°",
         _col_threshold(metrics.trunk_angle,
                        config.trunk_angle_warning, config.trunk_angle_bad, invert=True)),
        ("Omuz Asimetrisi", f"{metrics.shoulder_asymmetry * 100:.1f}%",
         _col_threshold(metrics.shoulder_asymmetry,
                        config.shoulder_asymmetry_warning, config.shoulder_asymmetry_bad, invert=False)),
        ("Görünürlük",      f"{metrics.visibility_score * 100:.0f}%",
         _C["good"] if metrics.visibility_score > 0.6 else _C["warn"]),
    ]

    for i, (name, value, col) in enumerate(items):
        yy = py + 18 + i * 27
        cv2.putText(img, name + ":", (px + 2, yy), _FONT, 0.55, _C["dim"], 1, cv2.LINE_AA)
        cv2.putText(img, value,      (px + 170, yy), _FONTB, 0.58, col, 1, cv2.LINE_AA)


def _bad_timer(img, bad_duration: float, state: PostureState, w, h, config):
    """Kötü duruş süresini sağ alt köşede gösterir."""
    mins  = int(bad_duration // 60)
    secs  = int(bad_duration % 60)
    pct   = min(bad_duration / config.alert_duration_seconds, 1.0)
    col   = _C["bad"] if pct > 0.75 else _C["warn"]

    timer_str = f"Bozuk duruş: {mins:02d}:{secs:02d}"
    tw, _ = cv2.getTextSize(timer_str, _FONT, 0.65, 1)[0], None

    _filled_rect(img, w - tw[0] - 30, h - 38, w - 2, h - 2, _C["panel"], alpha=0.80)
    cv2.putText(img, timer_str, (w - tw[0] - 18, h - 12),
                _FONT, 0.65, col, 1, cv2.LINE_AA)

    # Küçük ilerleme çubuğu
    bar_w = tw[0] + 16
    bx = w - bar_w - 16
    _score_bar(img, bx, h - 46, bar_w, 6, pct * 100, col)


def _critical_flash(img, h, w):
    """Kritik duruşta kırmızı flash ve büyük uyarı mesajı."""
    red_layer = img.copy()
    red_layer[:] = (30, 20, 120)
    img = cv2.addWeighted(img, 0.72, red_layer, 0.28, 0)

    msg  = "DURÜSÜNÜ DÜZELT!"
    tsz  = cv2.getTextSize(msg, _FONTB, 1.6, 3)[0]
    tx   = (w - tsz[0]) // 2
    ty   = h // 2 + tsz[1] // 2
    # Gölge
    cv2.putText(img, msg, (tx + 3, ty + 3), _FONTB, 1.6, (10, 10, 40), 4, cv2.LINE_AA)
    # Metin
    cv2.putText(img, msg, (tx, ty),         _FONTB, 1.6, (80, 80, 255), 3, cv2.LINE_AA)
    return img


def _col_threshold(value: float, warn: float, bad: float, invert: bool) -> tuple:
    """Metrik değerine göre renk döndürür. invert=True → düşük değer kötü."""
    if not invert:
        if value > bad:  return _C["bad"]
        if value > warn: return _C["warn"]
        return _C["good"]
    else:
        if value < bad:  return _C["bad"]
        if value < warn: return _C["warn"]
        return _C["good"]

import base64
from dataclasses import dataclass, replace
from io import BytesIO

from PIL import Image

from sortara.config import CLASS_LABELS, DEFAULT_CONFIDENCE_THRESHOLD
from sortara.predictor import WastePredictor
from sortara.recommender import build_recommendation

BIN_COLOR_HEX: dict[str, str] = {
    "Organik": "#22c55e",
    "Plastik": "#eab308",
    "Kaca": "#eab308",
    "Logam": "#eab308",
    "Kertas": "#3b82f6",
    "Residu": "#94a3b8",
}
NON_WASTE_HEX: str = "#ef4444"


@dataclass(frozen=True)
class LiveScanSnapshot:
    has_object: bool
    is_confident: bool
    category: str | None
    confidence_score: float
    threshold_used: float
    bin_color_guide: str
    short_bin_label: str
    bin_hex: str
    examples: str
    handling_advice: str
    decomposition_time: str
    preparation_steps: tuple[str, ...]
    tracker_mode: str  # "mediapipe" | "saliency" | "searching" | "low_confidence_non_waste"
    seq: int
    error_message: str | None = None
    is_non_waste: bool = False
    non_waste_object: str = ""


def decode_data_url_image(data_url: str) -> Image.Image | None:
    """Mendekode data URI base64 (atau raw base64) dari kamera menjadi objek PIL Image RGB."""
    if not isinstance(data_url, str):
        return None
    raw = data_url.strip()
    if not raw:
        return None

    b64_payload = raw.split(",", 1)[1] if "," in raw else raw
    if not b64_payload:
        return None

    try:
        image_bytes = base64.b64decode(b64_payload, validate=True)
    except Exception:
        try:
            image_bytes = base64.b64decode(b64_payload)
        except Exception:
            return None

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            return img.convert("RGB")
    except Exception:
        return None


def _empty_searching_snapshot(
    confidence_threshold: float,
    seq: int,
    tracker_mode: str = "searching",
    error_message: str | None = None,
) -> LiveScanSnapshot:
    return LiveScanSnapshot(
        has_object=False,
        is_confident=False,
        category=None,
        confidence_score=0.0,
        threshold_used=confidence_threshold,
        bin_color_guide="",
        short_bin_label="",
        bin_hex="#94a3b8",
        examples="",
        handling_advice="",
        decomposition_time="",
        preparation_steps=(),
        tracker_mode=tracker_mode,
        seq=seq,
        error_message=error_message,
    )


class LiveScanSession:
    """Manajer state & Exponential Moving Average (EMA) untuk deteksi Live Scanning agar hasil stabil."""

    def __init__(
        self,
        alpha: float = 0.42,
        min_stable_hits: int = 2,
        min_margin: float = 0.12,
        non_waste_max_confidence: float = 0.20,
        min_non_waste_hits: int = 4,
    ) -> None:
        self.alpha: float = max(0.05, min(1.0, float(alpha)))
        self.min_stable_hits: int = max(1, int(min_stable_hits))
        self.min_margin: float = max(0.0, float(min_margin))
        self.non_waste_max_confidence: float = max(0.0, min(1.0, float(non_waste_max_confidence)))
        self.min_non_waste_hits: int = max(1, int(min_non_waste_hits))
        self.ema_probs: dict[str, float] | None = None
        self.empty_streak: int = 0
        self.last_seq: int = 0
        self.last_snapshot: LiveScanSnapshot | None = None
        self._stable_category: str | None = None
        self._stable_hits: int = 0
        self._low_conf_hits: int = 0

    def reset(self) -> None:
        """Mereset riwayat smoothing EMA, nomor urut frame, kestabilan kelas, dan streak kosong."""
        self.ema_probs = None
        self.empty_streak = 0
        self.last_seq = 0
        self.last_snapshot = None
        self._stable_category = None
        self._stable_hits = 0
        self._low_conf_hits = 0

    def process_frame(
        self,
        predictor: WastePredictor,
        data_url: str | None,
        has_object: bool,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        seq: int = 0,
        tracker_mode: str = "mediapipe",
    ) -> LiveScanSnapshot:
        """Memproses potongan ROI dari frame kamera, meratakan probabilitas via EMA, dan membangun ringkasan."""
        self.last_seq = max(self.last_seq, int(seq))

        if not has_object or not data_url:
            self.empty_streak += 1
            if self.empty_streak == 1 and self.ema_probs is not None and self.last_snapshot is not None:
                held = replace(self.last_snapshot, seq=int(seq))
                self.last_snapshot = held
                return held

            self.reset()
            snapshot = _empty_searching_snapshot(
                confidence_threshold=confidence_threshold,
                seq=int(seq),
                tracker_mode="searching",
            )
            self.last_snapshot = snapshot
            return snapshot

        image = decode_data_url_image(data_url)
        if image is None:
            return _empty_searching_snapshot(
                confidence_threshold=confidence_threshold,
                seq=int(seq),
                tracker_mode="searching",
                error_message="Potongan gambar dari kamera tidak dapat dibaca.",
            )

        prediction = predictor.predict(image)
        if not prediction.is_success or not prediction.class_probabilities:
            return LiveScanSnapshot(
                has_object=True,
                is_confident=False,
                category=None,
                confidence_score=0.0,
                threshold_used=confidence_threshold,
                bin_color_guide="",
                short_bin_label="",
                bin_hex="#94a3b8",
                examples="",
                handling_advice="",
                decomposition_time="",
                preparation_steps=(),
                tracker_mode=tracker_mode,
                seq=int(seq),
                error_message=prediction.error_message,
            )

        # Exponential Moving Average (EMA) pada probabilitas 6 kelas agar label tidak berkedip
        new_probs = prediction.class_probabilities
        if self.ema_probs is None:
            blended = {label: float(new_probs.get(label, 0.0)) for label in CLASS_LABELS}
        else:
            blended = {
                label: (self.alpha * float(new_probs.get(label, 0.0)))
                + ((1.0 - self.alpha) * float(self.ema_probs.get(label, 0.0)))
                for label in CLASS_LABELS
            }

        total = sum(blended.values())
        if total > 0.0:
            blended = {label: val / total for label, val in blended.items()}

        self.ema_probs = blended
        self.empty_streak = 0

        ranked = sorted(blended.items(), key=lambda item: item[1], reverse=True)
        best_label, best_raw = ranked[0]
        second_raw = ranked[1][1] if len(ranked) > 1 else 0.0
        best_score = round(float(best_raw), 4)
        margin = float(best_raw - second_raw)

        # Guard margin & kestabilan multi-frame agar tebakan ambigu/sesaat tidak langsung dikunci
        if best_score >= confidence_threshold and margin >= self.min_margin:
            if best_label == self._stable_category:
                self._stable_hits += 1
            else:
                self._stable_category = best_label
                self._stable_hits = 1
        else:
            self._stable_category = None
            self._stable_hits = 0

        rec = build_recommendation(
            predicted_category=best_label,
            confidence_score=best_score,
            threshold=confidence_threshold,
        )
        confirmed = (
            rec.is_confident
            and rec.category is not None
            and margin >= self.min_margin
            and self._stable_hits >= self.min_stable_hits
        )

        if not confirmed and best_score < self.non_waste_max_confidence:
            self._low_conf_hits += 1
        else:
            self._low_conf_hits = 0

        if confirmed and rec.category is not None:
            short_bin = rec.bin_color_guide.split("(")[0].strip()
            bin_hex = BIN_COLOR_HEX.get(rec.category, "#22c55e")
            snapshot = LiveScanSnapshot(
                has_object=True,
                is_confident=True,
                category=rec.category,
                confidence_score=best_score,
                threshold_used=confidence_threshold,
                bin_color_guide=rec.bin_color_guide,
                short_bin_label=short_bin,
                bin_hex=bin_hex,
                examples=rec.examples,
                handling_advice=rec.handling_advice,
                decomposition_time=rec.decomposition_time,
                preparation_steps=rec.preparation_steps,
                tracker_mode=tracker_mode,
                seq=int(seq),
            )
        elif not confirmed and self._low_conf_hits >= self.min_non_waste_hits:
            snapshot = LiveScanSnapshot(
                has_object=True,
                is_confident=True,
                category="Bukan Sampah",
                confidence_score=best_score,
                threshold_used=confidence_threshold,
                bin_color_guide="Tidak masuk tong sampah",
                short_bin_label="Bukan Sampah",
                bin_hex=NON_WASTE_HEX,
                examples="Objek dipindai berulang dengan skor keyakinan di bawah 20% untuk seluruh 6 kategori sampah.",
                handling_advice=(
                    "Objek ini kemungkinan bukan termasuk 6 kategori sampah SORTARA. "
                    "Silakan arahkan satu benda sampah yang jelas ke depan kamera."
                ),
                decomposition_time="Tidak berlaku",
                preparation_steps=(),
                tracker_mode="low_confidence_non_waste",
                seq=int(seq),
                is_non_waste=True,
                non_waste_object="Objek Bukan Sampah",
            )
        else:
            snapshot = LiveScanSnapshot(
                has_object=True,
                is_confident=False,
                category=best_label,
                confidence_score=best_score,
                threshold_used=confidence_threshold,
                bin_color_guide="",
                short_bin_label="",
                bin_hex="#94a3b8",
                examples="",
                handling_advice="",
                decomposition_time="",
                preparation_steps=(),
                tracker_mode=tracker_mode,
                seq=int(seq),
            )

        self.last_snapshot = snapshot
        return snapshot

    @staticmethod
    def to_frontend_payload(snapshot: LiveScanSnapshot) -> dict[str, object]:
        """Mengubah LiveScanSnapshot menjadi payload ringan untuk overlay kanvas di browser."""
        return {
            "ack_seq": int(snapshot.seq),
            "has_object": bool(snapshot.has_object),
            "is_confident": bool(snapshot.is_confident),
            "is_non_waste": bool(snapshot.is_non_waste),
            "non_waste_object": snapshot.non_waste_object,
            "category": snapshot.category or "",
            "confidence_pct": round(float(snapshot.confidence_score) * 100.0, 1),
            "bin_hex": snapshot.bin_hex,
            "short_bin": snapshot.short_bin_label,
        }

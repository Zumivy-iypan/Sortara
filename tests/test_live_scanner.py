import base64
from io import BytesIO

import pytest
from PIL import Image

from sortara.config import CLASS_LABELS
from sortara.live_scanner import (
    BIN_COLOR_HEX,
    NON_WASTE_HEX,
    LiveScanSession,
    decode_data_url_image,
)
from sortara.predictor import PredictionResult


class _StubPredictor:
    """Stub deterministik WastePredictor untuk menguji smoothing EMA LiveScanSession."""

    def __init__(self, probs_sequence: list[dict[str, float]], is_success: bool = True) -> None:
        self._sequence = probs_sequence
        self._index = 0
        self._is_success = is_success

    def predict(self, image: Image.Image, filename_hint: str | None = None) -> PredictionResult:
        if not self._is_success:
            return PredictionResult(
                is_success=False,
                predicted_category=None,
                confidence_score=0.0,
                class_probabilities={},
                model_mode="error",
                error_message="Simulasi error model",
            )
        probs = self._sequence[min(self._index, len(self._sequence) - 1)]
        self._index += 1
        best_label = max(probs, key=lambda lbl: probs[lbl])
        return PredictionResult(
            is_success=True,
            predicted_category=best_label,
            confidence_score=float(probs[best_label]),
            class_probabilities=probs,
            model_mode="keras_mobilenetv2",
        )


def _make_jpeg_data_url(color: tuple[int, int, int] = (34, 197, 94)) -> str:
    img = Image.new("RGB", (64, 64), color=color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _probs(dominant: str, score: float) -> dict[str, float]:
    rest = (1.0 - score) / (len(CLASS_LABELS) - 1)
    return {lbl: (score if lbl == dominant else rest) for lbl in CLASS_LABELS}


def test_decode_data_url_image_valid_and_invalid():
    valid_url = _make_jpeg_data_url()
    decoded = decode_data_url_image(valid_url)
    assert decoded is not None
    assert decoded.mode == "RGB"
    assert decoded.size == (64, 64)

    assert decode_data_url_image("") is None
    assert decode_data_url_image("data:image/jpeg;base64,not_valid_base64!!!") is None


def test_live_scan_session_confident_detection_and_payload():
    session = LiveScanSession(alpha=0.6, min_stable_hits=2, min_margin=0.12)
    predictor = _StubPredictor([_probs("Plastik", 0.90), _probs("Plastik", 0.90)])
    data_url = _make_jpeg_data_url()

    # Frame ke-1 belum dikunci sebelum melewati konfirmasi kestabilan 2-frame
    first = session.process_frame(
        predictor=predictor,
        data_url=data_url,
        has_object=True,
        confidence_threshold=0.60,
        seq=1,
        tracker_mode="mediapipe",
    )
    assert first.has_object is True
    assert first.is_confident is False

    # Frame ke-2 konsisten di kategori yang sama -> terkonfirmasi penuh
    snap = session.process_frame(
        predictor=predictor,
        data_url=data_url,
        has_object=True,
        confidence_threshold=0.60,
        seq=2,
        tracker_mode="mediapipe",
    )

    assert snap.has_object is True
    assert snap.is_confident is True
    assert snap.category == "Plastik"
    assert snap.confidence_score == pytest.approx(0.90, abs=1e-3)
    assert "Kuning" in snap.bin_color_guide
    assert snap.bin_hex == BIN_COLOR_HEX["Plastik"]
    assert snap.examples != ""
    assert snap.handling_advice != ""
    assert snap.seq == 2

    payload = session.to_frontend_payload(snap)
    assert payload["ack_seq"] == 2
    assert payload["has_object"] is True
    assert payload["is_confident"] is True
    assert payload["category"] == "Plastik"
    assert payload["confidence_pct"] == pytest.approx(90.0, abs=0.2)
    assert payload["bin_hex"] == BIN_COLOR_HEX["Plastik"]


def test_live_scan_session_margin_guard_blocks_ambiguous_prediction():
    session = LiveScanSession(alpha=0.6, min_stable_hits=1, min_margin=0.12)
    ambiguous = {
        "Kaca": 0.02,
        "Kertas": 0.48,
        "Logam": 0.02,
        "Organik": 0.02,
        "Plastik": 0.44,
        "Residu": 0.02,
    }
    predictor = _StubPredictor([ambiguous, ambiguous])
    data_url = _make_jpeg_data_url()

    snap = session.process_frame(
        predictor=predictor,
        data_url=data_url,
        has_object=True,
        confidence_threshold=0.40,
        seq=1,
    )
    assert snap.has_object is True
    assert snap.is_confident is False


def test_live_scan_session_ema_smoothing_prevents_flicker():
    session = LiveScanSession(alpha=0.5, min_stable_hits=2, min_margin=0.12)
    predictor = _StubPredictor(
        [
            _probs("Organik", 0.90),
            _probs("Plastik", 0.65),
        ]
    )
    data_url = _make_jpeg_data_url()

    snap1 = session.process_frame(predictor, data_url, has_object=True, confidence_threshold=0.50, seq=1)
    assert snap1.category == "Organik"

    # Pada frame ke-2 meski ada lonjakan sesaat ke Plastik 0.65, EMA menjaga Organik tetap stabil
    # Organik = 0.5*0.07 + 0.5*0.90 = 0.485 vs Plastik = 0.5*0.65 + 0.5*0.02 = 0.335
    snap2 = session.process_frame(predictor, data_url, has_object=True, confidence_threshold=0.40, seq=2)
    assert snap2.category == "Organik"
    assert snap2.is_confident is True
    assert snap2.seq == 2


def test_live_scan_session_low_confidence_and_empty_streak_reset():
    session = LiveScanSession(alpha=0.6)
    predictor = _StubPredictor([_probs("Kaca", 0.40)])
    data_url = _make_jpeg_data_url()

    low_snap = session.process_frame(
        predictor=predictor,
        data_url=data_url,
        has_object=True,
        confidence_threshold=0.60,
        seq=1,
    )
    assert low_snap.has_object is True
    assert low_snap.is_confident is False

    # Streak kosong ke-1 menahan hasil terakhir untuk menghindari kedipan
    held = session.process_frame(predictor, None, has_object=False, confidence_threshold=0.60, seq=2)
    assert held.has_object is True
    assert held.seq == 2

    # Streak kosong ke-2 mereset state kembali ke mode mencari
    cleared = session.process_frame(predictor, None, has_object=False, confidence_threshold=0.60, seq=3)
    assert cleared.has_object is False
    assert cleared.is_confident is False
    assert cleared.category is None
    assert cleared.tracker_mode == "searching"


def test_live_scan_session_repeated_below_20pct_becomes_non_waste():
    session = LiveScanSession(alpha=0.6, min_stable_hits=2, min_margin=0.12)
    very_low_probs = {
        "Kaca": 0.18,
        "Kertas": 0.17,
        "Logam": 0.17,
        "Organik": 0.16,
        "Plastik": 0.16,
        "Residu": 0.16,
    }
    predictor = _StubPredictor([very_low_probs])
    data_url = _make_jpeg_data_url()

    # Frame 1..3 dengan keyakinan < 20% belum langsung dikunci sebagai Bukan Sampah
    for seq in (1, 2, 3):
        snap = session.process_frame(
            predictor=predictor,
            data_url=data_url,
            has_object=True,
            confidence_threshold=0.60,
            seq=seq,
            tracker_mode="hand_held",
        )
        assert snap.is_non_waste is False
        assert snap.is_confident is False

    # Frame ke-4 berturut-turut di bawah 20% -> dikategorikan Bukan Sampah
    snap4 = session.process_frame(
        predictor=predictor,
        data_url=data_url,
        has_object=True,
        confidence_threshold=0.60,
        seq=4,
        tracker_mode="hand_held",
    )
    assert snap4.has_object is True
    assert snap4.is_confident is True
    assert snap4.is_non_waste is True
    assert snap4.category == "Bukan Sampah"
    assert snap4.tracker_mode == "low_confidence_non_waste"
    assert snap4.bin_hex == NON_WASTE_HEX
    assert snap4.confidence_score == pytest.approx(0.18, abs=1e-3)

    payload = session.to_frontend_payload(snap4)
    assert payload["is_non_waste"] is True
    assert payload["category"] == "Bukan Sampah"
    assert payload["bin_hex"] == NON_WASTE_HEX


def test_live_scan_session_above_20pct_below_threshold_stays_stabilizing():
    session = LiveScanSession(alpha=0.6, min_stable_hits=2, min_margin=0.12)
    mid_low_probs = {
        "Kaca": 0.35,
        "Kertas": 0.25,
        "Logam": 0.15,
        "Organik": 0.10,
        "Plastik": 0.10,
        "Residu": 0.05,
    }
    predictor = _StubPredictor([mid_low_probs])
    data_url = _make_jpeg_data_url()

    for seq in (1, 2, 3, 4, 5):
        snap = session.process_frame(
            predictor=predictor,
            data_url=data_url,
            has_object=True,
            confidence_threshold=0.60,
            seq=seq,
            tracker_mode="hand_held",
        )
        assert snap.is_non_waste is False
        assert snap.is_confident is False

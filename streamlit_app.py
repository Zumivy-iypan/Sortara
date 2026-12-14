import base64
import json
import os
import sys
import time
from collections.abc import Iterator
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

# Pastikan paket di dalam src/ dapat diimpor ketika dijalankan langsung dengan `streamlit run streamlit_app.py`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sortara.config import (  # noqa: E402
    APP_DESCRIPTION,
    APP_NAME,
    APP_TAGLINE,
    CATEGORY_RULES,
    CLASS_LABELS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DATASET_DIR,
    DEFAULT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
    LOCAL_RULE_DISCLAIMER,
    MAX_FILE_SIZE_MB,
)
from sortara.live_scanner import LiveScanSession, LiveScanSnapshot  # noqa: E402
from sortara.predictor import PredictionResult, WastePredictor  # noqa: E402
from sortara.recommender import build_recommendation  # noqa: E402
from sortara.validator import ValidationResult, validate_uploaded_image  # noqa: E402

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_SVG_PATH = ASSETS_DIR / "sortara_logo.svg"
LOGO_PNG_PATH = ASSETS_DIR / "sortara_logo.png"

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon=str(LOGO_PNG_PATH) if LOGO_PNG_PATH.exists() else ":material/recycling:",
    layout="wide",
)

# Inisialisasi state sesi secara terpusat
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "classify"  # "live_scan" | "classify" | "categories" | "chat" | "evaluation" | "about"
if "classification_done" not in st.session_state:
    st.session_state["classification_done"] = False
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None
if "last_filename" not in st.session_state:
    st.session_state["last_filename"] = None
if "active_source" not in st.session_state:
    st.session_state["active_source"] = "none"  # "camera" | "upload" | "sample" | "none"
if "camera_widget_version" not in st.session_state:
    st.session_state["camera_widget_version"] = 0
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
if "chat_last_topic" not in st.session_state:
    st.session_state["chat_last_topic"] = None
if "pending_chat_prompt" not in st.session_state:
    st.session_state["pending_chat_prompt"] = None
if "live_scan_session" not in st.session_state:
    st.session_state["live_scan_session"] = LiveScanSession()
if "live_scan_snapshot" not in st.session_state:
    st.session_state["live_scan_snapshot"] = None



@st.cache_resource(max_entries=2)
def get_waste_predictor(model_path_str: str, labels_path_str: str) -> WastePredictor:
    """Memuat model klasifikasi sekali dan menyimpannya di cache resource Streamlit."""
    return WastePredictor(
        model_path=Path(model_path_str),
        labels_path=Path(labels_path_str),
        strict_model_loading=False,
    )


@st.cache_resource(max_entries=1)
def get_sortara_chatbot() -> Any:
    """Memuat mesin FAQ Tanya Tara sekali secara lazy dalam cache resource Streamlit."""
    from sortara.chatbot import SortaraChatbot

    return SortaraChatbot()


def _get_gemini_config() -> tuple[str, str]:
    """Mengambil API key dan nama model Gemini secara aman dari st.secrets atau environment."""
    api_key = ""
    model_name = ""
    try:
        api_key = str(st.secrets.get("GEMINI_API_KEY", "") or "").strip()
        model_name = str(st.secrets.get("GEMINI_MODEL", "") or "").strip()
    except Exception:
        pass
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if not model_name:
        model_name = os.environ.get("GEMINI_MODEL", "").strip()
    return api_key, model_name


def stream_chat_response(text: str) -> Iterator[str]:
    """Mengalirkan teks jawaban chatbot per potongan kata secara cepat dan mulus."""
    tokens = text.split(" ")
    total = len(tokens)
    delay = 0.008 if total <= 45 else 0.003
    for idx, token in enumerate(tokens):
        yield token if idx == total - 1 else f"{token} "
        time.sleep(delay)


@st.cache_data(max_entries=12)
def load_sample_image_bytes(category_name: str) -> tuple[str, bytes]:
    """Mengambil 1 foto contoh untuk kategori terpilih dari dataset lokal atau fallback sintetis."""
    cls_dir = DEFAULT_DATASET_DIR / category_name
    if cls_dir.exists():
        candidates = sorted(
            p for p in cls_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if candidates:
            chosen = candidates[0]
            return chosen.name, chosen.read_bytes()

    buf = BytesIO()
    img = Image.new("RGB", (260, 260), color=(45, 160, 85))
    img.save(buf, format="JPEG")
    return f"contoh_{category_name.lower()}.jpg", buf.getvalue()


def image_to_data_uri(img: Image.Image) -> str:
    """Mengubah objek PIL Image ke base64 data URI agar dapat dirender di dalam kartu custom."""
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@st.cache_data(max_entries=16)
def _read_file_data_uri_cached(path_str: str, mtime_ns: int) -> str:
    """Membaca file PNG/JPG/SVG dari disk sekali per mtime untuk efisiensi render."""
    path = Path(path_str)
    suffix = path.suffix.lower()
    if suffix == ".svg":
        mime = "image/svg+xml"
    elif suffix == ".png":
        mime = "image/png"
    else:
        mime = "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def file_image_to_data_uri(path: Path) -> str:
    """Membaca file PNG/JPG/SVG dari disk dan mengubahnya ke base64 data URI."""
    if not path.exists():
        return ""
    return _read_file_data_uri_cached(str(path), path.stat().st_mtime_ns)


@st.cache_data(max_entries=1)
def get_sortara_logo_uri() -> str:
    """Mengambil data URI logo resmi SORTARA (SVG prioritas utama, fallback PNG)."""
    if LOGO_SVG_PATH.exists():
        return file_image_to_data_uri(LOGO_SVG_PATH)
    if LOGO_PNG_PATH.exists():
        return file_image_to_data_uri(LOGO_PNG_PATH)
    return ""


@st.cache_data(max_entries=16)
def make_colored_bin_svg_uri(bin_color_guide: str, category_name: str) -> str:
    """Membuat ilustrasi SVG tong sampah berwarna (Hijau/Kuning/Biru/Abu-abu) sebagai data URI."""
    guide_lower = bin_color_guide.lower()
    if "hijau" in guide_lower:
        body_fill = "#16a34a"
        lid_fill = "#15803d"
        dark_shade = "#14532d"
        bin_label = "ORGANIK"
    elif "biru" in guide_lower:
        body_fill = "#2563eb"
        lid_fill = "#1d4ed8"
        dark_shade = "#1e3a8a"
        bin_label = "KERTAS"
    elif "kuning" in guide_lower:
        body_fill = "#eab308"
        lid_fill = "#ca8a04"
        dark_shade = "#713f12"
        bin_label = "ANORGANIK"
    else:
        body_fill = "#52525b"
        lid_fill = "#3f3f46"
        dark_shade = "#18181b"
        bin_label = "RESIDU"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 200" width="100%" height="100%">
      <defs>
        <filter id="shadow" x="-10%" y="-10%" width="120%" height="120%">
          <feDropShadow dx="0" dy="6" stdDeviation="6" flood-color="#000000" flood-opacity="0.12"/>
        </filter>
      </defs>
      <!-- Bayangan alas -->
      <ellipse cx="110" cy="182" rx="52" ry="7" fill="#d4d4d0"/>
      <g filter="url(#shadow)">
        <!-- Gagang atas tutup -->
        <rect x="92" y="18" width="36" height="10" rx="4" fill="{dark_shade}"/>
        <!-- Tutup tong sampah -->
        <rect x="52" y="25" width="116" height="16" rx="7" fill="{lid_fill}"/>
        <!-- Bibir tong -->
        <rect x="48" y="38" width="124" height="8" rx="4" fill="{dark_shade}"/>
        <!-- Badan utama tong sampah trapesium -->
        <polygon points="56,46 164,46 152,168 68,168" fill="{body_fill}"/>
        <!-- Garis-garis tulang vertikal tong -->
        <line x1="78" y1="56" x2="83" y2="156" stroke="{lid_fill}" stroke-width="4" stroke-linecap="round"/>
        <line x1="142" y1="56" x2="137" y2="156" stroke="{lid_fill}" stroke-width="4" stroke-linecap="round"/>
        <!-- Lingkaran simbol daur ulang di tengah -->
        <circle cx="110" cy="96" r="24" fill="#ffffff" fill-opacity="0.92"/>
        <path d="M110 80 L118 93 L102 93 Z" fill="{dark_shade}"/>
        <path d="M98 105 L110 95 L122 105 Z" fill="{body_fill}"/>
        <circle cx="110" cy="97" r="6" fill="{body_fill}"/>
        <!-- Label kategori pada badan tong -->
        <rect x="74" y="130" width="72" height="20" rx="5" fill="#ffffff" fill-opacity="0.92"/>
        <text x="110" y="144" font-family="Inter, sans-serif" font-size="9.5" font-weight="800" fill="{dark_shade}" text-anchor="middle">{escape(bin_label)}</text>
        <!-- Roda bawah -->
        <rect x="68" y="166" width="16" height="14" rx="4" fill="#18181b"/>
        <rect x="136" y="166" width="16" height="14" rx="4" fill="#18181b"/>
      </g>
    </svg>"""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


@st.cache_data(max_entries=16)
def make_spec_icon_svg_uri(symbol_type: str, accent_color: str = "#16a34a") -> str:
    """Membuat ilustrasi SVG minimalis bergaya editorial untuk kartu spesifikasi model & sistem."""
    if symbol_type == "layers":
        inner = f"""
        <polygon points="110,58 156,80 110,102 64,80" fill="none" stroke="{accent_color}" stroke-width="4.5" stroke-linejoin="round"/>
        <polyline points="64,100 110,122 156,100" fill="none" stroke="#18181b" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        <polyline points="64,120 110,142 156,120" fill="none" stroke="#71717a" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        """
    elif symbol_type == "training":
        inner = f"""
        <rect x="64" y="64" width="92" height="72" rx="12" fill="none" stroke="#18181b" stroke-width="4"/>
        <polyline points="78,118 98,96 114,106 142,78" fill="none" stroke="{accent_color}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="142" cy="78" r="5" fill="{accent_color}"/>
        """
    elif symbol_type == "dataset":
        inner = f"""
        <ellipse cx="110" cy="70" rx="40" ry="14" fill="none" stroke="{accent_color}" stroke-width="4.5"/>
        <path d="M70,70 v28 c0,8 18,14 40,14 s40,-6 40,-14 v-28" fill="none" stroke="#18181b" stroke-width="4.5"/>
        <path d="M70,98 v28 c0,8 18,14 40,14 s40,-6 40,-14 v-28" fill="none" stroke="#71717a" stroke-width="4.5"/>
        """
    elif symbol_type == "augment":
        inner = f"""
        <rect x="68" y="68" width="54" height="54" rx="10" fill="none" stroke="#71717a" stroke-width="4" stroke-dasharray="6 5"/>
        <rect x="94" y="82" width="54" height="54" rx="10" fill="none" stroke="{accent_color}" stroke-width="4.5"/>
        <circle cx="112" cy="100" r="6" fill="#18181b"/>
        <polyline points="96,128 114,112 130,124 146,108" fill="none" stroke="#18181b" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
        """
    elif symbol_type == "shield":
        inner = f"""
        <path d="M110,56 L148,72 V102 C148,126 131,142 110,150 C89,142 72,126 72,102 V72 Z" fill="none" stroke="#18181b" stroke-width="4.5" stroke-linejoin="round"/>
        <polyline points="96,104 106,114 126,92" fill="none" stroke="{accent_color}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
        """
    else:
        inner = f"""
        <rect x="64" y="62" width="38" height="34" rx="7" fill="none" stroke="{accent_color}" stroke-width="4.5"/>
        <rect x="118" y="62" width="38" height="34" rx="7" fill="none" stroke="#18181b" stroke-width="4.5"/>
        <rect x="91" y="110" width="38" height="34" rx="7" fill="none" stroke="#52525b" stroke-width="4.5"/>
        <line x1="83" y1="96" x2="102" y2="110" stroke="#71717a" stroke-width="3.5"/>
        <line x1="137" y1="96" x2="118" y2="110" stroke="#71717a" stroke-width="3.5"/>
        """

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 200" width="100%" height="100%">
      <circle cx="110" cy="102" r="56" fill="#ffffff" fill-opacity="0.75"/>
      {inner}
    </svg>"""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"



def reset_classification_state() -> None:
    """Mereset hasil prediksi agar pengguna dapat mengunggah atau mencoba foto baru (FR-11)."""
    st.session_state["classification_done"] = False
    st.session_state["last_prediction"] = None
    st.session_state["last_filename"] = None


def on_smart_camera_capture() -> None:
    reset_classification_state()
    comp_state = st.session_state.get("smart_camera_widget", {})
    if isinstance(comp_state, dict) and comp_state.get("captured_jpeg"):
        st.session_state["active_source"] = "smart_camera"


_SIDEBAR_BRAND_THEME_SWITCH = st.components.v2.component(
    "sortara_brand_theme_switch",
    html="""
    <div id="sb-root" class="sb-brand-row">
      <div class="sb-left">
        <div class="sb-logo">
          <img id="sb-logo-img" src="" alt="Logo SORTARA" />
        </div>
        <span class="sb-title">SORTARA</span>
      </div>
      <button
        id="sb-theme-btn"
        type="button"
        class="sb-switch"
        aria-label="Ganti mode terang atau gelap"
        title="Ganti Mode Terang / Gelap"
      >
        <span class="sb-switch-track">
          <span class="sb-icon-sun" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="4"></circle>
              <line x1="12" y1="2" x2="12" y2="4"></line>
              <line x1="12" y1="20" x2="12" y2="22"></line>
              <line x1="4.93" y1="4.93" x2="6.34" y2="6.34"></line>
              <line x1="17.66" y1="17.66" x2="19.07" y2="19.07"></line>
              <line x1="2" y1="12" x2="4" y2="12"></line>
              <line x1="20" y1="12" x2="22" y2="12"></line>
              <line x1="4.93" y1="19.07" x2="6.34" y2="17.66"></line>
              <line x1="17.66" y1="6.34" x2="19.07" y2="4.93"></line>
            </svg>
          </span>
          <span class="sb-icon-moon" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
            </svg>
          </span>
          <span class="sb-switch-thumb"></span>
        </span>
      </button>
    </div>
    """,
    css="""
    .sb-brand-row {
      font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 4px 2px 14px 2px;
      border-bottom: 1px solid #e6e6e2;
      margin-bottom: 6px;
      transition: border-color 0.25s ease;
    }
    .sb-brand-row[data-theme="dark"] {
      border-bottom-color: #252836;
    }
    .sb-left {
      display: flex;
      align-items: center;
      gap: 11px;
      min-width: 0;
    }
    .sb-logo {
      width: 36px;
      height: 36px;
      border-radius: 9px;
      overflow: hidden;
      flex-shrink: 0;
      box-shadow: 0 2px 6px rgba(11, 51, 48, 0.22);
      background: #0c3431;
    }
    .sb-logo img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .sb-title {
      font-weight: 800;
      font-size: 1.02rem;
      letter-spacing: -0.01em;
      color: #111111;
      transition: color 0.25s ease;
    }
    .sb-brand-row[data-theme="dark"] .sb-title {
      color: #f4f4f5;
    }
    .sb-switch {
      background: transparent;
      border: none;
      padding: 0;
      cursor: pointer;
      outline: none;
      flex-shrink: 0;
    }
    .sb-switch-track {
      position: relative;
      display: inline-flex;
      align-items: center;
      justify-content: space-between;
      width: 54px;
      height: 28px;
      padding: 0 6px;
      box-sizing: border-box;
      border-radius: 999px;
      background: #e4e4e0;
      border: 1px solid #d4d4d0;
      transition: background 0.3s ease, border-color 0.3s ease;
    }
    .sb-brand-row[data-theme="dark"] .sb-switch-track {
      background: #181b26;
      border-color: #2e3346;
    }
    .sb-icon-sun {
      color: #f59e0b;
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 1;
    }
    .sb-icon-moon {
      color: #818cf8;
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 1;
    }
    .sb-switch-thumb {
      position: absolute;
      top: 2px;
      left: 2px;
      width: 22px;
      height: 22px;
      border-radius: 50%;
      background: #ffffff;
      box-shadow: 0 2px 5px rgba(0, 0, 0, 0.18);
      transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1), background 0.3s ease;
    }
    .sb-brand-row[data-theme="dark"] .sb-switch-thumb {
      transform: translateX(26px);
      background: #22c55e;
    }
    """,
    js="""
    export default function (component) {
      const { parentElement, data } = component;
      const root = parentElement.querySelector("#sb-root");
      const logoImg = parentElement.querySelector("#sb-logo-img");
      const btn = parentElement.querySelector("#sb-theme-btn");
      if (!root || !btn) return;

      if (logoImg && data && data.logo_uri && logoImg.getAttribute("src") !== data.logo_uri) {
        logoImg.setAttribute("src", data.logo_uri);
      }

      // Pastikan style View Transition API & override tombol/input Dark Mode terpasang di document.head
      let vtStyle = document.getElementById("sr-vt-circle-style");
      if (!vtStyle) {
        vtStyle = document.createElement("style");
        vtStyle.id = "sr-vt-circle-style";
        document.head.appendChild(vtStyle);
      }
      vtStyle.textContent = `
        ::view-transition-old(root),
        ::view-transition-new(root) {
          animation: none !important;
          mix-blend-mode: normal !important;
        }
        ::view-transition-old(root) {
          z-index: 1 !important;
        }
        ::view-transition-new(root) {
          z-index: 9999 !important;
        }
      `;

      function applyThemeToDOM(theme) {
        document.documentElement.setAttribute("data-sr-theme", theme);
        root.setAttribute("data-theme", theme);
        try {
          localStorage.setItem("sortara_theme", theme);
        } catch (e) {}
        window.dispatchEvent(new CustomEvent("sortara-theme-change", { detail: { theme } }));
      }

      // Sinkronisasi tema awal dari localStorage atau atribut dokumen
      let currentTheme = document.documentElement.getAttribute("data-sr-theme");
      if (!currentTheme) {
        try {
          currentTheme = localStorage.getItem("sortara_theme") || "light";
        } catch (e) {
          currentTheme = "light";
        }
      }
      applyThemeToDOM(currentTheme);

      // Otomatis gulir kembali ke paling atas halaman setiap kali pengguna berpindah halaman
      function scrollPageToTop() {
        try {
          window.scrollTo({ top: 0, left: 0, behavior: "instant" });
        } catch (e) {
          window.scrollTo(0, 0);
        }
        if (document.documentElement) document.documentElement.scrollTop = 0;
        if (document.body) document.body.scrollTop = 0;
        const scrollTargets = document.querySelectorAll(
          '[data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"], [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"], main.stMain, .main, .stApp'
        );
        scrollTargets.forEach((el) => {
          try {
            el.scrollTo({ top: 0, left: 0, behavior: "instant" });
          } catch (e) {}
          el.scrollTop = 0;
        });
      }

      if (data && data.active_page) {
        if (window.__sortaraActivePage && window.__sortaraActivePage !== data.active_page) {
          scrollPageToTop();
          requestAnimationFrame(() => {
            scrollPageToTop();
            setTimeout(scrollPageToTop, 50);
            setTimeout(scrollPageToTop, 150);
          });
        }
        window.__sortaraActivePage = data.active_page;
      }

      if (btn.dataset.bound === "1") return;
      btn.dataset.bound = "1";

      btn.onclick = () => {
        const active = document.documentElement.getAttribute("data-sr-theme") || "light";
        const nextTheme = active === "dark" ? "light" : "dark";

        const rect = btn.getBoundingClientRect();
        const cx = Math.round(rect.left + rect.width / 2);
        const cy = Math.round(rect.top + rect.height / 2);
        const maxRadius = Math.ceil(
          Math.hypot(
            Math.max(cx, window.innerWidth - cx),
            Math.max(cy, window.innerHeight - cy)
          )
        );

        // Gunakan View Transitions API dengan animasi circle membesar jika didukung browser
        if (document.startViewTransition) {
          try {
            const transition = document.startViewTransition(() => {
              applyThemeToDOM(nextTheme);
            });
            transition.ready.then(() => {
              document.documentElement.animate(
                {
                  clipPath: [
                    "circle(0px at " + cx + "px " + cy + "px)",
                    "circle(" + maxRadius + "px at " + cx + "px " + cy + "px)"
                  ]
                },
                {
                  duration: 680,
                  easing: "cubic-bezier(0.22, 1, 0.36, 1)",
                  pseudoElement: "::view-transition-new(root)"
                }
              );
            }).catch(() => {});
            return;
          } catch (e) {}
        }

        // Fallback circle membesar halus untuk browser mobile/lama tanpa View Transitions API
        const overlay = document.createElement("div");
        overlay.style.position = "fixed";
        overlay.style.inset = "0";
        overlay.style.zIndex = "999999";
        overlay.style.pointerEvents = "none";
        overlay.style.background = nextTheme === "dark" ? "#090a0f" : "#f7f6f2";
        overlay.style.clipPath = "circle(0px at " + cx + "px " + cy + "px)";
        overlay.style.transition = "clip-path 0.62s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.25s ease";
        document.body.appendChild(overlay);

        requestAnimationFrame(() => {
          overlay.style.clipPath = "circle(" + maxRadius + "px at " + cx + "px " + cy + "px)";
        });

        setTimeout(() => {
          applyThemeToDOM(nextTheme);
          overlay.style.opacity = "0";
          setTimeout(() => {
            overlay.remove();
          }, 260);
        }, 420);
      };
    }
    """,
)


_SMART_CAMERA = st.components.v2.component(
    "sortara_smart_camera",
    html="""
    <div id="sc-root" class="sc-wrap">
      <input id="sc-mobile-rear" type="file" accept="image/*" capture="environment" style="display:none;" />

      <div class="sc-main-row">
        <button id="sc-open-btn" type="button" class="sc-btn-primary">
          Buka Kamera
        </button>
        <select id="sc-device-select" class="sc-select" style="display:none;" aria-label="Pilih Kamera"></select>
      </div>

      <div id="sc-status" class="sc-status" style="display:none;"></div>

      <div id="sc-stage" class="sc-stage" style="display:none;">
        <video id="sc-video" autoplay playsinline muted class="sc-video"></video>
        <img id="sc-preview" class="sc-preview" style="display:none;" alt="Pratinjau foto kamera" />
        <canvas id="sc-canvas" style="display:none;"></canvas>
        <div class="sc-actions">
          <button id="sc-snap-btn" type="button" class="sc-btn-snap">Ambil Foto</button>
          <button id="sc-retake-btn" type="button" class="sc-btn-secondary" style="display:none;">Ambil Ulang</button>
        </div>
      </div>
    </div>
    """,
    css="""
    .sc-wrap {
      font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
      margin: 4px 0 6px 0;
    }
    .sc-main-row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    .sc-btn-primary {
      background: #111111;
      color: #ffffff;
      border: 1px solid #111111;
      border-radius: 11px;
      padding: 12px 20px;
      min-height: 44px;
      font-size: 0.90rem;
      font-weight: 600;
      cursor: pointer;
      width: 100%;
      transition: background 0.2s ease, color 0.2s ease, border-color 0.2s ease, opacity 0.15s ease;
    }
    .sc-wrap[data-theme="dark"] .sc-btn-primary {
      background: #22c55e;
      color: #052e16;
      border-color: #22c55e;
      font-weight: 700;
    }
    .sc-btn-primary:hover {
      opacity: 0.90;
    }
    .sc-btn-secondary {
      background: #f4f4f5;
      color: #18181b;
      border: 1px solid #d4d4d8;
      border-radius: 10px;
      padding: 10px 18px;
      min-height: 42px;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
    }
    .sc-wrap[data-theme="dark"] .sc-btn-secondary {
      background: #1e2230;
      color: #f4f4f5;
      border-color: #2e3346;
    }
    .sc-select {
      background: #ffffff;
      color: #18181b;
      border: 1px solid #d4d4d8;
      border-radius: 10px;
      padding: 11px 12px;
      font-size: 0.84rem;
      font-weight: 500;
      width: 100%;
    }
    .sc-wrap[data-theme="dark"] .sc-select {
      background: #181b26;
      color: #f4f4f5;
      border-color: #2e3346;
    }
    .sc-status {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 9px 13px;
      font-size: 0.82rem;
      color: #3f3f46;
      line-height: 1.45;
      margin-top: 10px;
    }
    .sc-status.ok {
      background: #f0fdf4;
      border-color: #bbf7d0;
      color: #14532d;
    }
    .sc-status.err {
      background: #fef2f2;
      border-color: #fecaca;
      color: #7f1d1d;
    }
    .sc-wrap[data-theme="dark"] .sc-status.ok {
      background: #0c2918;
      border-color: #166534;
      color: #86efac;
    }
    .sc-wrap[data-theme="dark"] .sc-status.err {
      background: #2c1215;
      border-color: #7f1d1d;
      color: #fca5a5;
    }
    .sc-stage {
      background: #0b0b0c;
      border-radius: 14px;
      padding: 14px;
      text-align: center;
      border: 1px solid #27272a;
      margin-top: 12px;
    }
    .sc-video, .sc-preview {
      width: 100%;
      max-height: 340px;
      border-radius: 10px;
      object-fit: contain;
      background: #000000;
      display: block;
      margin: 0 auto 12px auto;
    }
    .sc-actions {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 10px;
    }
    .sc-btn-snap {
      background: #16a34a;
      color: #ffffff;
      border: none;
      border-radius: 10px;
      padding: 11px 24px;
      min-height: 44px;
      font-size: 0.90rem;
      font-weight: 700;
      cursor: pointer;
      width: 100%;
      max-width: 320px;
    }
    .sc-btn-snap:hover {
      background: #15803d;
    }
    """,
    js="""
    export default function (component) {
      const { parentElement, setStateValue } = component;
      const root = parentElement.querySelector("#sc-root");
      const openBtn = parentElement.querySelector("#sc-open-btn");
      const rearInput = parentElement.querySelector("#sc-mobile-rear");
      const devSelect = parentElement.querySelector("#sc-device-select");
      const statusBox = parentElement.querySelector("#sc-status");
      const stage = parentElement.querySelector("#sc-stage");
      const video = parentElement.querySelector("#sc-video");
      const preview = parentElement.querySelector("#sc-preview");
      const canvas = parentElement.querySelector("#sc-canvas");
      const snapBtn = parentElement.querySelector("#sc-snap-btn");
      const retakeBtn = parentElement.querySelector("#sc-retake-btn");

      if (!openBtn || !statusBox || !root) return;

      function syncTheme() {
        const t = document.documentElement.getAttribute("data-sr-theme") || "light";
        root.setAttribute("data-theme", t);
      }
      syncTheme();

      if (openBtn.dataset.bound === "1") return;
      openBtn.dataset.bound = "1";

      window.addEventListener("sortara-theme-change", syncTheme);

      const isMobileUA = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || "");
      let activeStream = null;

      function stopStream() {
        if (activeStream) {
          activeStream.getTracks().forEach(t => t.stop());
          activeStream = null;
        }
      }

      function showStatus(text, kind) {
        statusBox.style.display = "block";
        statusBox.className = kind ? ("sc-status " + kind) : "sc-status";
        statusBox.textContent = text;
      }

      function handleCapturedFile(file) {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
          const img = new Image();
          img.onload = () => {
            const maxDim = 1024;
            let w = img.width;
            let h = img.height;
            if (w > maxDim || h > maxDim) {
              if (w >= h) {
                h = Math.round((h * maxDim) / w);
                w = maxDim;
              } else {
                w = Math.round((w * maxDim) / h);
                h = maxDim;
              }
            }
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext("2d");
            ctx.drawImage(img, 0, 0, w, h);
            const dataUrl = canvas.toDataURL("image/jpeg", 0.90);
            stopStream();
            stage.style.display = "block";
            video.style.display = "none";
            preview.src = dataUrl;
            preview.style.display = "block";
            snapBtn.style.display = "none";
            retakeBtn.style.display = "inline-block";
            showStatus("Foto berhasil diambil. Silakan lanjutkan ke tombol Klasifikasikan sampah di bawah.", "ok");
            setStateValue("captured_jpeg", dataUrl);
          };
          img.src = ev.target.result;
        };
        reader.readAsDataURL(file);
      }

      rearInput.onchange = (e) => {
        if (e.target.files && e.target.files[0]) {
          handleCapturedFile(e.target.files[0]);
        }
      };

      async function startCameraWithDevice(deviceId) {
        stopStream();
        const constraints = deviceId
          ? { video: { deviceId: { exact: deviceId } }, audio: false }
          : { video: { facingMode: isMobileUA ? "environment" : "user" }, audio: false };
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        activeStream = stream;
        video.srcObject = stream;
        video.style.display = "block";
        preview.style.display = "none";
        snapBtn.style.display = "inline-block";
        retakeBtn.style.display = "none";
        stage.style.display = "block";
        statusBox.style.display = "none";
        await video.play().catch(() => {});
      }

      async function populateCameraDevices() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return null;
        const devices = await navigator.mediaDevices.enumerateDevices();
        const cams = devices.filter(d => d.kind === "videoinput");
        if (cams.length === 0) return null;

        devSelect.innerHTML = "";
        let preferredId = cams[0].deviceId;
        cams.forEach((cam, idx) => {
          const opt = document.createElement("option");
          opt.value = cam.deviceId;
          const label = cam.label || ("Kamera " + (idx + 1));
          opt.textContent = label;
          devSelect.appendChild(opt);
          const low = label.toLowerCase();
          if (low.includes("usb") || low.includes("webcam") || low.includes("integrated") || low.includes("back") || low.includes("rear")) {
            if (!low.includes("obs") && !low.includes("virtual") && !low.includes("vtube")) {
              preferredId = cam.deviceId;
            }
          }
        });
        devSelect.value = preferredId;
        devSelect.style.display = cams.length > 1 ? "inline-block" : "none";
        return preferredId;
      }

      devSelect.onchange = async () => {
        try {
          await startCameraWithDevice(devSelect.value);
        } catch (err) {
          showStatus("Tidak dapat beralih ke kamera tersebut.", "err");
        }
      };

      openBtn.onclick = async () => {
        stopStream();
        if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          rearInput.value = "";
          rearInput.click();
          return;
        }

        try {
          await startCameraWithDevice(null);
          const prefId = await populateCameraDevices();
          if (prefId && activeStream) {
            const currentTrack = activeStream.getVideoTracks()[0];
            const curLabel = (currentTrack && currentTrack.label ? currentTrack.label : "").toLowerCase();
            if ((curLabel.includes("obs") || curLabel.includes("virtual") || curLabel.includes("vtube")) && devSelect.options.length > 1) {
              await startCameraWithDevice(prefId);
            }
          }
        } catch (err) {
          if (isMobileUA) {
            rearInput.value = "";
            rearInput.click();
            return;
          }
          showStatus("Pastikan izin akses kamera telah diaktifkan pada pengaturan browser Anda, lalu klik Buka Kamera kembali.", "err");
        }
      };

      snapBtn.onclick = () => {
        if (!video.videoWidth || !video.videoHeight) return;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
        preview.src = dataUrl;
        video.style.display = "none";
        preview.style.display = "block";
        snapBtn.style.display = "none";
        retakeBtn.style.display = "inline-block";
        stopStream();
        showStatus("Foto berhasil diambil. Silakan lanjutkan ke tombol Klasifikasikan sampah di bawah.", "ok");
        setStateValue("captured_jpeg", dataUrl);
      };

      retakeBtn.onclick = () => {
        openBtn.click();
      };
    }
    """,
)




_LIVE_SCANNER = st.components.v2.component(
    "sortara_live_scanner",
    html="""
    <div id="ls-root" class="ls-wrap">
      <div id="ls-stage" class="ls-stage">
        <video id="ls-video" autoplay playsinline muted class="ls-video"></video>
        <canvas id="ls-overlay" class="ls-overlay"></canvas>

        <div class="ls-hud-top">
          <div id="ls-status-pill" class="ls-status-pill">
            <span id="ls-status-dot" class="ls-dot"></span>
            <span id="ls-status-text">Menyalakan kamera depan...</span>
          </div>
          <select id="ls-device-select" class="ls-select" style="display:none;" aria-label="Pilih Kamera"></select>
        </div>

        <div id="ls-perm-overlay" class="ls-perm-overlay" style="display:none;">
          <div class="ls-perm-card">
            <div class="ls-perm-title">Izin Kamera Diperlukan</div>
            <div id="ls-perm-msg" class="ls-perm-msg">
              Izinkan akses kamera depan browser Anda agar SORTARA dapat memindai sampah secara langsung.
            </div>
            <button id="ls-retry-btn" type="button" class="ls-retry-btn">Aktifkan Kamera Depan</button>
          </div>
        </div>
      </div>
    </div>
    """,
    css="""
    .ls-wrap {
      font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
      width: 100%;
    }
    .ls-stage {
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 10;
      max-height: 520px;
      min-height: 280px;
      background: #09090b;
      border-radius: 18px;
      overflow: hidden;
      border: 1.5px solid #27272a;
      box-shadow: 0 14px 34px rgba(0, 0, 0, 0.16);
    }
    .ls-wrap[data-theme="dark"] .ls-stage {
      border-color: #3f3f46;
      box-shadow: 0 18px 40px rgba(0, 0, 0, 0.48);
    }
    .ls-video {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
      background: #09090b;
    }
    .ls-overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      display: block;
    }
    .ls-hud-top {
      position: absolute;
      top: 14px;
      left: 14px;
      right: 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      pointer-events: none;
      z-index: 4;
      flex-wrap: wrap;
    }
    .ls-status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: rgba(9, 9, 11, 0.72);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      color: #f4f4f5;
      border: 1px solid rgba(255, 255, 255, 0.14);
      border-radius: 999px;
      padding: 6px 13px;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.01em;
    }
    .ls-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #eab308;
      display: inline-block;
      transition: background 0.25s ease;
    }
    .ls-dot.active {
      background: #22c55e;
      box-shadow: 0 0 8px rgba(34, 197, 94, 0.8);
    }
    .ls-dot.err {
      background: #ef4444;
    }
    .ls-select {
      pointer-events: auto;
      background: rgba(9, 9, 11, 0.78);
      color: #f4f4f5;
      border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 10px;
      padding: 6px 10px;
      font-size: 0.78rem;
      font-weight: 500;
      max-width: 220px;
      cursor: pointer;
    }
    .ls-perm-overlay {
      position: absolute;
      inset: 0;
      background: rgba(9, 9, 11, 0.86);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
      z-index: 6;
    }
    .ls-perm-card {
      max-width: 420px;
      text-align: center;
      background: #141418;
      border: 1px solid #2e2e36;
      border-radius: 16px;
      padding: 24px 22px;
      color: #f4f4f5;
    }
    .ls-perm-title {
      font-size: 1.05rem;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .ls-perm-msg {
      font-size: 0.85rem;
      color: #a1a1aa;
      line-height: 1.5;
      margin-bottom: 16px;
    }
    .ls-retry-btn {
      background: #22c55e;
      color: #052e16;
      border: none;
      border-radius: 10px;
      padding: 10px 20px;
      font-size: 0.88rem;
      font-weight: 700;
      cursor: pointer;
    }
    .ls-retry-btn:hover {
      opacity: 0.92;
    }
    @media (max-width: 640px) {
      .ls-stage {
        aspect-ratio: 4 / 5;
        min-height: 320px;
      }
      .ls-hud-top {
        top: 10px;
        left: 10px;
        right: 10px;
      }
      .ls-status-pill {
        font-size: 0.72rem;
        padding: 5px 10px;
      }
    }
    """,
    js="""
    const LS_INSTANCES = new WeakMap();

    export default function (component) {
      const { parentElement, data, setTriggerValue } = component;
      const root = parentElement.querySelector("#ls-root");
      if (!root) return;

      const existing = LS_INSTANCES.get(parentElement);
      if (existing) {
        existing.latestResult = (data && data.result) || null;
        if (existing.latestResult && typeof existing.latestResult.ack_seq === "number") {
          if (existing.latestResult.ack_seq >= existing.sentSeq) {
            existing.inflight = false;
          }
        }
        existing.syncTheme();
        return existing.cleanup;
      }

      const video = parentElement.querySelector("#ls-video");
      const overlay = parentElement.querySelector("#ls-overlay");
      const statusDot = parentElement.querySelector("#ls-status-dot");
      const statusText = parentElement.querySelector("#ls-status-text");
      const devSelect = parentElement.querySelector("#ls-device-select");
      const permOverlay = parentElement.querySelector("#ls-perm-overlay");
      const permMsg = parentElement.querySelector("#ls-perm-msg");
      const retryBtn = parentElement.querySelector("#ls-retry-btn");

      const ctx = overlay.getContext("2d");
      const cropCanvas = document.createElement("canvas");
      cropCanvas.width = 224;
      cropCanvas.height = 224;
      const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: false });

      const salCanvas = document.createElement("canvas");
      const SAL_W = 64;
      const SAL_H = 48;
      salCanvas.width = SAL_W;
      salCanvas.height = SAL_H;
      const salCtx = salCanvas.getContext("2d", { willReadFrequently: true });

      const objCanvas = document.createElement("canvas");
      const PATCH = 48;
      objCanvas.width = PATCH;
      objCanvas.height = PATCH;
      const objCtx = objCanvas.getContext("2d", { willReadFrequently: true });

      const isMobileDevice =
        /android|iphone|ipad|ipod|mobile/i.test(navigator.userAgent || "") ||
        (navigator.maxTouchPoints > 1 && window.innerWidth <= 900);

      const BLOCKED_NON_WASTE_LABELS = new Set([
        "person", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
        "bear", "zebra", "giraffe",
        "keyboard", "mouse", "laptop", "tv", "cell phone", "remote", "clock",
        "microwave", "oven", "toaster", "refrigerator", "hair drier",
        "backpack", "handbag", "suitcase", "umbrella", "tie", "scissors",
        "teddy bear", "sports ball", "frisbee", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket", "skis", "snowboard",
        "chair", "couch", "bed", "dining table", "bench", "potted plant", "vase",
        "sink", "toilet", "bicycle", "car", "motorcycle", "bus", "truck",
        "train", "airplane", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter"
      ]);
      const PORTABLE_NON_WASTE_LABELS = new Set([
        "keyboard", "mouse", "cell phone", "laptop", "tv", "remote",
        "backpack", "handbag", "suitcase", "umbrella", "scissors", "clock",
        "teddy bear", "sports ball", "vase", "tie", "hair drier", "toaster"
      ]);

      const state = {
        destroyed: false,
        stream: null,
        rafId: null,
        detector: null,
        faceDetector: null,
        handLandmarker: null,
        mpState: "loading", // "loading" | "ready" | "fallback"
        isMirrored: !isMobileDevice,
        lastDetectAt: 0,
        lastSentAt: 0,
        sentSeq: 0,
        inflight: false,
        lastSentHasObject: false,
        latestResult: (data && data.result) || null,
        humanVisible: false,
        hitStreak: 0,
        missStreak: 0,
        lockedBox: null,    // {x, y, w, h, mode} confirmed via multi-frame hysteresis
        rawTargetBox: null, // {x, y, w, h, mode}
        smoothBox: null,    // {x, y, w, h} smoothed in native video pixels
        bgModel: null,      // Float32Array for offline saliency fallback
        maskBuf: new Uint8Array(SAL_W * SAL_H),
        visitedBuf: new Uint8Array(SAL_W * SAL_H),
        bfsQueue: new Int32Array(SAL_W * SAL_H),
        patchPalmMask: new Uint8Array(PATCH * PATCH),
        patchObjMask: new Uint8Array(PATCH * PATCH),
        patchLum: new Uint8Array(PATCH * PATCH),
        patchVisited: new Uint8Array(PATCH * PATCH),
        patchQueue: new Int32Array(PATCH * PATCH),
        syncTheme() {
          const t = document.documentElement.getAttribute("data-sr-theme") || "light";
          root.setAttribute("data-theme", t);
        },
        cleanup: null,
      };
      LS_INSTANCES.set(parentElement, state);

      state.syncTheme();
      video.style.transform = state.isMirrored ? "scaleX(-1)" : "none";
      const onThemeChange = () => state.syncTheme();
      window.addEventListener("sortara-theme-change", onThemeChange);

      function applyMirrorMode(track, requestedFacing) {
        let mirrored = null;
        if (track && track.getSettings) {
          const settings = track.getSettings();
          if (settings && settings.facingMode === "environment") {
            mirrored = false;
          } else if (settings && settings.facingMode === "user") {
            mirrored = true;
          }
        }
        if (mirrored === null && track && track.label) {
          const low = track.label.toLowerCase();
          if (/\\b(back|rear|environment|belakang|telephoto|ultra\\s*wide)\\b/.test(low)) {
            mirrored = false;
          } else if (/\\b(front|user|selfie|facetime|depan)\\b/.test(low)) {
            mirrored = true;
          }
        }
        if (mirrored === null) {
          if (requestedFacing === "environment") {
            mirrored = false;
          } else if (requestedFacing === "user") {
            mirrored = true;
          } else {
            mirrored = !isMobileDevice;
          }
        }
        state.isMirrored = mirrored;
        video.style.transform = mirrored ? "scaleX(-1)" : "none";
      }

      function setStatus(text, kind) {
        if (statusText) statusText.textContent = text;
        if (statusDot) {
          statusDot.className = kind ? ("ls-dot " + kind) : "ls-dot";
        }
      }

      function stopStream() {
        if (state.stream) {
          state.stream.getTracks().forEach((tr) => tr.stop());
          state.stream = null;
        }
      }

      async function createDetectorWithFallback(ctor, fileset, optsBase) {
        try {
          return await ctor.createFromOptions(fileset, {
            ...optsBase,
            baseOptions: { ...optsBase.baseOptions, delegate: "GPU" },
          });
        } catch (gpuErr) {
          return await ctor.createFromOptions(fileset, {
            ...optsBase,
            baseOptions: { ...optsBase.baseOptions, delegate: "CPU" },
          });
        }
      }

      async function loadMediaPipeDetector() {
        try {
          const mod = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
          if (state.destroyed) return;
          const fileset = await mod.FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
          );
          if (state.destroyed) return;

          const objModelUrl =
            "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite";
          const faceModelUrl =
            "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
          const handModelUrl =
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

          const [objDet, faceDet, handDet] = await Promise.all([
            createDetectorWithFallback(mod.ObjectDetector, fileset, {
              baseOptions: { modelAssetPath: objModelUrl },
              runningMode: "VIDEO",
              scoreThreshold: 0.25,
              maxResults: 10,
            }),
            createDetectorWithFallback(mod.FaceDetector, fileset, {
              baseOptions: { modelAssetPath: faceModelUrl },
              runningMode: "VIDEO",
              minDetectionConfidence: 0.45,
            }).catch(() => null),
            createDetectorWithFallback(mod.HandLandmarker, fileset, {
              baseOptions: { modelAssetPath: handModelUrl },
              runningMode: "VIDEO",
              numHands: 2,
              minHandDetectionConfidence: 0.45,
              minHandPresenceConfidence: 0.45,
              minTrackingConfidence: 0.45,
            }).catch(() => null),
          ]);

          if (state.destroyed) {
            if (objDet) try { objDet.close(); } catch (e) {}
            if (faceDet) try { faceDet.close(); } catch (e) {}
            if (handDet) try { handDet.close(); } catch (e) {}
            return;
          }
          state.detector = objDet;
          state.faceDetector = faceDet;
          state.handLandmarker = handDet;
          state.mpState = "ready";
        } catch (err) {
          state.mpState = "fallback";
        }
      }

      function getFaceExclusionZones(now, vw, vh) {
        const zones = [];
        if (!state.faceDetector) return zones;
        try {
          const faceRes = state.faceDetector.detectForVideo(video, now);
          const faces = (faceRes && faceRes.detections) || [];
          for (const f of faces) {
            const bb = f.boundingBox;
            if (!bb || bb.width <= 0 || bb.height <= 0) continue;
            // Zona eksklusi rapat sebatas wajah + rambut agar objek di samping wajah tetap terdeteksi
            const exX = Math.max(0, bb.originX - bb.width * 0.12);
            const exY = Math.max(0, bb.originY - bb.height * 0.25);
            const exW = Math.min(vw - exX, bb.width * 1.24);
            const exH = Math.min(vh - exY, bb.height * 1.38);
            const score = (f.categories && f.categories[0] && f.categories[0].score) || 0.85;
            zones.push({ x: exX, y: exY, w: exW, h: exH, score });
          }
        } catch (e) {}
        return zones;
      }

      function overlapsHumanZone(bx, by, bw, bh, zones, ratioLimit = 0.45) {
        if (!zones || zones.length === 0) return false;
        const cx = bx + bw * 0.5;
        const cy = by + bh * 0.5;
        const area = Math.max(1, bw * bh);
        for (const z of zones) {
          if (cx >= z.x && cx <= z.x + z.w && cy >= z.y && cy <= z.y + z.h) {
            return true;
          }
          const ix1 = Math.max(bx, z.x);
          const iy1 = Math.max(by, z.y);
          const ix2 = Math.min(bx + bw, z.x + z.w);
          const iy2 = Math.min(by + bh, z.y + z.h);
          if (ix2 > ix1 && iy2 > iy1) {
            const interArea = (ix2 - ix1) * (iy2 - iy1);
            if (interArea / area > ratioLimit) return true;
          }
        }
        return false;
      }

      function detectWithSaliency(now, vw, vh) {
        // Fallback offline ketat: hanya berjalan jika MediaPipe gagal dimuat, dibatasi zona tengah
        const faceZones = getFaceExclusionZones(now, vw, vh);
        state.humanVisible = faceZones.length > 0;

        salCtx.drawImage(video, 0, 0, SAL_W, SAL_H);
        const frame = salCtx.getImageData(0, 0, SAL_W, SAL_H).data;
        const n = SAL_W * SAL_H;

        if (!state.bgModel) {
          state.bgModel = new Float32Array(n * 3);
          for (let i = 0; i < n; i++) {
            state.bgModel[i * 3] = frame[i * 4];
            state.bgModel[i * 3 + 1] = frame[i * 4 + 1];
            state.bgModel[i * 3 + 2] = frame[i * 4 + 2];
          }
          return null;
        }

        const bg = state.bgModel;
        const mask = state.maskBuf;
        let fgCount = 0;
        const xMinBound = Math.floor(SAL_W * 0.18);
        const xMaxBound = Math.ceil(SAL_W * 0.82);
        const yMinBound = Math.floor(SAL_H * 0.15);
        const yMaxBound = Math.ceil(SAL_H * 0.85);

        for (let y = 0; y < SAL_H; y++) {
          for (let x = 0; x < SAL_W; x++) {
            const idx = y * SAL_W + x;
            const p4 = idx * 4;
            const p3 = idx * 3;
            const r = frame[p4];
            const g = frame[p4 + 1];
            const b = frame[p4 + 2];

            if (x < xMinBound || x >= xMaxBound || y < yMinBound || y >= yMaxBound) {
              mask[idx] = 0;
              bg[p3] += (r - bg[p3]) * 0.08;
              bg[p3 + 1] += (g - bg[p3 + 1]) * 0.08;
              bg[p3 + 2] += (b - bg[p3 + 2]) * 0.08;
              continue;
            }

            const diff = Math.abs(r - bg[p3]) + Math.abs(g - bg[p3 + 1]) + Math.abs(b - bg[p3 + 2]);
            if (diff > 105) {
              mask[idx] = 1;
              fgCount++;
              bg[p3] += (r - bg[p3]) * 0.004;
              bg[p3 + 1] += (g - bg[p3 + 1]) * 0.004;
              bg[p3 + 2] += (b - bg[p3 + 2]) * 0.004;
            } else {
              mask[idx] = 0;
              bg[p3] += (r - bg[p3]) * 0.05;
              bg[p3 + 1] += (g - bg[p3 + 1]) * 0.05;
              bg[p3 + 2] += (b - bg[p3 + 2]) * 0.05;
            }
          }
        }

        if (fgCount > n * 0.65) {
          for (let i = 0; i < n; i++) {
            bg[i * 3] += (frame[i * 4] - bg[i * 3]) * 0.4;
            bg[i * 3 + 1] += (frame[i * 4 + 1] - bg[i * 3 + 1]) * 0.4;
            bg[i * 3 + 2] += (frame[i * 4 + 2] - bg[i * 3 + 2]) * 0.4;
          }
          return null;
        }
        if (fgCount < 32) return null;

        const visited = state.visitedBuf;
        visited.fill(0);
        const queue = state.bfsQueue;
        let bestComp = null;

        for (let i = 0; i < n; i++) {
          if (mask[i] !== 1 || visited[i]) continue;
          let head = 0;
          let tail = 0;
          queue[tail++] = i;
          visited[i] = 1;
          let count = 0;
          let minX = SAL_W, minY = SAL_H, maxX = 0, maxY = 0;

          while (head < tail) {
            const cur = queue[head++];
            const cx = cur % SAL_W;
            const cy = (cur / SAL_W) | 0;
            count++;
            if (cx < minX) minX = cx;
            if (cx > maxX) maxX = cx;
            if (cy < minY) minY = cy;
            if (cy > maxY) maxY = cy;

            if (cx + 1 < SAL_W && mask[cur + 1] === 1 && !visited[cur + 1]) {
              visited[cur + 1] = 1;
              queue[tail++] = cur + 1;
            }
            if (cx - 1 >= 0 && mask[cur - 1] === 1 && !visited[cur - 1]) {
              visited[cur - 1] = 1;
              queue[tail++] = cur - 1;
            }
            if (cy + 1 < SAL_H && mask[cur + SAL_W] === 1 && !visited[cur + SAL_W]) {
              visited[cur + SAL_W] = 1;
              queue[tail++] = cur + SAL_W;
            }
            if (cy - 1 >= 0 && mask[cur - SAL_W] === 1 && !visited[cur - SAL_W]) {
              visited[cur - SAL_W] = 1;
              queue[tail++] = cur - SAL_W;
            }
          }

          if (count >= 28 && (!bestComp || count > bestComp.count)) {
            bestComp = { count, minX, minY, maxX, maxY };
          }
        }

        if (!bestComp) return null;
        const pad = 1;
        const bx = Math.max(0, ((bestComp.minX - pad) / SAL_W) * vw);
        const by = Math.max(0, ((bestComp.minY - pad) / SAL_H) * vh);
        const bw = Math.min(vw - bx, ((bestComp.maxX - bestComp.minX + 1 + pad * 2) / SAL_W) * vw);
        const bh = Math.min(vh - by, ((bestComp.maxY - bestComp.minY + 1 + pad * 2) / SAL_H) * vh);
        const areaRatio = (bw * bh) / (vw * vh);
        if (areaRatio < 0.02 || areaRatio > 0.72) return null;
        if (overlapsHumanZone(bx, by, bw, bh, faceZones)) return null;

        return { x: bx, y: by, w: bw, h: bh, mode: "saliency" };
      }

      function detectHandHeldObject(now, vw, vh, faceZones) {
        if (!state.handLandmarker) return null;
        try {
          const handRes = state.handLandmarker.detectForVideo(video, now);
          const hands = (handRes && handRes.landmarks) || [];
          if (hands.length === 0) return null;

          const frameArea = vw * vh;
          let bestBox = null;
          let bestDist = 999;

          const palmJointIndices = [0, 1, 2, 5, 9, 13, 14, 17, 18, 19, 20];
          const gripTipIndices = [4, 8, 12];

          for (const lmList of hands) {
            if (!lmList || lmList.length < 21) continue;

            // Pusat telapak tangan (rata-rata sendi 0, 5, 9, 13, 17)
            let pSumX = 0, pSumY = 0;
            for (const idx of [0, 5, 9, 13, 17]) {
              pSumX += lmList[idx].x * vw;
              pSumY += lmList[idx].y * vh;
            }
            const palmCx = pSumX / 5;
            const palmCy = pSumY / 5;

            // Abaikan bila telapak berada di area wajah (gestur menyentuh wajah)
            let palmOnFace = false;
            for (const z of faceZones) {
              if (palmCx >= z.x && palmCx <= z.x + z.w && palmCy >= z.y && palmCy <= z.y + z.h) {
                palmOnFace = true;
                break;
              }
            }
            if (palmOnFace) continue;

            const wristX = lmList[0].x * vw;
            const wristY = lmList[0].y * vh;
            const midMcpX = lmList[9].x * vw;
            const midMcpY = lmList[9].y * vh;
            const handScale = Math.max(28, Math.hypot(midMcpX - wristX, midMcpY - wristY));

            // Titik jepitan ujung jari (ibu jari #4, telunjuk #8, jari tengah #12)
            let gSumX = 0, gSumY = 0;
            for (const idx of gripTipIndices) {
              gSumX += lmList[idx].x * vw;
              gSumY += lmList[idx].y * vh;
            }
            const gripX = gSumX / gripTipIndices.length;
            const gripY = gSumY / gripTipIndices.length;

            // Arah benda menjulur keluar dari telapak lewat ujung jari ke tengah frame
            const vx = gripX - palmCx;
            const vy = gripY - palmCy;
            const vlen = Math.hypot(vx, vy) || 1;
            const ux = vx / vlen;
            const uy = vy / vlen;
            const inwardX = gripX >= vw * 0.5 ? -1 : 1;

            const searchCx = gripX + ux * (0.45 * handScale) + inwardX * (0.42 * handScale);
            const searchCy = gripY + uy * (0.28 * handScale);
            const winW = Math.max(vw * 0.18, Math.min(vw * 0.50, handScale * 2.8));
            const winH = Math.max(vh * 0.14, Math.min(vh * 0.42, handScale * 1.9));

            const sx0 = Math.max(0, searchCx - winW * 0.5);
            const sy0 = Math.max(0, searchCy - winH * 0.5);
            const sx1 = Math.min(vw, searchCx + winW * 0.5);
            // Kunci batas bawah agar lengan/pergelangan di bawah telapak tidak ikut masuk
            const maxBottom = Math.max(gripY + handScale * 0.65, palmCy + handScale * 0.20);
            const sy1 = Math.min(vh, searchCy + winH * 0.5, maxBottom);

            const sw = sx1 - sx0;
            const sh = sy1 - sy0;
            if (sw < 32 || sh < 32) continue;

            objCtx.drawImage(video, sx0, sy0, sw, sh, 0, 0, PATCH, PATCH);
            const patchData = objCtx.getImageData(0, 0, PATCH, PATCH).data;
            const nPatch = PATCH * PATCH;

            // Buat masker eksklusi telapak & pergelangan tangan di patch 48x48
            const palmMask = state.patchPalmMask;
            palmMask.fill(0);
            const scaleX = PATCH / sw;
            const scaleY = PATCH / sh;
            const palmRadX = Math.max(3, 0.24 * handScale * scaleX);
            const palmRadY = Math.max(3, 0.24 * handScale * scaleY);
            const keepRadX = Math.max(2, 0.16 * handScale * scaleX);
            const keepRadY = Math.max(2, 0.16 * handScale * scaleY);

            for (const jIdx of palmJointIndices) {
              const jx = (lmList[jIdx].x * vw - sx0) * scaleX;
              const jy = (lmList[jIdx].y * vh - sy0) * scaleY;
              const xStart = Math.max(0, Math.floor(jx - palmRadX));
              const xEnd = Math.min(PATCH - 1, Math.ceil(jx + palmRadX));
              const yStart = Math.max(0, Math.floor(jy - palmRadY));
              const yEnd = Math.min(PATCH - 1, Math.ceil(jy + palmRadY));
              for (let py = yStart; py <= yEnd; py++) {
                const dy = (py - jy) / palmRadY;
                for (let px = xStart; px <= xEnd; px++) {
                  const dx = (px - jx) / palmRadX;
                  if (dx * dx + dy * dy <= 1.0) {
                    palmMask[py * PATCH + px] = 1;
                  }
                }
              }
            }
            // Pertahankan zona kontak langsung ujung jari agar tepi sampah tidak terhapus
            for (const tIdx of gripTipIndices) {
              const tx = (lmList[tIdx].x * vw - sx0) * scaleX;
              const ty = (lmList[tIdx].y * vh - sy0) * scaleY;
              const xStart = Math.max(0, Math.floor(tx - keepRadX));
              const xEnd = Math.min(PATCH - 1, Math.ceil(tx + keepRadX));
              const yStart = Math.max(0, Math.floor(ty - keepRadY));
              const yEnd = Math.min(PATCH - 1, Math.ceil(ty + keepRadY));
              for (let py = yStart; py <= yEnd; py++) {
                const dy = (py - ty) / keepRadY;
                for (let px = xStart; px <= xEnd; px++) {
                  const dx = (px - tx) / keepRadX;
                  if (dx * dx + dy * dy <= 1.0) {
                    palmMask[py * PATCH + px] = 0;
                  }
                }
              }
            }

            // Estimasi warna latar lokal dari tepi 2-piksel patch (mengabaikan piksel tangan)
            let bgR = 0, bgG = 0, bgB = 0, bgCnt = 0;
            let allR = 0, allG = 0, allB = 0, allCnt = 0;
            const lum = state.patchLum;
            for (let py = 0; py < PATCH; py++) {
              for (let px = 0; px < PATCH; px++) {
                const idx = py * PATCH + px;
                const p4 = idx * 4;
                const r = patchData[p4];
                const g = patchData[p4 + 1];
                const b = patchData[p4 + 2];
                lum[idx] = (r * 77 + g * 150 + b * 29) >> 8;

                if (px < 2 || px >= PATCH - 2 || py < 2 || py >= PATCH - 2) {
                  allR += r; allG += g; allB += b; allCnt++;
                  if (palmMask[idx] === 0) {
                    bgR += r; bgG += g; bgB += b; bgCnt++;
                  }
                }
              }
            }
            if (bgCnt > 0) {
              bgR /= bgCnt; bgG /= bgCnt; bgB /= bgCnt;
            } else if (allCnt > 0) {
              bgR = allR / allCnt; bgG = allG / allCnt; bgB = allB / allCnt;
            }

            // Segmentasi benda berdasarkan gradien tepi lokal & kontras terhadap latar lokal
            const objMask = state.patchObjMask;
            objMask.fill(0);
            for (let py = 1; py < PATCH - 1; py++) {
              for (let px = 1; px < PATCH - 1; px++) {
                const idx = py * PATCH + px;
                if (palmMask[idx] === 1) continue;
                const p4 = idx * 4;
                const grad =
                  Math.abs(lum[idx + 1] - lum[idx - 1]) +
                  Math.abs(lum[idx + PATCH] - lum[idx - PATCH]);
                const bgDiff =
                  Math.abs(patchData[p4] - bgR) +
                  Math.abs(patchData[p4 + 1] - bgG) +
                  Math.abs(patchData[p4 + 2] - bgB);
                if (grad > 38 || bgDiff > 68) {
                  objMask[idx] = 1;
                }
              }
            }

            // BFS komponen terhubung yang paling dekat dengan titik jepitan jari
            const gx = Math.max(0, Math.min(PATCH - 1, (gripX - sx0) * scaleX));
            const gy = Math.max(0, Math.min(PATCH - 1, (gripY - sy0) * scaleY));
            const visited = state.patchVisited;
            visited.fill(0);
            const queue = state.patchQueue;
            let bestComp = null;
            let bestCompScore = -1;

            for (let i = 0; i < nPatch; i++) {
              if (objMask[i] !== 1 || visited[i]) continue;
              let head = 0, tail = 0;
              queue[tail++] = i;
              visited[i] = 1;
              let count = 0;
              let sumX = 0, sumY = 0;
              let minX = PATCH, minY = PATCH, maxX = 0, maxY = 0;

              while (head < tail) {
                const cur = queue[head++];
                const cx = cur % PATCH;
                const cy = (cur / PATCH) | 0;
                count++;
                sumX += cx;
                sumY += cy;
                if (cx < minX) minX = cx;
                if (cx > maxX) maxX = cx;
                if (cy < minY) minY = cy;
                if (cy > maxY) maxY = cy;

                if (cx + 1 < PATCH && objMask[cur + 1] === 1 && !visited[cur + 1]) {
                  visited[cur + 1] = 1;
                  queue[tail++] = cur + 1;
                }
                if (cx - 1 >= 0 && objMask[cur - 1] === 1 && !visited[cur - 1]) {
                  visited[cur - 1] = 1;
                  queue[tail++] = cur - 1;
                }
                if (cy + 1 < PATCH && objMask[cur + PATCH] === 1 && !visited[cur + PATCH]) {
                  visited[cur + PATCH] = 1;
                  queue[tail++] = cur + PATCH;
                }
                if (cy - 1 >= 0 && objMask[cur - PATCH] === 1 && !visited[cur - PATCH]) {
                  visited[cur - PATCH] = 1;
                  queue[tail++] = cur - PATCH;
                }
              }

              if (count < 28) continue;
              const centX = sumX / count;
              const centY = sumY / count;
              const distToGrip = Math.hypot(centX - gx, centY - gy);
              if (distToGrip > 0.62 * PATCH) continue;

              const score = count / (1.0 + distToGrip * 0.22);
              if (score > bestCompScore) {
                bestCompScore = score;
                bestComp = { minX, minY, maxX, maxY };
              }
            }

            if (!bestComp) continue;
            const rawW = ((bestComp.maxX - bestComp.minX + 1) / PATCH) * sw;
            const rawH = ((bestComp.maxY - bestComp.minY + 1) / PATCH) * sh;
            const padX = rawW * 0.06;
            const padY = rawH * 0.06;
            const bx = Math.max(0, sx0 + (bestComp.minX / PATCH) * sw - padX);
            const by = Math.max(0, sy0 + (bestComp.minY / PATCH) * sh - padY);
            const bw = Math.min(vw - bx, rawW + padX * 2);
            const bh = Math.min(vh - by, rawH + padY * 2);

            if (bw <= 20 || bh <= 20) continue;
            const areaRatio = (bw * bh) / frameArea;
            if (areaRatio < 0.015 || areaRatio > 0.45) continue;
            if (overlapsHumanZone(bx, by, bw, bh, faceZones, 0.70)) continue;

            const boxCx = (bx + bw * 0.5) / vw;
            const boxCy = (by + bh * 0.5) / vh;
            const dist = Math.hypot(boxCx - 0.5, boxCy - 0.5);
            if (dist < bestDist) {
              bestDist = dist;
              bestBox = { x: bx, y: by, w: bw, h: bh, mode: "hand_held" };
            }
          }
          return bestBox;
        } catch (e) {
          return null;
        }
      }

      function detectBestObject(now, vw, vh) {
        if (state.mpState === "loading") {
          state.humanVisible = false;
          return null;
        }

        if (state.mpState === "fallback") {
          return detectWithSaliency(now, vw, vh);
        }

        const faceZones = getFaceExclusionZones(now, vw, vh);
        let sawHuman = faceZones.length > 0;
        let wasteCandidate = null;
        let bestWasteRank = -1;
        const blockedPortableBoxes = [];

        if (state.detector && state.mpState === "ready") {
          try {
            const res = state.detector.detectForVideo(video, now);
            const detections = (res && res.detections) || [];
            const frameArea = vw * vh;

            for (const det of detections) {
              const cats = det.categories || [];
              if (cats.length === 0) continue;
              const topCat = cats[0];
              const name = (topCat.categoryName || "").toLowerCase();
              const bb = det.boundingBox;
              if (!bb || bb.width <= 0 || bb.height <= 0) continue;

              const bx = Math.max(0, bb.originX);
              const by = Math.max(0, bb.originY);
              const bw = Math.min(vw - bx, bb.width);
              const bh = Math.min(vh - by, bb.height);
              const areaRatio = (bw * bh) / frameArea;

              if (name === "person") {
                sawHuman = true;
                continue;
              }
              if (BLOCKED_NON_WASTE_LABELS.has(name)) {
                if (PORTABLE_NON_WASTE_LABELS.has(name) && areaRatio >= 0.008 && areaRatio <= 0.82) {
                  blockedPortableBoxes.push({ x: bx, y: by, w: bw, h: bh });
                }
                continue;
              }

              if (areaRatio < 0.015 || areaRatio > 0.72) continue;
              if (overlapsHumanZone(bx, by, bw, bh, faceZones, 0.45)) {
                sawHuman = true;
                continue;
              }

              const cx = (bx + bw * 0.5) / vw;
              const cy = (by + bh * 0.5) / vh;
              const dist = Math.hypot(cx - 0.5, cy - 0.5);
              const rank = (topCat.score || 0.3) * (1.0 - 0.32 * dist);

              if (rank > bestWasteRank) {
                bestWasteRank = rank;
                wasteCandidate = { x: bx, y: by, w: bw, h: bh, mode: "mediapipe" };
              }
            }
          } catch (e) {
            // Keep smooth hysteresis if detector throws on a single frame
          }
        }

        // Prioritas 2: Jika ObjectDetector belum mengenali kemasan/sachet non-COCO, lacak objek yang dipegang tangan
        // (kecuali bila yang dipegang adalah barang non-sampah seperti keyboard/mouse/HP/tas)
        let candidate = wasteCandidate;
        if (!candidate && state.mpState === "ready") {
          const hh = detectHandHeldObject(now, vw, vh, faceZones);
          if (hh && !overlapsHumanZone(hh.x, hh.y, hh.w, hh.h, blockedPortableBoxes, 0.25)) {
            candidate = hh;
          }
        }

        state.humanVisible = sawHuman;
        return candidate;
      }

      function drawRoundedRect(c, x, y, w, h, r) {
        const rad = Math.max(0, Math.min(r, w / 2, h / 2));
        c.beginPath();
        c.moveTo(x + rad, y);
        c.lineTo(x + w - rad, y);
        c.quadraticCurveTo(x + w, y, x + w, y + rad);
        c.lineTo(x + w, y + h - rad);
        c.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
        c.lineTo(x + rad, y + h);
        c.quadraticCurveTo(x, y + h, x, y + h - rad);
        c.lineTo(x, y + rad);
        c.quadraticCurveTo(x, y, x + rad, y);
        c.closePath();
      }

      function drawARBox(c, x, y, w, h, colorHex, labelText) {
        const corner = Math.max(16, Math.min(34, Math.min(w, h) * 0.22));

        // Subtle translucent tint
        c.save();
        c.fillStyle = colorHex + "18";
        drawRoundedRect(c, x, y, w, h, 10);
        c.fill();

        // Thin full frame guide
        c.strokeStyle = colorHex + "66";
        c.lineWidth = 1.5;
        c.stroke();

        // Crisp AR corner brackets
        c.strokeStyle = colorHex;
        c.lineWidth = 4;
        c.lineCap = "round";
        c.lineJoin = "round";

        c.beginPath();
        // Top-left
        c.moveTo(x, y + corner);
        c.lineTo(x, y);
        c.lineTo(x + corner, y);
        // Top-right
        c.moveTo(x + w - corner, y);
        c.lineTo(x + w, y);
        c.lineTo(x + w, y + corner);
        // Bottom-right
        c.moveTo(x + w, y + h - corner);
        c.lineTo(x + w, y + h);
        c.lineTo(x + w - corner, y + h);
        // Bottom-left
        c.moveTo(x + corner, y + h);
        c.lineTo(x, y + h);
        c.lineTo(x, y + h - corner);
        c.stroke();

        // Floating pill badge above/inside top of bounding box (un-mirrored!)
        if (labelText) {
          c.font = "700 13.5px Inter, -apple-system, BlinkMacSystemFont, sans-serif";
          const metrics = c.measureText(labelText);
          const padX = 12;
          const pillW = Math.ceil(metrics.width + padX * 2);
          const pillH = 28;
          const pillX = Math.max(8, Math.min(overlay.width - pillW - 8, x));
          const pillY = y >= pillH + 10 ? y - pillH - 8 : y + 8;

          drawRoundedRect(c, pillX, pillY, pillW, pillH, 9);
          c.fillStyle = "rgba(9, 9, 11, 0.86)";
          c.fill();
          c.strokeStyle = colorHex;
          c.lineWidth = 1.5;
          c.stroke();

          c.fillStyle = "#ffffff";
          c.textBaseline = "middle";
          c.fillText(labelText, pillX + padX, pillY + pillH / 2);
        }
        c.restore();
      }

      function drawIdleReticle(c, cw, ch) {
        const rw = Math.min(cw * 0.42, 230);
        const rh = Math.min(ch * 0.46, 210);
        const rx = (cw - rw) / 2;
        const ry = (ch - rh) / 2;

        c.save();
        c.setLineDash([8, 8]);
        c.strokeStyle = "rgba(255, 255, 255, 0.34)";
        c.lineWidth = 1.6;
        drawRoundedRect(c, rx, ry, rw, rh, 16);
        c.stroke();
        c.setLineDash([]);

        c.font = "600 13px Inter, -apple-system, BlinkMacSystemFont, sans-serif";
        const msg = "Arahkan satu benda sampah ke depan kamera";
        const tw = c.measureText(msg).width;
        const bx = (cw - tw - 24) / 2;
        const by = ry + rh + 14;
        if (by + 28 < ch) {
          drawRoundedRect(c, bx, by, tw + 24, 28, 14);
          c.fillStyle = "rgba(9, 9, 11, 0.72)";
          c.fill();
          c.fillStyle = "#e4e4e7";
          c.textBaseline = "middle";
          c.fillText(msg, bx + 12, by + 14);
        }
        c.restore();
      }

      function sendCropToPython(box, vw, vh) {
        if (!box) {
          if (state.lastSentHasObject || (state.latestResult && state.latestResult.has_object)) {
            state.sentSeq += 1;
            state.lastSentAt = performance.now();
            state.lastSentHasObject = false;
            setTriggerValue("scan_frame", {
              seq: state.sentSeq,
              jpeg: "",
              has_object: false,
              tracker_mode: "searching",
            });
          }
          return;
        }

        const cx = box.x + box.w * 0.5;
        const cy = box.y + box.h * 0.5;
        const side = Math.max(
          24,
          Math.min(Math.min(vw, vh), Math.max(box.w, box.h) * 1.18)
        );
        if (side < 16) return;
        const sx = Math.max(0, Math.min(vw - side, cx - side * 0.5));
        const sy = Math.max(0, Math.min(vh - side, cy - side * 0.5));

        cropCtx.drawImage(video, sx, sy, side, side, 0, 0, 224, 224);
        const dataUrl = cropCanvas.toDataURL("image/jpeg", 0.82);

        state.sentSeq += 1;
        state.inflight = true;
        state.lastSentAt = performance.now();
        state.lastSentHasObject = true;
        setTriggerValue("scan_frame", {
          seq: state.sentSeq,
          jpeg: dataUrl,
          has_object: true,
          tracker_mode: state.rawTargetBox ? state.rawTargetBox.mode : "mediapipe",
        });
      }

      function tick(now) {
        if (state.destroyed) return;
        state.rafId = requestAnimationFrame(tick);

        const cw = overlay.clientWidth;
        const ch = overlay.clientHeight;
        if (!cw || !ch) return;
        if (overlay.width !== cw || overlay.height !== ch) {
          overlay.width = cw;
          overlay.height = ch;
        }
        ctx.clearRect(0, 0, cw, ch);

        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (!vw || !vh || video.readyState < 2) return;

        if (now - state.lastDetectAt >= 85) {
          state.lastDetectAt = now;
          const hit = detectBestObject(now, vw, vh);
          state.rawTargetBox = hit;

          if (hit) {
            state.hitStreak += 1;
            state.missStreak = 0;
            if (state.hitStreak >= 2) {
              state.lockedBox = hit;
              if (!state.smoothBox) {
                state.smoothBox = { x: hit.x, y: hit.y, w: hit.w, h: hit.h };
              } else {
                const k = 0.26;
                state.smoothBox.x += (hit.x - state.smoothBox.x) * k;
                state.smoothBox.y += (hit.y - state.smoothBox.y) * k;
                state.smoothBox.w += (hit.w - state.smoothBox.w) * k;
                state.smoothBox.h += (hit.h - state.smoothBox.h) * k;
              }
            }
          } else {
            state.hitStreak = 0;
            state.missStreak += 1;
            if (state.missStreak >= 4) {
              state.lockedBox = null;
              state.smoothBox = null;
            }
          }
        }

        // Send ROI crop to SORTARA ONNX classifier every ~350ms
        const canSend = !state.inflight || (now - state.lastSentAt > 2600);
        if (canSend && now - state.lastSentAt >= 350) {
          sendCropToPython(state.lockedBox ? state.smoothBox : null, vw, vh);
        }

        // Map video box onto mirrored or un-mirrored display overlay dynamically
        if (state.lockedBox && state.smoothBox) {
          const scale = Math.min(cw / vw, ch / vh);
          const drawW = vw * scale;
          const drawH = vh * scale;
          const offX = (cw - drawW) / 2;
          const offY = (ch - drawH) / 2;

          const dispX = state.isMirrored
            ? offX + drawW - ((state.smoothBox.x + state.smoothBox.w) * scale)
            : offX + (state.smoothBox.x * scale);
          const dispY = offY + (state.smoothBox.y * scale);
          const dispW = state.smoothBox.w * scale;
          const dispH = state.smoothBox.h * scale;

          const res = state.latestResult;
          let boxColor = "#22c55e";
          let labelText = "Menganalisis...";
          if (res && res.has_object && res.is_non_waste) {
            boxColor = "#ef4444";
            const pct = Math.round(res.confidence_pct || 0);
            labelText = pct > 0 ? ("Bukan Sampah · " + pct + "%") : "Bukan Sampah";
            setStatus("Bukan Sampah (keyakinan < 20%)", "err");
          } else if (res && res.has_object && res.is_confident && res.category) {
            boxColor = res.bin_hex || "#22c55e";
            labelText = res.category + " · " + Math.round(res.confidence_pct) + "%";
            setStatus("Terdeteksi: " + res.category + " (" + Math.round(res.confidence_pct) + "%)", "active");
          } else {
            setStatus("Memindai objek sampah...", "active");
          }
          drawARBox(ctx, dispX, dispY, dispW, dispH, boxColor, labelText);
        } else {
          if (state.mpState === "loading") {
            setStatus("Menyiapkan pelacak objek AI...", "");
          } else if (state.humanVisible) {
            setStatus("Objek manusia diabaikan · Arahkan benda sampah ke kamera", "active");
          } else {
            setStatus("Live aktif · Menunggu objek sampah", "active");
          }
          drawIdleReticle(ctx, cw, ch);
        }
      }

      async function startCamera(deviceId) {
        stopStream();
        if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          setStatus("Kamera membutuhkan konteks aman", "err");
          permOverlay.style.display = "flex";
          permMsg.textContent = "Akses live camera browser membutuhkan HTTPS atau localhost agar kamera depan dapat menyala otomatis.";
          return;
        }

        try {
          const defaultFacing = isMobileDevice ? "environment" : "user";
          const constraints = deviceId
            ? { video: { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false }
            : {
                video: {
                  facingMode: isMobileDevice ? { ideal: "environment" } : "user",
                  width: { ideal: 1280 },
                  height: { ideal: 720 },
                },
                audio: false,
              };
          const stream = await navigator.mediaDevices.getUserMedia(constraints);
          if (state.destroyed) {
            stream.getTracks().forEach((tr) => tr.stop());
            return;
          }
          state.stream = stream;
          video.srcObject = stream;
          const curTrack = stream.getVideoTracks()[0];
          applyMirrorMode(curTrack, !deviceId ? defaultFacing : null);
          permOverlay.style.display = "none";
          await video.play().catch(() => {});
          setStatus(
            state.isMirrored
              ? "Kamera depan aktif · Memindai..."
              : "Kamera belakang aktif · Memindai...",
            "active"
          );

          // Skip OBS / virtual cameras automatically & show dropdown if multiple physical webcams exist
          if (!deviceId && navigator.mediaDevices.enumerateDevices) {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const cams = devices.filter((d) => d.kind === "videoinput");
            if (cams.length > 0) {
              devSelect.innerHTML = "";
              let preferredId = cams[0].deviceId;
              cams.forEach((cam, idx) => {
                const opt = document.createElement("option");
                opt.value = cam.deviceId;
                const label = cam.label || ("Kamera " + (idx + 1));
                opt.textContent = label;
                devSelect.appendChild(opt);
                const low = label.toLowerCase();
                if (!low.includes("obs") && !low.includes("virtual") && !low.includes("vtube")) {
                  if (isMobileDevice && /\\b(back|rear|environment|belakang)\\b/.test(low)) {
                    preferredId = cam.deviceId;
                  } else if (!isMobileDevice && (low.includes("front") || low.includes("integrated") || low.includes("usb") || low.includes("webcam"))) {
                    preferredId = cam.deviceId;
                  }
                }
              });
              const curSettings = curTrack && curTrack.getSettings ? curTrack.getSettings() : {};
              const curDeviceId = curSettings.deviceId || "";
              const hasCurInList = curDeviceId && cams.some((c) => c.deviceId === curDeviceId);
              devSelect.value = hasCurInList ? curDeviceId : preferredId;
              devSelect.style.display = cams.length > 1 ? "inline-block" : "none";

              const curLabel = (curTrack && curTrack.label ? curTrack.label : "").toLowerCase();
              if ((curLabel.includes("obs") || curLabel.includes("virtual") || curLabel.includes("vtube")) && cams.length > 1) {
                devSelect.value = preferredId;
                await startCamera(preferredId);
                return;
              }
            }
          }
        } catch (err) {
          setStatus("Izin kamera belum aktif", "err");
          permOverlay.style.display = "flex";
          permMsg.textContent = "Pastikan izin akses kamera telah diaktifkan pada browser Anda, lalu tekan tombol di bawah.";
        }
      }

      devSelect.onchange = () => {
        state.bgModel = null;
        startCamera(devSelect.value);
      };

      retryBtn.onclick = () => {
        state.bgModel = null;
        startCamera(null);
      };

      loadMediaPipeDetector();
      startCamera(null);
      state.rafId = requestAnimationFrame(tick);

      state.cleanup = () => {
        state.destroyed = true;
        if (state.rafId !== null) {
          cancelAnimationFrame(state.rafId);
          state.rafId = null;
        }
        stopStream();
        if (state.detector) {
          try { state.detector.close(); } catch (e) {}
          state.detector = null;
        }
        if (state.faceDetector) {
          try { state.faceDetector.close(); } catch (e) {}
          state.faceDetector = null;
        }
        if (state.handLandmarker) {
          try { state.handLandmarker.close(); } catch (e) {}
          state.handLandmarker = null;
        }
        window.removeEventListener("sortara-theme-change", onThemeChange);
        LS_INSTANCES.delete(parentElement);
      };
      return state.cleanup;
    }
    """,
)


def on_upload_change() -> None:
    reset_classification_state()
    if st.session_state.get("waste_uploader") is not None:
        st.session_state["active_source"] = "upload"


def on_sample_change() -> None:
    reset_classification_state()
    st.session_state["active_source"] = "sample"


# Styling CSS khusus mengikuti seluruh referensi tata letak pengguna
st.html(
    """
<style>
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3.5rem !important;
    max-width: 1160px !important;
}

div[data-testid="stHeadingWithActionElements"] h1 {
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #71717a !important;
    margin-bottom: 0.25rem !important;
}

/* === REFERENSI 4: SIDEBAR MINIMALIS (ACME STUDIO STYLE) === */
.sr-side-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 4px 16px 4px;
    border-bottom: 1px solid #e6e6e2;
    margin-bottom: 12px;
}
.sr-side-logo {
    width: 38px;
    height: 38px;
    border-radius: 9px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 6px rgba(11, 51, 48, 0.18);
    flex-shrink: 0;
}
.sr-side-logo img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.sr-side-title {
    font-weight: 800;
    font-size: 1.04rem;
    letter-spacing: -0.01em;
    color: #111111;
}
.sr-side-section {
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #8e8e93;
    margin: 16px 0 6px 4px;
}

/* Tombol navigasi sidebar bergaya Acme Studio */
section[data-testid="stSidebar"] .stButton button {
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 10px !important;
    font-size: 0.88rem !important;
    padding: 8px 12px !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
}
section[data-testid="stSidebar"] .stButton button[kind="secondary"] {
    background: transparent !important;
    color: #3a3a3c !important;
    font-weight: 500 !important;
}
section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
    background: #f1f1ef !important;
    color: #111111 !important;
}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: #f1f1ef !important;
    color: #111111 !important;
    font-weight: 700 !important;
    border-left: 3.5px solid #111111 !important;
    border-top-left-radius: 4px !important;
    border-bottom-left-radius: 4px !important;
}

.sr-nav-stat-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 12px;
    font-size: 0.84rem;
    color: #52525b;
}
.sr-nav-badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: #ececea;
    color: #3a3a3c;
}
.sr-nav-badge.alert {
    background: #fde8e8;
    color: #c81e1e;
}
.sr-nav-badge.green {
    background: #def7ec;
    color: #03543f;
}
.sr-side-footer {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 20px;
    padding-top: 14px;
    border-top: 1px solid #e6e6e2;
}
.sr-avatar {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #e5e5ea;
    color: #1c1c1e;
    font-weight: 700;
    font-size: 0.78rem;
    display: flex;
    align-items: center;
    justify-content: center;
}

/* === REFERENSI EDITORIAL BARU (HALAMAN CAKUPAN 6 KATEGORI & HALAMAN CONFUSION MATRIX) === */
.sr-ed-hero {
    padding: 18px 4px 30px 4px;
}
.sr-ed-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #ffffff;
    border: 1px solid #e4e4e0;
    border-radius: 999px;
    padding: 6px 15px;
    font-size: 0.80rem;
    font-weight: 500;
    color: #27272a;
    margin-bottom: 22px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
}
.sr-ed-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #16a34a;
    display: inline-block;
}
.sr-ed-headline {
    font-size: 3.15rem;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.035em;
    color: #111111;
    max-width: 820px;
    margin: 0 0 20px 0;
}
.sr-ed-lead {
    font-size: 1.08rem;
    line-height: 1.6;
    color: #52525b;
    max-width: 650px;
    margin: 0 0 26px 0;
}
.sr-ed-cta-row {
    display: flex;
    align-items: center;
    gap: 20px;
    margin-bottom: 14px;
}
.sr-ed-btn-black {
    display: inline-block;
    background: #111111;
    color: #ffffff;
    font-weight: 600;
    font-size: 0.88rem;
    padding: 11px 22px;
    border-radius: 12px;
}
.sr-ed-link {
    font-size: 0.90rem;
    font-weight: 500;
    color: #18181b;
    text-decoration: underline;
    text-underline-offset: 4px;
}
.sr-ed-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    margin-top: 12px;
    margin-bottom: 18px;
}
.sr-ed-grid-2 {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 18px;
    margin-top: 12px;
    margin-bottom: 22px;
}
@media (max-width: 960px) {
    .sr-ed-grid-3,
    .sr-ed-grid-2 {
        grid-template-columns: 1fr;
    }
    .sr-ed-headline {
        font-size: 2.25rem;
    }
}
.sr-ed-card {
    background: #ffffff;
    border: 1px solid #e5e5e0;
    border-radius: 18px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border-color 0.15s ease;
}
.sr-ed-card:hover {
    border-color: #c4c4be;
}
.sr-ed-thumb {
    background: #efeee9;
    border-radius: 12px;
    position: relative;
    height: 195px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 16px;
    margin-bottom: 14px;
    overflow: hidden;
}
.sr-ed-thumb.tall {
    height: 310px;
    background: #f5f5f2;
}
.sr-ed-thumb img {
    max-height: 100%;
    max-width: 100%;
    object-fit: contain;
}
.sr-ed-year {
    position: absolute;
    top: 12px;
    right: 14px;
    font-size: 0.72rem;
    font-weight: 600;
    color: #8e8e93;
    letter-spacing: 0.03em;
}
.sr-ed-body {
    padding: 2px 6px 6px 6px;
}
.sr-ed-card-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #111111;
    margin: 0 0 3px 0;
}
.sr-ed-card-sub {
    font-size: 0.86rem;
    color: #71717a;
    margin: 0 0 10px 0;
    line-height: 1.45;
}
.sr-ed-card-detail {
    font-size: 0.80rem;
    color: #52525b;
    background: #f8f8f6;
    border-radius: 9px;
    padding: 9px 11px;
    margin-bottom: 12px;
    line-height: 1.45;
}
.sr-ed-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.sr-ed-tag {
    background: #f1f1ed;
    color: #3f3f46;
    font-size: 0.73rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 7px;
}
.sr-ed-foot-note {
    font-size: 0.80rem;
    color: #8e8e93;
    margin-top: 8px;
}

/* === REFERENSI 2: HERO BANNER GELAP DENGAN GRADIENT HEADLINE === */
.sr-hero {
    background: radial-gradient(circle at 50% 22%, #231d47 0%, #0d0c18 52%, #07070b 100%);
    border-radius: 22px;
    padding: 48px 32px 42px 32px;
    text-align: center;
    color: #ffffff;
    margin-bottom: 30px;
    border: 1px solid #1f1f2e;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.14);
}
.sr-hero-pill {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 999px;
    font-size: 0.80rem;
    font-weight: 500;
    color: #d4d4d8;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.14);
    margin-bottom: 18px;
}
.sr-hero-title {
    font-size: 3.0rem;
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.03em;
    margin: 0 auto 14px auto;
    color: #ffffff;
}
.sr-hero-gradient {
    background: linear-gradient(90deg, #818cf8 0%, #c084fc 52%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sr-hero-sub {
    font-size: 1.0rem;
    color: #a1a1aa;
    max-width: 620px;
    margin: 0 auto 22px auto;
    line-height: 1.55;
}
.sr-hero-cta {
    display: inline-block;
    background: #ffffff;
    color: #09090b;
    font-weight: 700;
    font-size: 0.86rem;
    padding: 10px 22px;
    border-radius: 12px;
    box-shadow: 0 0 25px rgba(129, 140, 248, 0.35);
}

/* === REFERENSI STEP 1 OF 3: 1 KARTU UTAMA KAMERA + SPLIT 2 KARTU DI BAWAHNYA === */
.sr-step-header-wrap {
    max-width: 780px;
    margin: 8px auto 18px auto;
}
.sr-step-eyebrow {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #8e8e93;
    margin-bottom: 6px;
}
.sr-step-main-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #111111;
    letter-spacing: -0.02em;
    margin: 0 0 4px 0;
}
.sr-step-main-sub {
    font-size: 0.94rem;
    color: #71717a;
    margin: 0;
}

.st-key-card_camera_primary {
    background: #ffffff !important;
    border: 1.5px solid #18181b !important;
    border-radius: 18px !important;
    padding: 24px 26px !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.04) !important;
    margin-bottom: 6px !important;
}
.st-key-card_upload_left,
.st-key-card_tester_right {
    background: #ffffff !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 18px !important;
    padding: 22px 24px !important;
    height: 100% !important;
}
.sr-card-head-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
}
.sr-card-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #111111;
}
.sr-badge-fastest {
    background: #111111;
    color: #ffffff;
    font-size: 0.73rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 999px;
}
.sr-card-foot {
    font-size: 0.80rem;
    color: #71717a;
    line-height: 1.45;
    margin-top: 8px;
}
.sr-or-line {
    display: flex;
    align-items: center;
    text-align: center;
    margin: 18px 0;
    color: #a1a1aa;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
}
.sr-or-line::before,
.sr-or-line::after {
    content: "";
    flex: 1;
    border-bottom: 1px solid #e5e5e0;
}
.sr-or-line:not(:empty)::before {
    margin-right: 14px;
}
.sr-or-line:not(:empty)::after {
    margin-left: 14px;
}
.sr-trust-strip {
    border-top: 1px solid #e5e5e0;
    margin-top: 22px;
    padding-top: 16px;
    margin-bottom: 26px;
}
.sr-trust-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    font-size: 0.80rem;
    color: #52525b;
    margin-bottom: 12px;
}
@media (max-width: 768px) {
    .sr-trust-grid {
        grid-template-columns: 1fr;
    }
}
.sr-trust-legal {
    text-align: center;
    font-size: 0.76rem;
    color: #71717a;
}

/* === REFERENSI 1: WORKSPACE GELAP (KARTU PUTIH DI KIRI + 3 STEP DI KANAN) === */
.sr-work-shell {
    background: #0b0b0c;
    border-radius: 24px;
    padding: 32px 32px 28px 32px;
    color: #ffffff;
    border: 1px solid #1f1f22;
    margin-bottom: 22px;
}
.sr-work-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
}
.sr-pill-green {
    display: inline-block;
    background: #0d2818;
    color: #4ade80;
    border: 1px solid #164e2e;
    padding: 4px 13px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.sr-pill-mode {
    display: inline-block;
    background: #141416;
    color: #e4e4e7;
    border: 1px solid #27272a;
    padding: 6px 14px;
    border-radius: 10px;
    font-size: 0.82rem;
    font-weight: 500;
}
.sr-work-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 6px 0;
    letter-spacing: -0.02em;
}
.sr-work-sub {
    font-size: 0.94rem;
    color: #a1a1aa;
    margin: 0 0 24px 0;
}
.sr-work-grid {
    display: grid;
    grid-template-columns: 1.08fr 1fr;
    gap: 20px;
    align-items: stretch;
}
@media (max-width: 900px) {
    .sr-work-grid {
        grid-template-columns: 1fr;
    }
}
.sr-white-card {
    background: #ffffff;
    color: #111111;
    border-radius: 18px;
    padding: 22px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.sr-white-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    margin-bottom: 14px;
}
.sr-file-name {
    font-size: 0.84rem;
    color: #71717a;
    font-weight: 500;
}
.sr-sync-status {
    font-size: 0.83rem;
    color: #16a34a;
    font-weight: 600;
    margin-top: 2px;
}
.sr-black-chip {
    background: #111111;
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 9px;
}
.sr-bar-dark {
    height: 11px;
    width: 66%;
    background: #18181b;
    border-radius: 99px;
    margin-bottom: 9px;
}
.sr-bar-light {
    height: 7px;
    width: 92%;
    background: #f1f1f4;
    border-radius: 99px;
    margin-bottom: 7px;
}
.sr-preview-well {
    background: #f3f1ff;
    border-radius: 13px;
    padding: 12px;
    margin-top: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 195px;
    overflow: hidden;
}
.sr-preview-well img {
    max-height: 210px;
    width: auto;
    max-width: 100%;
    border-radius: 10px;
    object-fit: contain;
}
.sr-step-stack {
    display: flex;
    flex-direction: column;
    gap: 12px;
    justify-content: space-between;
}
.sr-step-card {
    background: #111113;
    border: 1px solid #232329;
    border-radius: 15px;
    padding: 16px 18px;
}
.sr-step-card.emerald {
    background: #0c2318;
    border: 1px solid #1d4d32;
}
.sr-step-card.amber {
    background: #271c09;
    border: 1px solid #6b4c1b;
}
.sr-step-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 4px;
}
.sr-step-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #ffffff;
}
.sr-step-meta {
    font-size: 0.78rem;
    color: #a1a1aa;
}
.sr-step-desc {
    font-size: 0.84rem;
    color: #9ca3af;
    line-height: 1.45;
}

/* === REFERENSI 3: KARTU BENTO 4 METRIK HORIZONTAL (TIMER STYLE) === */
.sr-bento-shell {
    background: #0e0e10;
    border-radius: 24px;
    padding: 38px 28px 32px 28px;
    text-align: center;
    color: #ffffff;
    border: 1px solid #222226;
    margin: 22px 0;
}
.sr-bento-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #18181b;
    border: 1px solid #27272a;
    color: #e4e4e7;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-bottom: 14px;
}
.sr-dot-yellow {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #eab308;
    display: inline-block;
}
.sr-bento-heading {
    font-size: 1.85rem;
    font-weight: 700;
    color: #ffffff;
    max-width: 560px;
    margin: 0 auto 24px auto;
    line-height: 1.22;
}
.sr-bento-boxes {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    max-width: 760px;
    margin: 0 auto 22px auto;
}
@media (max-width: 768px) {
    .sr-bento-boxes {
        grid-template-columns: repeat(2, 1fr);
    }
}
.sr-stat-tile {
    background: #18181b;
    border: 1px solid #26262b;
    border-radius: 15px;
    padding: 18px 12px;
}
.sr-stat-val {
    font-size: 1.45rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 4px;
}
.sr-stat-lbl {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #71717a;
}
.sr-bento-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    max-width: 660px;
    margin: 0 auto 10px auto;
    background: #161619;
    border: 1px solid #27272a;
    border-radius: 12px;
    padding: 10px 14px;
}
.sr-bento-bar-text {
    font-size: 0.84rem;
    color: #a1a1aa;
    text-align: left;
}
.sr-bento-bar-btn {
    background: #ffffff;
    color: #111111;
    font-size: 0.80rem;
    font-weight: 700;
    padding: 8px 16px;
    border-radius: 9px;
    white-space: nowrap;
}
.sr-bento-foot {
    font-size: 0.76rem;
    color: #71717a;
}

/* === REFERENSI 5: SPLIT CARD 50/50 (KIRI PUTIH FORM/TINDAKAN — KANAN HITAM QUOTE DAMPAK) === */
.sr-split-shell {
    display: grid;
    grid-template-columns: 1fr 1fr;
    border-radius: 22px;
    overflow: hidden;
    border: 1px solid #e4e4e0;
    margin-top: 22px;
    background: #ffffff;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05);
}
@media (max-width: 900px) {
    .sr-split-shell {
        grid-template-columns: 1fr;
    }
}
.sr-split-left {
    background: #ffffff;
    color: #111111;
    padding: 36px 34px;
}
.sr-split-logo {
    width: 38px;
    height: 38px;
    border-radius: 9px;
    overflow: hidden;
    margin-bottom: 20px;
    box-shadow: 0 2px 6px rgba(11, 51, 48, 0.18);
}
.sr-split-logo img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.sr-split-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #111111;
    margin: 0 0 4px 0;
}
.sr-split-sub {
    font-size: 0.86rem;
    color: #71717a;
    margin-bottom: 20px;
}
.sr-field-lbl {
    font-size: 0.78rem;
    font-weight: 600;
    color: #27272a;
    margin-bottom: 6px;
}
.sr-field-box {
    border: 1px solid #e4e4e7;
    border-radius: 10px;
    padding: 11px 14px;
    font-size: 0.85rem;
    color: #27272a;
    background: #fafafa;
    margin-bottom: 14px;
    line-height: 1.5;
}
.sr-btn-black-full {
    display: block;
    width: 100%;
    text-align: center;
    background: #111111;
    color: #ffffff;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 11px 16px;
    border-radius: 10px;
    margin: 14px 0 12px 0;
}
.sr-or-divider {
    text-align: center;
    font-size: 0.72rem;
    color: #a1a1aa;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 10px 0;
}
.sr-btn-outline-full {
    display: block;
    width: 100%;
    text-align: center;
    background: #ffffff;
    color: #111111;
    border: 1px solid #e4e4e7;
    font-weight: 600;
    font-size: 0.84rem;
    padding: 10px 16px;
    border-radius: 10px;
}
.sr-split-right {
    background: #0b0b0c;
    color: #ffffff;
    padding: 40px 36px;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    min-height: 380px;
}
.sr-quote-text {
    font-size: 1.32rem;
    font-weight: 700;
    line-height: 1.38;
    color: #ffffff;
    margin-bottom: 14px;
    letter-spacing: -0.01em;
}
.sr-quote-author {
    font-size: 0.83rem;
    color: #a1a1aa;
}
.sr-side-footer-name {
    font-weight: 700;
    font-size: 0.86rem;
    color: #111111;
}
.sr-side-footer-sub {
    font-size: 0.75rem;
    color: #71717a;
}

/* ============================================================================
   GAYA TOMBOL & HOVER KONSISTEN DI MODE TERANG (DEFAULT)
   ============================================================================ */
.stMain .stButton button[kind="primary"],
.stMain button[data-testid="stBaseButton-primary"] {
    background-color: #111111 !important;
    color: #ffffff !important;
    border: 1px solid #111111 !important;
    font-weight: 700 !important;
    transition: background-color 0.18s ease, border-color 0.18s ease, color 0.18s ease !important;
}
.stMain .stButton button[kind="primary"] *,
.stMain button[data-testid="stBaseButton-primary"] * {
    color: #ffffff !important;
}
.stMain .stButton button[kind="primary"]:hover,
.stMain .stButton button[kind="primary"]:focus,
.stMain .stButton button[kind="primary"]:focus-visible,
.stMain .stButton button[kind="primary"]:active,
.stMain button[data-testid="stBaseButton-primary"]:hover,
.stMain button[data-testid="stBaseButton-primary"]:focus,
.stMain button[data-testid="stBaseButton-primary"]:focus-visible {
    background-color: #16a34a !important;
    border-color: #15803d !important;
    color: #ffffff !important;
}
.stMain .stButton button[kind="primary"]:hover *,
.stMain .stButton button[kind="primary"]:focus *,
.stMain .stButton button[kind="primary"]:focus-visible *,
.stMain .stButton button[kind="primary"]:active *,
.stMain button[data-testid="stBaseButton-primary"]:hover *,
.stMain button[data-testid="stBaseButton-primary"]:focus * {
    color: #ffffff !important;
}
.stMain .stButton button[kind="primary"]:disabled,
.stMain button[data-testid="stBaseButton-primary"]:disabled {
    background-color: #e4e4e7 !important;
    border-color: #d4d4d8 !important;
    color: #71717a !important;
    opacity: 1 !important;
}
.stMain .stButton button[kind="primary"]:disabled *,
.stMain button[data-testid="stBaseButton-primary"]:disabled * {
    color: #71717a !important;
}

.stMain .stButton button[kind="secondary"],
.stMain button[data-testid="stBaseButton-secondary"],
[data-testid="stFileUploaderDropzone"] button {
    background-color: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #d4d4d8 !important;
    font-weight: 600 !important;
    transition: background-color 0.18s ease, border-color 0.18s ease, color 0.18s ease !important;
}
.stMain .stButton button[kind="secondary"] *,
.stMain button[data-testid="stBaseButton-secondary"] *,
[data-testid="stFileUploaderDropzone"] button * {
    color: #111111 !important;
}
.stMain .stButton button[kind="secondary"]:hover,
.stMain .stButton button[kind="secondary"]:focus,
.stMain .stButton button[kind="secondary"]:focus-visible,
.stMain .stButton button[kind="secondary"]:active,
.stMain button[data-testid="stBaseButton-secondary"]:hover,
.stMain button[data-testid="stBaseButton-secondary"]:focus,
.stMain button[data-testid="stBaseButton-secondary"]:focus-visible,
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stFileUploaderDropzone"] button:focus,
[data-testid="stFileUploaderDropzone"] button:focus-visible {
    background-color: #f4f4f5 !important;
    border-color: #18181b !important;
    color: #111111 !important;
}
.stMain .stButton button[kind="secondary"]:hover *,
.stMain .stButton button[kind="secondary"]:focus *,
.stMain .stButton button[kind="secondary"]:focus-visible *,
.stMain .stButton button[kind="secondary"]:active *,
.stMain button[data-testid="stBaseButton-secondary"]:hover *,
.stMain button[data-testid="stBaseButton-secondary"]:focus *,
[data-testid="stFileUploaderDropzone"] button:hover *,
[data-testid="stFileUploaderDropzone"] button:focus * {
    color: #111111 !important;
}

/* ============================================================================
   FITUR DARK MODE & ANIMASI TRANSISI EXPANDING CIRCLE (VIEW TRANSITION API)
   ============================================================================ */
::view-transition-old(root),
::view-transition-new(root) {
    animation: none;
    mix-blend-mode: normal;
}
::view-transition-old(root) {
    z-index: 1;
}
::view-transition-new(root) {
    z-index: 9999;
}

:root[data-sr-theme="dark"],
:root[data-sr-theme="dark"] body,
:root[data-sr-theme="dark"] .stApp {
    background-color: #09090b !important;
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] header[data-testid="stHeader"] {
    background-color: rgba(9, 9, 11, 0.82) !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] {
    background-color: #111114 !important;
    border-right: 1px solid #232329 !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] * {
    border-color: #27272a;
}
:root[data-sr-theme="dark"] .sr-side-brand,
:root[data-sr-theme="dark"] .sr-side-footer {
    border-color: #27272a !important;
}
:root[data-sr-theme="dark"] .sr-side-title,
:root[data-sr-theme="dark"] .sr-side-footer-name {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] .sr-side-footer-sub,
:root[data-sr-theme="dark"] .sr-side-section {
    color: #a1a1aa !important;
}
:root[data-sr-theme="dark"] .sr-avatar {
    background: #27272a !important;
    color: #4ade80 !important;
}

/* Tombol Sidebar di Mode Gelap + Hover Kontras Tinggi */
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"] {
    background-color: transparent !important;
    color: #d4d4d8 !important;
    border: 1px solid transparent !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"] * {
    color: #d4d4d8 !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:focus,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:focus-visible,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:active {
    background-color: #1f222a !important;
    color: #ffffff !important;
    border-color: #323644 !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover *,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:focus *,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:focus-visible *,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="secondary"]:active * {
    color: #ffffff !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background-color: #162a1f !important;
    color: #4ade80 !important;
    border-left: 3.5px solid #4ade80 !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"] * {
    color: #4ade80 !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"]:focus,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"]:focus-visible {
    background-color: #1d3829 !important;
    color: #86efac !important;
    border-left: 3.5px solid #86efac !important;
}
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover *,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"]:focus *,
:root[data-sr-theme="dark"] section[data-testid="stSidebar"] .stButton button[kind="primary"]:focus-visible * {
    color: #86efac !important;
}

/* Tombol Area Utama (Primary, Secondary & Tombol Upload) di Mode Gelap + Hover Kontras Tinggi */
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"],
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"] {
    background-color: #22c55e !important;
    color: #052e16 !important;
    border: 1px solid #16a34a !important;
    font-weight: 700 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"] *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"] * {
    color: #052e16 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:hover,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:focus,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:focus-visible,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:active,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"]:hover,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"]:focus,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"]:focus-visible {
    background-color: #4ade80 !important;
    border-color: #86efac !important;
    color: #052e16 !important;
    box-shadow: 0 4px 16px rgba(74, 222, 128, 0.25) !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:hover *,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:focus *,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:focus-visible *,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:active *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"]:hover *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"]:focus * {
    color: #052e16 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:disabled,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"]:disabled {
    background-color: #18181f !important;
    border-color: #2e2e38 !important;
    color: #71717a !important;
    opacity: 1 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="primary"]:disabled *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-primary"]:disabled * {
    color: #71717a !important;
}

:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"],
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"],
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button {
    background-color: #1e2028 !important;
    color: #f4f4f5 !important;
    border: 1px solid #3f3f46 !important;
    font-weight: 600 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"] *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"] *,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button * {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:hover,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:focus,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:focus-visible,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:active,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:hover,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:focus,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:focus-visible,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:active,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button:hover,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button:focus,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button:focus-visible,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button:active {
    background-color: #292d38 !important;
    border-color: #4ade80 !important;
    color: #4ade80 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:hover *,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:focus *,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:focus-visible *,
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:active *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:hover *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:focus *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:focus-visible *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:active *,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button:hover *,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button:focus *,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] button:focus-visible * {
    color: #4ade80 !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:disabled,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:disabled {
    background-color: #141419 !important;
    border-color: #27272a !important;
    color: #52525b !important;
}
:root[data-sr-theme="dark"] .stMain .stButton button[kind="secondary"]:disabled *,
:root[data-sr-theme="dark"] .stMain button[data-testid="stBaseButton-secondary"]:disabled * {
    color: #52525b !important;
}

/* Dropzone File Uploader & Selectbox (React Aria Streamlit 1.66) di Mode Gelap */
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] {
    background-color: #16171d !important;
    border: 1.5px dashed #3f3f46 !important;
    color: #e4e4e7 !important;
}
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"]:hover {
    border-color: #4ade80 !important;
    background-color: #1a1c24 !important;
}
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzoneInstructions"],
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzoneInstructions"] *,
:root[data-sr-theme="dark"] [data-testid="stFileUploaderDropzone"] small {
    color: #a1a1aa !important;
}
:root[data-sr-theme="dark"] [data-testid="stFileUploaderFile"],
:root[data-sr-theme="dark"] [data-testid="stFileUploaderFile"] * {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stSelectbox"] div:has(input),
:root[data-sr-theme="dark"] [data-testid="stSelectbox"] .e1oobldh0 {
    background-color: #1e2028 !important;
    border-color: #3f3f46 !important;
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stSelectbox"] div:has(input):hover,
:root[data-sr-theme="dark"] [data-testid="stSelectbox"] .e1oobldh0:hover {
    border-color: #4ade80 !important;
}
:root[data-sr-theme="dark"] [data-testid="stSelectbox"] input,
:root[data-sr-theme="dark"] [data-testid="stSelectbox"] button,
:root[data-sr-theme="dark"] [data-testid="stSelectbox"] svg {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stSelectboxVirtualDropdown"],
:root[data-sr-theme="dark"] [data-testid="stSelectboxVirtualDropdown"] ul,
:root[data-sr-theme="dark"] [data-testid="stSelectboxVirtualDropdown"] [role="option"] {
    background-color: #181a22 !important;
    color: #f4f4f5 !important;
    border-color: #2e3240 !important;
}
:root[data-sr-theme="dark"] [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered] [data-item-hl],
:root[data-sr-theme="dark"] [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused] [data-item-hl],
:root[data-sr-theme="dark"] [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover [data-item-hl] {
    background-color: #272b38 !important;
    color: #4ade80 !important;
}

:root[data-sr-theme="dark"] div[data-testid="stHeadingWithActionElements"] h1 {
    color: #a1a1aa !important;
}

/* Kartu & Tipografi Halaman di Mode Gelap */
:root[data-sr-theme="dark"] .sr-ed-headline,
:root[data-sr-theme="dark"] .sr-step-main-title,
:root[data-sr-theme="dark"] .sr-card-title,
:root[data-sr-theme="dark"] .sr-ed-card-title,
:root[data-sr-theme="dark"] .sr-split-title {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] .sr-ed-lead,
:root[data-sr-theme="dark"] .sr-step-main-sub,
:root[data-sr-theme="dark"] .sr-card-foot,
:root[data-sr-theme="dark"] .sr-ed-card-sub,
:root[data-sr-theme="dark"] .sr-split-sub,
:root[data-sr-theme="dark"] .sr-trust-grid,
:root[data-sr-theme="dark"] .sr-trust-legal {
    color: #a1a1aa !important;
}
:root[data-sr-theme="dark"] .sr-ed-pill {
    background: #141418 !important;
    border-color: #27272a !important;
    color: #e4e4e7 !important;
}
:root[data-sr-theme="dark"] .sr-ed-btn-black,
:root[data-sr-theme="dark"] .sr-badge-fastest,
:root[data-sr-theme="dark"] .sr-btn-black-full {
    background: #22c55e !important;
    color: #052e16 !important;
}
:root[data-sr-theme="dark"] .sr-ed-link {
    color: #4ade80 !important;
}
:root[data-sr-theme="dark"] .st-key-card_camera_primary {
    background: #121215 !important;
    border-color: #3f3f46 !important;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.45) !important;
}
:root[data-sr-theme="dark"] .st-key-card_upload_left,
:root[data-sr-theme="dark"] .st-key-card_tester_right,
:root[data-sr-theme="dark"] .sr-ed-card {
    background: #121215 !important;
    border-color: #27272a !important;
}
:root[data-sr-theme="dark"] .sr-ed-card:hover {
    border-color: #52525b !important;
}
:root[data-sr-theme="dark"] .sr-ed-thumb {
    background: #1a1a1f !important;
}
:root[data-sr-theme="dark"] .sr-ed-thumb.tall {
    background: #18181c !important;
}
:root[data-sr-theme="dark"] .sr-ed-card-detail {
    background: #1a1a20 !important;
    color: #d4d4d8 !important;
}
:root[data-sr-theme="dark"] .sr-ed-tag {
    background: #232329 !important;
    color: #e4e4e7 !important;
}
:root[data-sr-theme="dark"] .sr-or-line::before,
:root[data-sr-theme="dark"] .sr-or-line::after,
:root[data-sr-theme="dark"] .sr-trust-strip {
    border-color: #27272a !important;
}
:root[data-sr-theme="dark"] .sr-white-card {
    background: #16161a !important;
    color: #f4f4f5 !important;
    border: 1px solid #27272a !important;
}
:root[data-sr-theme="dark"] .sr-bar-dark {
    background: #e4e4e7 !important;
}
:root[data-sr-theme="dark"] .sr-bar-light {
    background: #27272a !important;
}
:root[data-sr-theme="dark"] .sr-preview-well {
    background: #1f1f26 !important;
}
:root[data-sr-theme="dark"] .sr-split-shell {
    background: #121215 !important;
    border-color: #27272a !important;
}
:root[data-sr-theme="dark"] .sr-split-left {
    background: #141418 !important;
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] .sr-field-lbl {
    color: #d4d4d8 !important;
}
:root[data-sr-theme="dark"] .sr-field-box {
    background: #1c1c22 !important;
    border-color: #2e2e36 !important;
    color: #e4e4e7 !important;
}
:root[data-sr-theme="dark"] .sr-btn-outline-full {
    background: #1c1c22 !important;
    border-color: #3f3f46 !important;
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stExpander"] {
    background-color: #121215 !important;
    border-color: #27272a !important;
}
:root[data-sr-theme="dark"] [data-testid="stExpander"] summary,
:root[data-sr-theme="dark"] [data-testid="stExpander"] summary * {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] label[data-testid="stWidgetLabel"] p {
    color: #e4e4e7 !important;
}

/* ============================================================================
   GAYA CHAT 'TANYA SORTARA' (MODE TERANG & MODE GELAP)
   ============================================================================ */
[data-testid="stChatMessage"] {
    border-radius: 16px !important;
    padding: 14px 18px !important;
    border: 1px solid #e5e5e0 !important;
    background-color: #ffffff !important;
    margin-bottom: 10px !important;
}
[data-testid="stButtonGroup"] button {
    border-radius: 999px !important;
    border-color: #d4d4d8 !important;
    background-color: #ffffff !important;
    color: #18181b !important;
    font-weight: 500 !important;
}
[data-testid="stButtonGroup"] button:hover {
    border-color: #16a34a !important;
    background-color: #f0fdf4 !important;
    color: #14532d !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatMessage"] {
    background-color: #141418 !important;
    border: 1px solid #27272a !important;
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatMessageContent"],
:root[data-sr-theme="dark"] [data-testid="stChatMessageContent"] p,
:root[data-sr-theme="dark"] [data-testid="stChatMessageContent"] li,
:root[data-sr-theme="dark"] [data-testid="stChatMessageContent"] strong,
:root[data-sr-theme="dark"] [data-testid="stChatMessageContent"] h3 {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stBottom"],
:root[data-sr-theme="dark"] [data-testid="stBottomBlockContainer"] {
    background-color: #09090b !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatInput"],
:root[data-sr-theme="dark"] [data-testid="stChatInput"] div {
    background-color: #16171d !important;
    border-color: #3f3f46 !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatInput"]:focus-within,
:root[data-sr-theme="dark"] [data-testid="stChatInput"] div:focus-within {
    border-color: #4ade80 !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatInputTextArea"] {
    color: #f4f4f5 !important;
    caret-color: #4ade80 !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatInputTextArea"]::placeholder {
    color: #a1a1aa !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatInputSubmitButton"] {
    color: #4ade80 !important;
}
:root[data-sr-theme="dark"] [data-testid="stChatInputSubmitButton"]:hover {
    background-color: #272b38 !important;
    color: #86efac !important;
}
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button {
    background-color: #181a22 !important;
    border-color: #3f3f46 !important;
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button * {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button:hover,
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button:focus,
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button:focus-visible,
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button[data-hovered],
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button[data-focus-visible] {
    background-color: #272b38 !important;
    border-color: #4ade80 !important;
    color: #4ade80 !important;
}
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button:hover *,
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button:focus *,
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button[data-hovered] *,
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button[data-focus-visible] * {
    color: #4ade80 !important;
}
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button[data-selected] {
    background-color: #162a1f !important;
    border-color: #4ade80 !important;
    color: #86efac !important;
}
:root[data-sr-theme="dark"] [data-testid="stButtonGroup"] button[data-selected] * {
    color: #86efac !important;
}
:root[data-sr-theme="dark"] [data-testid="stCaptionContainer"],
:root[data-sr-theme="dark"] [data-testid="stCaptionContainer"] * {
    color: #a1a1aa !important;
}

/* ============================================================================
   OPTIMASI RESPONSIVE MULTI-DEVICE (DESKTOP, TABLET, DAN MOBILE)
   ============================================================================ */
html, body, .stApp {
    overflow-x: hidden !important;
}

@media (max-width: 1024px) {
    .block-container {
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
        padding-top: 1.2rem !important;
    }
    .sr-ed-grid-3 {
        grid-template-columns: repeat(2, 1fr);
        gap: 14px;
    }
    .sr-hero {
        padding: 36px 24px 32px 24px;
    }
    .sr-hero-title {
        font-size: clamp(1.85rem, 4.5vw, 2.55rem);
    }
    .sr-ed-headline {
        font-size: clamp(1.9rem, 4.5vw, 2.6rem);
    }
    .sr-work-shell {
        padding: 24px 20px;
    }
    .sr-split-left,
    .sr-split-right {
        padding: 28px 24px;
    }
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        padding-top: 0.85rem !important;
        padding-bottom: 2.5rem !important;
    }
    .sr-hero {
        padding: 28px 18px 24px 18px;
        border-radius: 18px;
        margin-bottom: 20px;
    }
    .sr-hero-pill {
        font-size: 0.72rem;
        padding: 5px 12px;
        margin-bottom: 12px;
    }
    .sr-hero-title {
        font-size: clamp(1.55rem, 6vw, 2.05rem);
        line-height: 1.16;
    }
    .sr-hero-sub {
        font-size: 0.88rem;
        margin-bottom: 18px;
    }
    .sr-step-main-title {
        font-size: clamp(1.32rem, 5vw, 1.6rem);
    }
    .sr-step-main-sub {
        font-size: 0.85rem;
    }
    .st-key-card_camera_primary,
    .st-key-card_upload_left,
    .st-key-card_tester_right {
        padding: 16px 15px !important;
        border-radius: 15px !important;
    }
    .sr-card-head-row {
        flex-wrap: wrap;
        gap: 8px;
    }
    .sr-ed-hero {
        padding: 10px 2px 20px 2px;
    }
    .sr-ed-headline {
        font-size: clamp(1.6rem, 6vw, 2.1rem);
        line-height: 1.14;
    }
    .sr-ed-lead {
        font-size: 0.92rem;
        margin-bottom: 18px;
    }
    .sr-ed-cta-row {
        flex-wrap: wrap;
        gap: 12px;
    }
    .sr-ed-grid-3,
    .sr-ed-grid-2 {
        grid-template-columns: 1fr;
        gap: 14px;
    }
    .sr-ed-thumb.tall {
        height: 220px;
    }
    .sr-work-shell {
        padding: 20px 16px;
        border-radius: 18px;
    }
    .sr-work-top {
        flex-wrap: wrap;
        gap: 8px;
    }
    .sr-work-title {
        font-size: 1.35rem;
    }
    .sr-white-card {
        padding: 16px;
    }
    .sr-white-head {
        flex-wrap: wrap;
        gap: 8px;
    }
    .sr-bento-shell {
        padding: 26px 16px 22px 16px;
        border-radius: 18px;
    }
    .sr-bento-heading {
        font-size: 1.38rem;
    }
    .sr-bento-boxes {
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
    }
    .sr-bento-bar {
        flex-direction: column;
        align-items: stretch;
        text-align: center;
    }
    .sr-bento-bar-text {
        text-align: center;
    }
    .sr-split-left,
    .sr-split-right {
        padding: 22px 18px;
        min-height: auto;
    }
    .sr-quote-text {
        font-size: 1.1rem;
    }
}

@media (max-width: 480px) {
    .block-container {
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
    }
    .sr-bento-boxes {
        grid-template-columns: 1fr 1fr;
        gap: 8px;
    }
    .sr-stat-val {
        font-size: 1.2rem;
    }
    .sr-ed-thumb {
        height: 165px;
    }
}

/* ============================================================================
   GAYA HALAMAN LIVE SCANNING (MODE TERANG, MODE GELAP & RESPONSIF)
   ============================================================================ */
@keyframes srLivePulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.84); }
}
.sr-live-dot-pulse {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22c55e;
    display: inline-block;
    animation: srLivePulse 1.6s ease-in-out infinite;
}
.sr-live-card {
    background: #ffffff;
    border: 1px solid #e5e5e0;
    border-radius: 18px;
    padding: 20px 22px;
    margin-top: 14px;
    margin-bottom: 12px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.04);
}
.sr-live-card-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #71717a;
    margin-bottom: 12px;
}
.sr-live-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-bottom: 14px;
}
.sr-live-metric {
    background: #f8f8f6;
    border: 1px solid #ecece8;
    border-radius: 14px;
    padding: 14px 16px;
}
.sr-live-metric-lbl {
    font-size: 0.74rem;
    font-weight: 600;
    color: #71717a;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
}
.sr-live-metric-val {
    font-size: 1.32rem;
    font-weight: 800;
    color: #111111;
    line-height: 1.2;
}
.sr-live-metric-sub {
    font-size: 0.80rem;
    color: #52525b;
    margin-top: 4px;
    line-height: 1.4;
}
.sr-live-bin-row {
    display: flex;
    align-items: center;
    gap: 10px;
}
.sr-live-bin-row img {
    width: 34px;
    height: 34px;
    object-fit: contain;
    flex-shrink: 0;
}
.sr-live-conf-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: #e4e4e7;
    overflow: hidden;
    margin-top: 8px;
    margin-bottom: 4px;
}
.sr-live-conf-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}
.sr-live-explain {
    background: #f8f8f6;
    border: 1px solid #ecece8;
    border-radius: 12px;
    padding: 14px 16px;
    font-size: 0.88rem;
    line-height: 1.55;
    color: #27272a;
}
.sr-live-waiting {
    background: #ffffff;
    border: 1px dashed #d4d4d8;
    border-radius: 16px;
    padding: 20px 22px;
    margin-top: 14px;
    margin-bottom: 10px;
}
.sr-live-waiting-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #18181b;
    margin-bottom: 4px;
}
.sr-live-waiting-sub {
    font-size: 0.86rem;
    color: #71717a;
    line-height: 1.5;
}
:root[data-sr-theme="dark"] .sr-live-card {
    background: #121215 !important;
    border-color: #27272a !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.4) !important;
}
:root[data-sr-theme="dark"] .sr-live-card-eyebrow,
:root[data-sr-theme="dark"] .sr-live-metric-lbl,
:root[data-sr-theme="dark"] .sr-live-waiting-sub {
    color: #a1a1aa !important;
}
:root[data-sr-theme="dark"] .sr-live-metric,
:root[data-sr-theme="dark"] .sr-live-explain {
    background: #1a1a20 !important;
    border-color: #2e2e36 !important;
    color: #e4e4e7 !important;
}
:root[data-sr-theme="dark"] .sr-live-metric-val,
:root[data-sr-theme="dark"] .sr-live-waiting-title {
    color: #f4f4f5 !important;
}
:root[data-sr-theme="dark"] .sr-live-metric-sub {
    color: #d4d4d8 !important;
}
:root[data-sr-theme="dark"] .sr-live-conf-track {
    background: #27272a !important;
}
:root[data-sr-theme="dark"] .sr-live-waiting {
    background: #121215 !important;
    border-color: #3f3f46 !important;
}
@media (max-width: 768px) {
    .sr-live-grid {
        grid-template-columns: 1fr;
        gap: 10px;
    }
    .sr-live-card {
        padding: 16px;
    }
}
</style>
"""
)

@st.cache_data(max_entries=2)
def load_evaluation_report(path_str: str, mtime_ns: int) -> dict | None:
    """Memuat JSON laporan evaluasi sekali per perubahan file."""
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt_id_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


# Muat data evaluasi untuk ditampilkan di Sidebar & Halaman Evaluasi
eval_report_path = DEFAULT_MODEL_PATH.parent / "evaluation_report.json"
cm_image_path = DEFAULT_MODEL_PATH.parent / "confusion_matrix.png"
history_image_path = DEFAULT_MODEL_PATH.parent / "training_history.png"
test_acc_pct = "92.4%"
test_acc_precise_pct = "92,44%"
total_images_count = 1500
train_count = 1050
val_count = 225
test_count = 225
correct_test_count = 208
per_class_avg_count = 250
eval_data_obj: dict | None = None
if eval_report_path.exists():
    eval_data_obj = load_evaluation_report(str(eval_report_path), eval_report_path.stat().st_mtime_ns)
    if eval_data_obj is not None:
        try:
            acc_val = float(eval_data_obj["test_metrics"]["overall_accuracy"])
            test_acc_pct = f"{acc_val * 100:.1f}%"
            test_acc_precise_pct = f"{acc_val * 100:.2f}%".replace(".", ",")
            ds_sum = eval_data_obj.get("dataset_summary", {})
            total_images_count = int(ds_sum.get("total_images", total_images_count))
            train_count = int(ds_sum.get("train_count", train_count))
            val_count = int(ds_sum.get("val_count", val_count))
            test_count = int(ds_sum.get("test_count", test_count))
            per_cls = ds_sum.get("per_class_counts", {})
            if per_cls:
                per_class_avg_count = round(sum(int(v) for v in per_cls.values()) / max(1, len(per_cls)))
            cm_rows = eval_data_obj["test_metrics"].get("confusion_matrix", [])
            if cm_rows:
                correct_test_count = sum(int(cm_rows[i][i]) for i in range(len(cm_rows)))
        except Exception:
            pass

total_images_str = _fmt_id_int(total_images_count)
train_count_str = _fmt_id_int(train_count)
val_count_str = _fmt_id_int(val_count)
test_count_str = _fmt_id_int(test_count)
correct_test_str = _fmt_id_int(correct_test_count)
per_class_avg_str = _fmt_id_int(per_class_avg_count)

# === REFERENSI 4: SIDEBAR STUDIO MINIMALIS DENGAN NAVIGASI MULTI-HALAMAN ===
sortara_logo_uri = get_sortara_logo_uri()
logo_img_html = (
    f'<img src="{sortara_logo_uri}" alt="Logo SORTARA" />'
    if sortara_logo_uri
    else "S"
)

with st.sidebar:
    _SIDEBAR_BRAND_THEME_SWITCH(
        key="sidebar_brand_switch",
        data={
            "logo_uri": sortara_logo_uri or "",
            "active_page": st.session_state["active_page"],
        },
    )
    st.html('<div class="sr-side-section">Workspace</div>')

    if st.button(
        "Live Scanning",
        key="nav_live_scan",
        icon=":material/center_focus_strong:",
        type="primary" if st.session_state["active_page"] == "live_scan" else "secondary",
        width="stretch",
    ):
        live_session_obj = st.session_state.get("live_scan_session")
        if isinstance(live_session_obj, LiveScanSession):
            live_session_obj.reset()
        st.session_state["live_scan_snapshot"] = None
        st.session_state["active_page"] = "live_scan"
        st.rerun()

    if st.button(
        "Klasifikasi foto",
        key="nav_classify",
        icon=":material/folder_open:",
        type="primary" if st.session_state["active_page"] == "classify" else "secondary",
        width="stretch",
    ):
        st.session_state["active_page"] = "classify"
        st.rerun()

    if st.button(
        "Cakupan 6 kategori & tong",
        key="nav_categories",
        icon=":material/delete_sweep:",
        type="primary" if st.session_state["active_page"] == "categories" else "secondary",
        width="stretch",
    ):
        st.session_state["active_page"] = "categories"
        st.rerun()

    if st.button(
        "Tanya Tara",
        key="nav_chat",
        icon=":material/forum:",
        type="primary" if st.session_state["active_page"] == "chat" else "secondary",
        width="stretch",
    ):
        st.session_state["active_page"] = "chat"
        st.rerun()

    st.html('<div class="sr-side-section">Insights</div>')

    if st.button(
        "Confusion Matrix & Evaluasi",
        key="nav_evaluation",
        icon=":material/bar_chart:",
        type="primary" if st.session_state["active_page"] == "evaluation" else "secondary",
        width="stretch",
    ):
        st.session_state["active_page"] = "evaluation"
        st.rerun()

    if st.button(
        "Tentang & Spesifikasi Model",
        key="nav_about",
        icon=":material/info:",
        type="primary" if st.session_state["active_page"] == "about" else "secondary",
        width="stretch",
    ):
        st.session_state["active_page"] = "about"
        st.rerun()

    st.html('<div class="sr-side-section">Pengaturan Model</div>')

    confidence_threshold = st.slider(
        "Ambang keyakinan minimum",
        min_value=0.30,
        max_value=0.90,
        value=DEFAULT_CONFIDENCE_THRESHOLD,
        step=0.05,
        help="Jika skor keyakinan prediksi berada di bawah nilai ini, sistem akan meminta foto ulang (FR-10).",
        key="confidence_threshold_slider",
    )

    st.html(
        """
        <div class="sr-side-footer">
            <div class="sr-avatar">AI</div>
            <div>
                <div class="sr-side-footer-name">Adit &amp; Irfan</div>
                <div class="sr-side-footer-sub">Smart Waste AI · v1.2.1</div>
            </div>
        </div>
        """
    )

# Judul terstruktur untuk aksesibilitas dan pengujian otomatis (FR-01)
st.title(f"{APP_NAME} — {APP_TAGLINE}")

current_page = st.session_state["active_page"]

# ==============================================================================
# HALAMAN UNGGULAN: LIVE SCANNING (KAMERA DEPAN OTOMATIS + DETEKSI REAL-TIME)
# ==============================================================================
if current_page == "live_scan":
    st.html(
        """
        <div class="sr-ed-hero" style="padding-bottom: 16px;">
            <div class="sr-ed-pill">
                <span class="sr-live-dot-pulse"></span>
                <span>Live AI Real-Time · Kamera Otomatis</span>
            </div>
            <div class="sr-ed-headline" style="margin-bottom: 10px;">
                Live Scanning
            </div>
            <div class="sr-ed-lead" style="margin-bottom: 10px;">
                Posisikan satu benda sampah di depan kamera — kotak deteksi otomatis mengunci objek,
                mengenali kategorinya, dan menampilkan panduan tong sampah secara langsung.
            </div>
        </div>
        """
    )

    if st.button(
        "Kembali ke klasifikasi foto",
        key="btn_back_from_live_scan",
        icon=":material/arrow_back:",
        width="content",
    ):
        live_session_obj = st.session_state.get("live_scan_session")
        if isinstance(live_session_obj, LiveScanSession):
            live_session_obj.reset()
        st.session_state["live_scan_snapshot"] = None
        st.session_state["active_page"] = "classify"
        st.rerun()

    with st.spinner("Menyiapkan model AI SORTARA untuk Live Scanning..."):
        _ = get_waste_predictor(str(DEFAULT_MODEL_PATH), str(DEFAULT_LABELS_PATH))

    def _process_live_scan_payload(frame_payload: dict[str, object]) -> LiveScanSnapshot | None:
        seq = int(frame_payload.get("seq", 0) or 0)
        session_obj: LiveScanSession = st.session_state["live_scan_session"]
        if seq <= session_obj.last_seq:
            return None

        predictor_obj = get_waste_predictor(str(DEFAULT_MODEL_PATH), str(DEFAULT_LABELS_PATH))
        threshold_val = float(
            st.session_state.get("confidence_threshold_slider", DEFAULT_CONFIDENCE_THRESHOLD)
        )
        new_snapshot = session_obj.process_frame(
            predictor=predictor_obj,
            data_url=frame_payload.get("jpeg"),  # type: ignore[arg-type]
            has_object=bool(frame_payload.get("has_object", False)),
            confidence_threshold=threshold_val,
            seq=seq,
            tracker_mode=str(frame_payload.get("tracker_mode", "mediapipe")),
        )
        st.session_state["live_scan_snapshot"] = new_snapshot
        return new_snapshot

    def _handle_live_scan_trigger() -> None:
        widget_state = st.session_state.get("live_scanner_widget")
        frame_payload = None
        if isinstance(widget_state, dict):
            frame_payload = widget_state.get("scan_frame")
        elif widget_state is not None:
            frame_payload = getattr(widget_state, "scan_frame", None)
        if not isinstance(frame_payload, dict):
            return
        _process_live_scan_payload(frame_payload)

    @st.fragment
    def render_live_scanning_fragment(threshold_val: float) -> None:
        session_obj: LiveScanSession = st.session_state["live_scan_session"]
        current_snapshot: LiveScanSnapshot | None = st.session_state.get("live_scan_snapshot")
        frontend_payload = (
            session_obj.to_frontend_payload(current_snapshot)
            if current_snapshot is not None
            else None
        )

        scan_res = _LIVE_SCANNER(
            key="live_scanner_widget",
            data={
                "result": frontend_payload,
                "threshold": threshold_val,
            },
            on_scan_frame_change=_handle_live_scan_trigger,
        )

        # Cadangan sinkronisasi bila trigger terbaca langsung pada objek return komponen
        raw_trigger = getattr(scan_res, "scan_frame", None)
        if isinstance(raw_trigger, dict):
            _process_live_scan_payload(raw_trigger)

        snap: LiveScanSnapshot | None = st.session_state.get("live_scan_snapshot")
        if snap is not None and snap.error_message:
            st.error(
                snap.error_message,
                title="Kendala pemindaian langsung",
                icon=":material/warning:",
            )

        if snap is not None and snap.has_object and snap.is_non_waste:
            conf_pct = snap.confidence_score * 100.0
            conf_label = f"{conf_pct:.1f}%"
            conf_bar_pct = min(100.0, max(8.0, conf_pct))

            st.html(
                f"""
                <div class="sr-live-card">
                    <div class="sr-live-card-eyebrow" style="color:#ef4444;">Hasil Deteksi Real-Time · Non-Sampah</div>
                    <div class="sr-live-grid">
                        <div class="sr-live-metric">
                            <div class="sr-live-metric-lbl">Kategori Deteksi</div>
                            <div class="sr-live-metric-val" style="color:#ef4444;">Bukan Sampah</div>
                            <div class="sr-live-metric-sub">Terdeteksi berulang dengan keyakinan &lt; 20%</div>
                        </div>
                        <div class="sr-live-metric">
                            <div class="sr-live-metric-lbl">Status Pembuangan</div>
                            <div class="sr-live-metric-val" style="font-size:1.08rem;">Tidak Masuk Tong</div>
                            <div class="sr-live-metric-sub">Bukan termasuk 6 kategori sampah SORTARA</div>
                        </div>
                        <div class="sr-live-metric">
                            <div class="sr-live-metric-lbl">Tingkat Keyakinan</div>
                            <div class="sr-live-metric-val">{escape(conf_label)}</div>
                            <div class="sr-live-conf-track">
                                <div class="sr-live-conf-fill" style="width:{conf_bar_pct:.1f}%; background:#ef4444;"></div>
                            </div>
                            <div class="sr-live-metric-sub">Di bawah 20% pada 6 kategori sampah</div>
                        </div>
                    </div>
                    <div class="sr-live-explain">
                        <strong>Catatan:</strong> {escape(snap.examples)} {escape(snap.handling_advice)}
                    </div>
                </div>
                """
            )
        elif snap is not None and snap.has_object and snap.is_confident and snap.category:
            conf_pct = snap.confidence_score * 100.0
            conf_pct_str = f"{conf_pct:.1f}%"
            conf_status = "Keyakinan tinggi" if conf_pct >= 80.0 else "Keyakinan cukup baik"
            bin_svg_uri = make_colored_bin_svg_uri(snap.bin_color_guide, snap.category)
            short_decomp = snap.decomposition_time.split("(")[0].strip()

            st.html(
                f"""
                <div class="sr-live-card">
                    <div class="sr-live-card-eyebrow">Hasil Deteksi Real-Time</div>
                    <div class="sr-live-grid">
                        <div class="sr-live-metric">
                            <div class="sr-live-metric-lbl">Kategori Sampah</div>
                            <div class="sr-live-metric-val">{escape(snap.category)}</div>
                            <div class="sr-live-metric-sub">Estimasi terurai: {escape(short_decomp)}</div>
                        </div>
                        <div class="sr-live-metric">
                            <div class="sr-live-metric-lbl">Masuk ke Tong</div>
                            <div class="sr-live-bin-row">
                                <img src="{bin_svg_uri}" alt="Tong sampah {escape(snap.category)}" />
                                <div>
                                    <div class="sr-live-metric-val" style="font-size:1.08rem;">{escape(snap.short_bin_label)}</div>
                                    <div class="sr-live-metric-sub">{escape(snap.bin_color_guide)}</div>
                                </div>
                            </div>
                        </div>
                        <div class="sr-live-metric">
                            <div class="sr-live-metric-lbl">Tingkat Keyakinan</div>
                            <div class="sr-live-metric-val">{escape(conf_pct_str)}</div>
                            <div class="sr-live-conf-track">
                                <div class="sr-live-conf-fill" style="width:{min(100.0, max(5.0, conf_pct)):.1f}%; background:{escape(snap.bin_hex)};"></div>
                            </div>
                            <div class="sr-live-metric-sub">{escape(conf_status)} (ambang {threshold_val * 100:.0f}%)</div>
                        </div>
                    </div>
                    <div class="sr-live-explain">
                        <strong>Penjelasan singkat:</strong> {escape(snap.examples)}. {escape(snap.handling_advice)}
                    </div>
                </div>
                """
            )

            if st.button(
                f"Tanya Tara tentang {snap.category}",
                key="btn_live_ask_tara",
                icon=":material/forum:",
                width="content",
            ):
                category_topic = snap.category
                live_session_obj = st.session_state.get("live_scan_session")
                if isinstance(live_session_obj, LiveScanSession):
                    live_session_obj.reset()
                st.session_state["live_scan_snapshot"] = None
                st.session_state["active_page"] = "chat"
                st.session_state["chat_last_topic"] = category_topic
                st.session_state["pending_chat_prompt"] = (
                    f"Aku baru saja scan sampah {category_topic}, masuk tong mana dan bagaimana cara memilahnya?"
                )
                st.rerun(scope="app")
        else:
            waiting_title = (
                "Objek terlihat, sedang menstabilkan prediksi..."
                if snap is not None and snap.has_object
                else "Arahkan satu benda sampah ke depan kamera"
            )
            waiting_sub = (
                f"Skor saat ini ({snap.confidence_score * 100:.1f}%) masih di bawah ambang {threshold_val * 100:.0f}%. Pastikan objek sampah terlihat jelas dan pencahayaan cukup."
                if snap is not None and snap.has_object and snap.confidence_score > 0
                else "Pegang atau posisikan satu benda sampah di depan kamera. Objek manusia otomatis diabaikan; jika objek yang sama dipindai berulang dengan keyakinan di bawah 20%, sistem akan menandainya sebagai Bukan Sampah."
            )
            st.html(
                f"""
                <div class="sr-live-waiting">
                    <div class="sr-live-waiting-title">{escape(waiting_title)}</div>
                    <div class="sr-live-waiting-sub">{escape(waiting_sub)}</div>
                </div>
                """
            )

        st.caption(
            f"Video diproses langsung di memori sesi berjalan tanpa disimpan permanen. {LOCAL_RULE_DISCLAIMER}"
        )

    render_live_scanning_fragment(confidence_threshold)

# ==============================================================================
# HALAMAN 2: CAKUPAN 6 KATEGORI & TONG SAMPAH BERWARNA (REFERENSI EDITORIAL BARU)
# ==============================================================================
elif current_page == "categories":
    st.html(
        """
        <div class="sr-ed-hero">
            <div class="sr-ed-pill">
                <span class="sr-ed-dot"></span>
                <span>Standar pemilahan 6 kategori sampah · Panduan tong berwarna</span>
            </div>
            <div class="sr-ed-headline">
                Enam kategori pemilahan untuk sampah yang kita temui setiap hari
            </div>
            <div class="sr-ed-lead">
                Setiap kategori memiliki karakteristik visual, warna tempat sampah nasional, estimasi waktu
                terurai di alam, serta langkah persiapan khusus sebelum dapat didaur ulang atau dikomposkan.
            </div>
            <div class="sr-ed-cta-row">
                <span class="sr-ed-btn-black">6 Kategori Didukung</span>
                <span class="sr-ed-link">Tong Hijau · Tong Kuning · Tong Biru · Tong Abu-abu</span>
            </div>
        </div>
        """
    )

    if st.button(
        "Kembali ke halaman klasifikasi foto",
        key="btn_back_from_categories",
        icon=":material/arrow_back:",
    ):
        st.session_state["active_page"] = "classify"
        st.rerun()

    cards_html_list: list[str] = []
    for cat_name in CLASS_LABELS:
        rule = CATEGORY_RULES[cat_name]
        bin_svg_uri = make_colored_bin_svg_uri(rule.bin_color_guide, cat_name)
        short_bin = rule.bin_color_guide.split("(")[0].strip()
        short_decomp = rule.decomposition_time.split("(")[0].strip()

        cards_html_list.append(
            f"""
            <div class="sr-ed-card">
                <div>
                    <div class="sr-ed-thumb">
                        <span class="sr-ed-year">{escape(short_bin.upper())}</span>
                        <img src="{bin_svg_uri}" alt="Ilustrasi {escape(rule.bin_color_guide)} untuk kategori {escape(cat_name)}" />
                    </div>
                    <div class="sr-ed-body">
                        <div class="sr-ed-card-title">{escape(cat_name)} — {escape(short_bin)}</div>
                        <div class="sr-ed-card-sub">{escape(rule.examples)}</div>
                        <div class="sr-ed-card-detail">
                            <strong>Saran penanganan:</strong> {escape(rule.handling_advice)}<br/>
                            <strong>Dampak jika dibuang sembarangan:</strong> {escape(rule.littering_impact)}
                        </div>
                    </div>
                </div>
                <div class="sr-ed-body">
                    <div class="sr-ed-tags">
                        <span class="sr-ed-tag">{escape(short_bin)}</span>
                        <span class="sr-ed-tag">Terurai: {escape(short_decomp)}</span>
                    </div>
                </div>
            </div>
            """
        )

    st.html(
        f"""
        <div class="sr-ed-grid-3">
            {"".join(cards_html_list)}
        </div>
        <div class="sr-ed-foot-note">
            Menampilkan seluruh enam kategori klasifikasi SORTARA beserta ilustrasi warna tong sampah dan estimasi waktu dekomposisi.
        </div>
        """
    )

# ==============================================================================
# HALAMAN 3: CONFUSION MATRIX & EVALUASI MODEL AI (REFERENSI EDITORIAL BARU)
# ==============================================================================
elif current_page == "evaluation":
    st.html(
        f"""
        <div class="sr-ed-hero">
            <div class="sr-ed-pill">
                <span class="sr-ed-dot"></span>
                <span>Evaluasi Test Set terpisah · Akurasi keseluruhan {escape(test_acc_pct)}</span>
            </div>
            <div class="sr-ed-headline">
                Evaluasi transparan performa AI pada {escape(test_count_str)} data uji
            </div>
            <div class="sr-ed-lead">
                Model CNN MobileNetV2 dilatih menggunakan pendekatan transfer learning (70% training, 15% validation)
                dan diuji secara jujur pada 15% test set yang tidak pernah terlihat selama proses pelatihan.
            </div>
            <div class="sr-ed-cta-row">
                <span class="sr-ed-btn-black">Overall Test Accuracy: {escape(test_acc_pct)}</span>
                <span class="sr-ed-link">models/sortara_model.keras · 224×224 RGB</span>
            </div>
        </div>
        """
    )

    if st.button(
        "Kembali ke halaman klasifikasi foto",
        key="btn_back_from_evaluation",
        icon=":material/arrow_back:",
    ):
        st.session_state["active_page"] = "classify"
        st.rerun()

    cm_uri = file_image_to_data_uri(cm_image_path)
    hist_uri = file_image_to_data_uri(history_image_path)

    cm_img_tag = (
        f'<img src="{cm_uri}" alt="Confusion Matrix pada Test Set" />'
        if cm_uri
        else "<div>Grafik Confusion Matrix belum tersedia.</div>"
    )
    hist_img_tag = (
        f'<img src="{hist_uri}" alt="Kurva Training dan Validation" />'
        if hist_uri
        else "<div>Grafik kurva training belum tersedia.</div>"
    )

    # 2 Kartu Grafik Utama (Confusion Matrix & Kurva Training) dengan gaya referensi editorial
    st.html(
        f"""
        <div class="sr-ed-grid-2">
            <div class="sr-ed-card">
                <div>
                    <div class="sr-ed-thumb tall">
                        <span class="sr-ed-year">TEST SET (N={escape(test_count_str)})</span>
                        {cm_img_tag}
                    </div>
                    <div class="sr-ed-body">
                        <div class="sr-ed-card-title">Confusion Matrix — 6 Kategori Sampah</div>
                        <div class="sr-ed-card-sub">
                            Memetakan perbandingan antara label sebenarnya (Ground Truth) dan prediksi model pada {escape(test_count_str)} foto uji.
                        </div>
                    </div>
                </div>
                <div class="sr-ed-body">
                    <div class="sr-ed-tags">
                        <span class="sr-ed-tag">Akurasi {escape(test_acc_pct)}</span>
                        <span class="sr-ed-tag">{escape(correct_test_str)} / {escape(test_count_str)} Benar</span>
                        <span class="sr-ed-tag">Scikit-learn</span>
                    </div>
                </div>
            </div>
            <div class="sr-ed-card">
                <div>
                    <div class="sr-ed-thumb tall">
                        <span class="sr-ed-year">TRANSFER + FINE-TUNE</span>
                        {hist_img_tag}
                    </div>
                    <div class="sr-ed-body">
                        <div class="sr-ed-card-title">Kurva Training vs Validation (Accuracy &amp; Loss)</div>
                        <div class="sr-ed-card-sub">
                            Tahap feature extraction (lr=1e-3) dilanjutkan fine-tuning 55 layer teratas MobileNetV2 (BN frozen, lr=8e-5) dengan data augmentasi kondisi webcam.
                        </div>
                    </div>
                </div>
                <div class="sr-ed-body">
                    <div class="sr-ed-tags">
                        <span class="sr-ed-tag">MobileNetV2</span>
                        <span class="sr-ed-tag">Transfer Learning</span>
                        <span class="sr-ed-tag">EarlyStopping</span>
                    </div>
                </div>
            </div>
        </div>
        """
    )

    # Kartu Metrik Precision, Recall, F1-Score per Kelas dengan gaya kartu referensi yang sama
    if eval_data_obj is not None and "test_metrics" in eval_data_obj:
        per_class_metrics = eval_data_obj["test_metrics"].get("per_class", {})
        metric_cards_html: list[str] = []
        for cls_name in CLASS_LABELS:
            m = per_class_metrics.get(cls_name, {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "support": 0})
            rule = CATEGORY_RULES[cls_name]
            bin_svg_uri = make_colored_bin_svg_uri(rule.bin_color_guide, cls_name)
            p_pct = f"{m['precision'] * 100:.1f}%"
            r_pct = f"{m['recall'] * 100:.1f}%"
            f1_pct = f"{m['f1_score'] * 100:.1f}%"
            sup_cnt = int(m["support"])

            metric_cards_html.append(
                f"""
                <div class="sr-ed-card">
                    <div>
                        <div class="sr-ed-thumb" style="height:145px;">
                            <span class="sr-ed-year">N = {sup_cnt} FOTO</span>
                            <img src="{bin_svg_uri}" alt="Ikon tong {escape(cls_name)}" />
                        </div>
                        <div class="sr-ed-body">
                            <div class="sr-ed-card-title"> Evaluasi Kelas {escape(cls_name)}</div>
                            <div class="sr-ed-card-sub">F1-Score: <strong>{f1_pct}</strong> pada data uji terpisah.</div>
                        </div>
                    </div>
                    <div class="sr-ed-body">
                        <div class="sr-ed-tags">
                            <span class="sr-ed-tag">Precision {p_pct}</span>
                            <span class="sr-ed-tag">Recall {r_pct}</span>
                        </div>
                    </div>
                </div>
                """
            )

        st.html(
            f"""
            <div class="sr-ed-grid-3">
                {"".join(metric_cards_html)}
            </div>
            <div class="sr-ed-foot-note">
                Metrik dihitung pada 15% Test Set ({escape(test_count_str)} gambar dari total {escape(total_images_str)} gambar) yang tidak pernah digunakan selama pelatihan model.
            </div>
            """
        )

# ==============================================================================
# HALAMAN 4: TENTANG & SPESIFIKASI MODEL AI (ABOUT PAGE — SEDERHANA & MUDAH DIPAHAMI)
# ==============================================================================
elif current_page == "about":
    st.html(
        f"""
        <div class="sr-ed-hero">
            <div class="sr-ed-pill">
                <span class="sr-ed-dot"></span>
                <span>Tentang SORTARA · Cara Kerja &amp; Kemampuan AI</span>
            </div>
            <div class="sr-ed-headline">
                Mengenal cara kerja SORTARA dalam membantu memilah sampah Anda
            </div>
            <div class="sr-ed-lead">
                SORTARA adalah asisten pintar yang mengenali jenis sampah hanya dari satu foto, lalu langsung
                memberitahu warna tong sampah dan cara pembuangan yang benar agar mudah diterapkan sehari-hari di rumah.
            </div>
            <div class="sr-ed-cta-row">
                <span class="sr-ed-btn-black">Ketepatan Uji {escape(test_acc_pct)} · 6 Jenis Sampah</span>
                <span class="sr-ed-link">Cepat, Gratis &amp; Privasi Aman (Maks {MAX_FILE_SIZE_MB} MB)</span>
            </div>
        </div>
        """
    )

    if st.button(
        "Kembali ke halaman klasifikasi foto",
        key="btn_back_from_about",
        icon=":material/arrow_back:",
    ):
        st.session_state["active_page"] = "classify"
        st.rerun()

    # Ringkasan Bento 4 Angka Utama dengan bahasa yang ramah pengguna
    st.html(
        f"""
        <div class="sr-bento-shell" style="margin-top:14px; margin-bottom:26px;">
            <div class="sr-bento-pill">
                <span class="sr-dot-yellow"></span>
                <span>Sekilas Kemampuan Sistem SORTARA</span>
            </div>
            <div class="sr-bento-heading">
                Seberapa akurat dan praktis sistem ini saat Anda gunakan?
            </div>
            <div class="sr-bento-boxes">
                <div class="sr-stat-tile">
                    <div class="sr-stat-val">{len(CLASS_LABELS)} Jenis</div>
                    <div class="sr-stat-lbl">Kategori Sampah</div>
                </div>
                <div class="sr-stat-tile">
                    <div class="sr-stat-val">{escape(test_acc_pct)}</div>
                    <div class="sr-stat-lbl">Tingkat Ketepatan</div>
                </div>
                <div class="sr-stat-tile">
                    <div class="sr-stat-val">&lt; 2 Detik</div>
                    <div class="sr-stat-lbl">Waktu Analisis</div>
                </div>
                <div class="sr-stat-tile">
                    <div class="sr-stat-val">{MAX_FILE_SIZE_MB} MB</div>
                    <div class="sr-stat-lbl">Maks Ukuran Foto</div>
                </div>
            </div>
            <div class="sr-bento-bar">
                <div class="sr-bento-bar-text">
                    Dilatih dari {escape(total_images_str)} foto sampah asli (~{escape(per_class_avg_str)} foto per jenis sampah) dan telah diuji pada {escape(test_count_str)} foto baru.
                </div>
                <div class="sr-bento-bar-btn">Bisa di HP &amp; PC</div>
            </div>
            <div class="sr-bento-foot">
                Batas keyakinan saat ini: {confidence_threshold * 100:.0f}% — jika foto terlalu buram, sistem akan meminta Anda memotret ulang agar tidak salah buang.
            </div>
        </div>
        """
    )

    spec_items = [
        {
            "year": "OTAK AI",
            "symbol": "layers",
            "accent": "#16a34a",
            "title": "Otak Pengenal Gambar Pintar",
            "sub": "Mengenali bentuk, tekstur, dan warna sampah seperti mata manusia",
            "detail": (
                "Menggunakan model AI SORTARA yang ringan dan cepat untuk membedakan "
                "botol plastik, pecahan kaca, kertas/kardus, kaleng logam, sisa makanan organik, "
                "hingga sampah residu hanya dalam hitungan detik."
            ),
            "tags": ["SORTARA AI", "Cepat & Ringan", "6 Jenis Sampah"],
        },
        {
            "year": f"{total_images_str} FOTO",
            "symbol": "dataset",
            "accent": "#ca8a04",
            "title": f"Belajar dari {total_images_str} Contoh Foto Asli",
            "sub": f"Jumlah contoh merata (~{per_class_avg_str} foto per kategori) agar AI adil dan akurat",
            "detail": (
                f"AI mempelajari {train_count_str} foto saat belajar, {val_count_str} foto saat latihan, dan diuji pada "
                f"{test_count_str} foto baru yang belum pernah dilihat sebelumnya dengan hasil ketepatan {test_acc_pct}."
            ),
            "tags": ["Data Seimbang", f"~{per_class_avg_str} Foto / Jenis", f"Ketepatan {test_acc_pct}"],
        },
        {
            "year": "FLEKSIBEL",
            "symbol": "augment",
            "accent": "#16a34a",
            "title": "Tetap Akurat dari Berbagai Sudut Foto",
            "sub": "Siap mengenali foto dari kamera HP maupun webcam komputer",
            "detail": (
                "Selama pelatihan, AI dilatih mengenali foto yang miring, jarak dekat maupun agak jauh, "
                "serta kondisi cahaya ruangan yang berbeda-beda. Cukup potret 1 benda sampah dengan jelas."
            ),
            "tags": ["Kamera HP & PC", "Berbagai Sudut", "Cahaya Ruangan"],
        },
        {
            "year": "PENGAMAN",
            "symbol": "shield",
            "accent": "#2563eb",
            "title": "Deteksi Otomatis Jika Foto Kurang Jelas",
            "sub": "Jujur memberi tahu bila AI ragu agar Anda tidak salah membuang sampah",
            "detail": (
                f"Menerima foto format JPG, JPEG, atau PNG (maksimal {MAX_FILE_SIZE_MB} MB). "
                "Jika foto terlalu gelap, buram, atau skor keyakinan AI rendah, sistem otomatis "
                "menyarankan foto ulang."
            ),
            "tags": ["Cek Foto Buram", "JPG & PNG", f"Maks {MAX_FILE_SIZE_MB} MB"],
        },
        {
            "year": "PANDUAN",
            "symbol": "training",
            "accent": "#2563eb",
            "title": "Saran Warna Tong & Langkah Daur Ulang",
            "sub": "Tidak hanya menebak jenis sampah, tapi memandu tindakan nyata",
            "detail": (
                "Setiap hasil foto langsung menampilkan panduan warna tong sampah (Hijau, Kuning, "
                "Biru, Merah, atau Abu-abu) beserta tips singkat cara menyiapkan sampah sebelum dibuang."
            ),
            "tags": ["5 Warna Tong", "Tips Praktis", "Edukasi Lingkungan"],
        },
        {
            "year": "TIM & PRIVASI",
            "symbol": "arch",
            "accent": "#18181b",
            "title": "Privasi Aman & Tim Pengembang",
            "sub": "Adit (Model AI & Data) · Irfan (Sistem Web & Antarmuka Pengguna)",
            "detail": (
                "Foto sampah yang Anda ambil atau unggah hanya diproses sementara di memori saat itu juga "
                "dan tidak disimpan permanen di server. Aman digunakan kapan saja tanpa perlu registrasi akun."
            ),
            "tags": ["Privasi Terjaga", "Tanpa Akun", "Adit & Irfan"],
        },
    ]

    spec_cards_html: list[str] = []
    for item in spec_items:
        icon_uri = make_spec_icon_svg_uri(item["symbol"], item["accent"])
        tags_html = "".join(f'<span class="sr-ed-tag">{escape(t)}</span>' for t in item["tags"])
        spec_cards_html.append(
            f"""
            <div class="sr-ed-card">
                <div>
                    <div class="sr-ed-thumb" style="height:155px;">
                        <span class="sr-ed-year">{escape(item["year"])}</span>
                        <img src="{icon_uri}" alt="Ilustrasi {escape(item["title"])}" />
                    </div>
                    <div class="sr-ed-body">
                        <div class="sr-ed-card-title">{escape(item["title"])}</div>
                        <div class="sr-ed-card-sub">{escape(item["sub"])}</div>
                        <div class="sr-ed-card-detail">{escape(item["detail"])}</div>
                    </div>
                </div>
                <div class="sr-ed-body">
                    <div class="sr-ed-tags">
                        {tags_html}
                    </div>
                </div>
            </div>
            """
        )

    st.html(
        f"""
        <div class="sr-ed-grid-3">
            {"".join(spec_cards_html)}
        </div>
        <div class="sr-ed-foot-note">
            Ringkasan cara kerja dan spesifikasi SORTARA — Sistem Pintar Pemilahan Sampah Rumah Tangga.
        </div>
        """
    )

# ==============================================================================
# HALAMAN 5: TANYA TARA (CHAT AI FAQ — KHUSUS SAMPAH & APLIKASI SORTARA)
# ==============================================================================
elif current_page == "chat":
    st.html(
        """
        <div class="sr-ed-hero">
            <div class="sr-ed-pill">
                <span class="sr-ed-dot"></span>
                <span>Tara · Asisten Pemilahan Sampah SORTARA</span>
            </div>
            <div class="sr-ed-headline">
                Ada yang bisa Tara bantu soal sampah?
            </div>
            <div class="sr-ed-lead">
                Ngobrol santai bareng Tara soal 6 kategori sampah, warna tong, tips daur ulang, atau cara pakai web SORTARA.
            </div>
        </div>
        """
    )

    with st.container(horizontal=True):
        if st.button(
            "Kembali ke halaman klasifikasi foto",
            key="btn_back_from_chat",
            icon=":material/arrow_back:",
            width="content",
        ):
            st.session_state["active_page"] = "classify"
            st.rerun()

        if st.button(
            "Mulai percakapan baru",
            key="btn_clear_chat",
            icon=":material/delete_sweep:",
            width="content",
        ):
            st.session_state["chat_messages"] = []
            st.session_state["chat_last_topic"] = None
            st.session_state["pending_chat_prompt"] = None
            st.rerun()

    chat_suggestions: dict[str, str] = {
        ":green[:material/center_focus_strong:] Cara pakai Live Scanning": "Jelasin dong soal fitur Live Scanning di SORTARA!",
        ":green[:material/recycling:] 6 kategori sampah di SORTARA": "Apa saja 6 kategori sampah yang didukung SORTARA?",
        ":blue[:material/delete:] Panduan warna tong sampah": "Bagaimana panduan warna tong sampah di SORTARA?",
        ":orange[:material/photo_camera:] Tips foto agar akurat": "Bagaimana cara mengambil foto agar akurat dan kenapa muncul peringatan keyakinan rendah?",
        ":violet[:material/help:] Kotak pizza berminyak masuk mana?": "Kotak pizza berminyak masuk kategori sampah apa?",
        ":material/psychology: Cara kerja & akurasi SORTARA": "Bagaimana cara kerja AI dan berapa akurasi model SORTARA?",
    }

    for msg in st.session_state["chat_messages"]:
        role = msg.get("role", "assistant")
        avatar = ":material/person:" if role == "user" else ":material/eco:"
        with st.chat_message(role, avatar=avatar):
            st.markdown(msg.get("content", ""))

    prompt = st.chat_input(
        "Tanya Tara soal sampah, warna tong, daur ulang, atau cara pakai SORTARA...",
        key="sortara_chat_input",
        submit_mode="disable",
        max_chars=400,
    )

    if st.session_state.get("pending_chat_prompt") and not prompt:
        prompt = st.session_state.pop("pending_chat_prompt")

    if not st.session_state["chat_messages"]:
        suggestions_slot = st.empty()
        selected_chip = suggestions_slot.pills(
            "Atau langsung pilih pertanyaan ini:",
            list(chat_suggestions.keys()),
            label_visibility="visible",
            key="chat_starter_pills",
        )
        if selected_chip and not prompt:
            prompt = chat_suggestions[selected_chip]
        if prompt:
            suggestions_slot.empty()

    if prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

        last_pred = st.session_state.get("last_prediction") if st.session_state.get("classification_done") else None
        last_pred_cat = getattr(last_pred, "predicted_category", None) if last_pred is not None else None
        last_pred_conf = getattr(last_pred, "confidence_score", None) if last_pred is not None else None

        chatbot = get_sortara_chatbot()
        gemini_api_key, gemini_model = _get_gemini_config()
        reply = chatbot.answer_question(
            prompt,
            last_topic=st.session_state.get("chat_last_topic"),
            last_predicted_category=last_pred_cat,
            last_confidence=last_pred_conf,
            chat_history=st.session_state["chat_messages"][:-1][-6:],
            api_key=gemini_api_key,
            gemini_model=gemini_model,
        )

        with st.chat_message("assistant", avatar=":material/eco:"):
            st.write_stream(stream_chat_response(reply.answer))

        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": reply.answer,
                "topic": reply.matched_topic,
                "is_in_scope": reply.is_in_scope,
                "follow_ups": list(reply.follow_ups),
            }
        )
        if reply.is_in_scope and reply.matched_topic in CLASS_LABELS:
            st.session_state["chat_last_topic"] = reply.matched_topic

    if st.session_state["chat_messages"]:
        latest_msg = st.session_state["chat_messages"][-1]
        follow_ups = latest_msg.get("follow_ups", []) if latest_msg.get("role") == "assistant" else []
        if follow_ups:
            st.caption("Coba tanyakan:")
            with st.container(horizontal=True):
                msg_count = len(st.session_state["chat_messages"])
                for idx, fq in enumerate(follow_ups[:3]):
                    st.button(
                        fq,
                        key=f"chat_followup_{msg_count}_{idx}",
                        icon=":material/chat_bubble_outline:",
                        width="content",
                        on_click=lambda q=fq: st.session_state.__setitem__("pending_chat_prompt", q),
                    )

# ==============================================================================
# HALAMAN 1 (UTAMA): KLASIFIKASI FOTO SAMPAH
# ==============================================================================
else:
    # === REFERENSI 2: HERO BANNER GELAP ===
    model_badge_text = (
        f"SORTARA · Akurasi Uji {test_acc_precise_pct}"
        if DEFAULT_MODEL_PATH.exists()
        else "SORTARA · Mode Simulasi Visual"
    )
    st.html(
        f"""
        <div class="sr-hero">
            <div class="sr-hero-pill">{escape(model_badge_text)}</div>
            <div class="sr-hero-title">
                Sort smarter. <span class="sr-hero-gradient">waste better.</span>
            </div>
            <div class="sr-hero-sub">
                {escape(APP_DESCRIPTION)}
            </div>
            <div class="sr-hero-cta">Pilih metode input foto di bawah</div>
        </div>
        """
    )

    # === REFERENSI STEP 1 OF 3: 3 OPSI INPUT GAMBAR (KAMERA UTAMA DI ATAS + SPLIT UPLOAD & TESTER DI BAWAH) ===
    st.html(
        """
        <div class="sr-step-header-wrap">
            <div class="sr-step-eyebrow">Step 1 of 3</div>
            <div class="sr-step-main-title">Bagaimana Anda ingin memasukkan foto sampah?</div>
            <div class="sr-step-main-sub">Tanpa perlu membuat akun — gunakan kamera langsung sebagai opsi utama atau pilih alternatif di bawahnya.</div>
        </div>
        """
    )

    # OPSI UTAMA (ATAS): KARTU KAMERA DENGAN BORDER TEGAS & BADGE "TERCEPAT"
    with st.container(border=True, key="card_camera_primary"):
        st.html(
            """
            <div class="sr-card-head-row">
                <span class="sr-card-title">Ambil foto menggunakan kamera</span>
                <span class="sr-badge-fastest">Tercepat</span>
            </div>
            """
        )

        # Satu fitur utama kamera terpadu (otomatis mereset sesi kamera & mendukung HP maupun Laptop)
        smart_cam_res = _SMART_CAMERA(
            key="smart_camera_widget",
            data={},
            on_captured_jpeg_change=on_smart_camera_capture,
        )

        st.html(
            """
            <div class="sr-card-foot">
                Anda dapat memotret satu objek sampah secara langsung dari kamera perangkat Anda — foto diproses di memori tanpa disimpan permanen.
            </div>
            """
        )

    # PEMBATAS HORIZONTAL "ATAU" ("OR")
    st.html('<div class="sr-or-line">ATAU</div>')

    # DUA OPSI DI BAWAHNYA DENGAN SPLIT SCREEN (KIRI: UNGGAH FILE | KANAN: GAMBAR TESTER)
    split_left_col, split_right_col = st.columns(2, gap="medium")

    with split_left_col:
        with st.container(border=True, key="card_upload_left"):
            st.html(
                """
                <div class="sr-card-head-row">
                    <span class="sr-card-title">Unggah atau pilih file</span>
                </div>
                """
            )
            uploaded_file = st.file_uploader(
                f"Format JPG, JPEG, atau PNG (Maksimal {MAX_FILE_SIZE_MB} MB)",
                type=None,
                accept_multiple_files=False,
                key="waste_uploader",
                on_change=on_upload_change,
            )
            st.html(
                """
                <div class="sr-card-foot">
                    Pilih satu foto benda sampah yang sudah tersimpan di galeri komputer atau perangkat Anda.
                </div>
                """
            )

    with split_right_col:
        with st.container(border=True, key="card_tester_right"):
            st.html(
                """
                <div class="sr-card-head-row">
                    <span class="sr-card-title">Gunakan gambar tester</span>
                </div>
                """
            )
            selected_sample_class = st.selectbox(
                "Pilih kategori sampel dari Test Set",
                options=list(CLASS_LABELS),
                index=0,
                key="sample_class_selector",
                on_change=on_sample_change,
            )
            use_sample_clicked = st.button(
                "Gunakan gambar tester ini",
                key="btn_use_sample",
                icon=":material/science:",
                width="stretch",
            )
            if use_sample_clicked:
                reset_classification_state()
                st.session_state["active_source"] = "sample"

            st.html(
                f"""
                <div class="sr-card-foot">
                    Kami memuat sampel foto asli dari {escape(test_count_str)} gambar Test Set untuk menguji model secara instan.
                </div>
                """
            )

    # STRIP KEPERCAYAAN DI BAWAH 3 KARTU
    st.html(
        f"""
        <div class="sr-trust-strip">
            <div class="sr-trust-grid">
                <div>&#10003; Diproses lokal di memori sesi berjalan</div>
                <div>&#9993; Validasi otomatis JPG, JPEG, PNG (&le; {MAX_FILE_SIZE_MB} MB)</div>
                <div>&#10003; Tanpa registrasi akun atau penyimpanan data</div>
            </div>
            <div class="sr-trust-legal">
                {escape(LOCAL_RULE_DISCLAIMER)}
            </div>
        </div>
        """
    )

    # Ekstrak foto dari komponen Kamera Pintar CCv2 jika tersedia
    smart_cam_bytes: bytes | None = None
    captured_data_url = getattr(smart_cam_res, "captured_jpeg", None)
    if isinstance(captured_data_url, str) and captured_data_url.startswith("data:image"):
        try:
            _, b64_part = captured_data_url.split(",", 1)
            smart_cam_bytes = base64.b64decode(b64_part)
        except Exception:
            smart_cam_bytes = None

    # Tentukan sumber gambar yang sedang aktif berdasarkan interaksi pengguna
    active_filename: str | None = None
    active_bytes: bytes | None = None
    active_mode_label: str = "Menunggu input"

    if st.session_state["active_source"] == "smart_camera" and smart_cam_bytes is not None:
        active_filename = "kamera_sortara.jpg"
        active_bytes = smart_cam_bytes
        active_mode_label = "Kamera langsung"
    elif st.session_state["active_source"] == "upload" and uploaded_file is not None:
        active_filename = uploaded_file.name
        active_bytes = uploaded_file.getvalue()
        active_mode_label = "Unggah file"
    elif st.session_state["active_source"] == "sample":
        chosen_cls = selected_sample_class or CLASS_LABELS[0]
        active_filename, active_bytes = load_sample_image_bytes(chosen_cls)
        active_mode_label = f"Gambar tester ({chosen_cls})"
    elif smart_cam_bytes is not None:
        active_filename = "kamera_sortara.jpg"
        active_bytes = smart_cam_bytes
        active_mode_label = "Kamera langsung"
    elif uploaded_file is not None:
        active_filename = uploaded_file.name
        active_bytes = uploaded_file.getvalue()
        active_mode_label = "Unggah file"

    # Validasi gambar jika sudah ada input
    validation: ValidationResult | None = None
    if active_filename is not None and active_bytes is not None:
        validation = validate_uploaded_image(active_filename, active_bytes)
        if not validation.is_valid:
            st.error(
                validation.error_message or "File gambar tidak valid.",
                title="File tidak dapat diproses",
                icon=":material/error:",
            )

    # Tombol aksi utama ("Klasifikasikan sampah" & "Coba foto lain")
    if validation is not None and validation.is_valid and validation.image is not None:
        with st.container(horizontal=True):
            classify_clicked = st.button(
                "Klasifikasikan sampah",
                key="btn_classify",
                type="primary",
                icon=":material/psychology:",
                width="stretch",
            )
            reset_clicked = st.button(
                "Coba foto lain",
                key="btn_reset",
                icon=":material/refresh:",
                width="stretch",
            )

        if reset_clicked:
            reset_classification_state()
            st.session_state["active_source"] = "none"
            st.rerun()

        if classify_clicked:
            with st.spinner("Menyiapkan & menganalisis citra dengan SORTARA..."):
                predictor = get_waste_predictor(str(DEFAULT_MODEL_PATH), str(DEFAULT_LABELS_PATH))
                pred_result = predictor.predict(
                    validation.image,
                    filename_hint=active_filename,
                )
                st.session_state["last_prediction"] = pred_result
                st.session_state["last_filename"] = active_filename
                st.session_state["classification_done"] = True

    # Siapkan variabel tampilan untuk Kartu Workspace (Referensi 1), Bento (Referensi 3), dan Split Card (Referensi 5)
    prediction: PredictionResult | None = (
        st.session_state["last_prediction"] if st.session_state["classification_done"] else None
    )

    if validation is not None and validation.is_valid and validation.image is not None:
        preview_uri = image_to_data_uri(validation.image)
        file_label = escape(active_filename or "sampah.jpg")
        dims_text = (
            f"{validation.image_dimensions[0]}×{validation.image_dimensions[1]} px · {validation.file_size_kb} KB"
            if validation.image_dimensions
            else f"{validation.file_size_kb} KB"
        )
        step1_status = "Tervalidasi · Siap dianalisis"
        step1_desc = f"Format RGB valid ({dims_text}). Ukuran sesuai batas <= {MAX_FILE_SIZE_MB} MB."
        preview_inner_html = f'<img src="{preview_uri}" alt="Pratinjau foto sampah" />'
    else:
        file_label = "belum-ada-foto.jpg"
        step1_status = "Menunggu unggahan foto"
        step1_desc = "Ambil foto dari kamera di atas, unggah file JPG/PNG, atau klik 'Gunakan gambar tester ini'."
        preview_inner_html = (
            '<div style="color:#6b7280; font-size:0.86rem; text-align:center; padding:32px 16px;">'
            "Pratinjau foto akan tampil di area kanvas ini setelah Anda memilih salah satu dari 3 opsi di atas."
            "</div>"
        )

    if prediction is not None and prediction.is_success and prediction.predicted_category is not None:
        rec = build_recommendation(
            predicted_category=prediction.predicted_category,
            confidence_score=prediction.confidence_score,
            threshold=confidence_threshold,
        )
        conf_pct_str = f"{prediction.confidence_score * 100:.1f}%"
        if rec.is_confident:
            chip_text = f"Terprediksi: {rec.category}"
            step2_desc = (
                f"Model memprediksi kategori {rec.category} dengan keyakinan {conf_pct_str} "
                f"(di atas ambang {confidence_threshold * 100:.0f}%)."
            )
            step3_class = "sr-step-card emerald"
            step3_title = f"3 · Arahkan ke {rec.bin_color_guide}"
            step3_desc = rec.handling_advice
        else:
            chip_text = "Keyakinan rendah"
            step2_desc = (
                f"Skor tertinggi ({conf_pct_str}) masih di bawah ambang {confidence_threshold * 100:.0f}%."
            )
            step3_class = "sr-step-card amber"
            step3_title = "3 · Belum dapat dikenali — ambil foto ulang"
            step3_desc = rec.low_confidence_message
    else:
        rec = None
        conf_pct_str = "—"
        chip_text = "Siap dianalisis"
        step2_desc = "Menunggu tombol 'Klasifikasikan sampah' ditekan untuk menjalankan inferensi."
        step3_class = "sr-step-card"
        step3_title = "3 · Rekomendasi & panduan tong sampah"
        step3_desc = "Saran penanganan, warna tong sampah, dan waktu terurai akan muncul setelah analisis selesai."

    # === REFERENSI 1: WORKSPACE GELAP (KARTU PUTIH DI KIRI + 3 STEP DI KANAN) ===
    st.html(
        f"""
        <div class="sr-work-shell">
            <div class="sr-work-top">
                <span class="sr-pill-green">Step 2 of 3 · Pratinjau &amp; Status</span>
                <span class="sr-pill-mode">Sumber: {escape(active_mode_label)} ▾</span>
            </div>
            <div class="sr-work-title">Analisis satu objek sampah secara instan.</div>
            <div class="sr-work-sub">
                Foto diproses langsung di memori perangkat Anda lalu diklasifikasikan ke 6 kategori sampah.
            </div>
            <div class="sr-work-grid">
                <div class="sr-white-card">
                    <div>
                        <div class="sr-white-head">
                            <div>
                                <div class="sr-file-name">{file_label}</div>
                                <div class="sr-sync-status">{escape(step1_status)}</div>
                            </div>
                            <div class="sr-black-chip">{escape(chip_text)}</div>
                        </div>
                        <div class="sr-bar-dark"></div>
                        <div class="sr-bar-light"></div>
                        <div class="sr-bar-light" style="width: 76%;"></div>
                    </div>
                    <div class="sr-preview-well">
                        {preview_inner_html}
                    </div>
                </div>
                <div class="sr-step-stack">
                    <div class="sr-step-card">
                        <div class="sr-step-row">
                            <span class="sr-step-title">1 · Validasi &amp; preprocessing citra</span>
                            <span class="sr-step-meta">224×224 RGB</span>
                        </div>
                        <div class="sr-step-desc">{escape(step1_desc)}</div>
                    </div>
                    <div class="sr-step-card">
                        <div class="sr-step-row">
                            <span class="sr-step-title">2 · Inferensi AI SORTARA</span>
                            <span class="sr-step-meta">Skor: {escape(conf_pct_str)}</span>
                        </div>
                        <div class="sr-step-desc">{escape(step2_desc)}</div>
                    </div>
                    <div class="{step3_class}">
                        <div class="sr-step-row">
                            <span class="sr-step-title">{escape(step3_title)}</span>
                        </div>
                        <div class="sr-step-desc">{escape(step3_desc)}</div>
                    </div>
                </div>
            </div>
        </div>
        """
    )

    # Jika hasil prediksi gagal karena error model (FR-13 / AT-08)
    if prediction is not None and not prediction.is_success:
        st.error(
            prediction.error_message or "Terjadi kegagalan saat menjalankan model AI.",
            title="Gagal memproses prediksi",
            icon=":material/warning:",
        )

    # Jika hasil prediksi berhasil, tampilkan REFERENSI 3 (4 Bento Boxes) & REFERENSI 5 (50/50 Split Card)
    if prediction is not None and prediction.is_success and rec is not None:
        if not rec.is_confident:
            st.warning(
                rec.low_confidence_message,
                title="Prediksi belum cukup meyakinkan",
                icon=":material/help_center:",
            )
            if prediction.quality_warning:
                st.caption(f"Catatan kualitas citra: {prediction.quality_warning}")
        else:
            short_decomp = rec.decomposition_time.split("(")[0].strip()
            short_bin = rec.bin_color_guide.split("(")[0].strip()

            # === REFERENSI 3: 4-BOX METRIC BENTO CARD (TIMER LAYOUT STYLE) ===
            st.html(
                f"""
                <div class="sr-bento-shell">
                    <div class="sr-bento-pill">
                        <span class="sr-dot-yellow"></span>
                        <span>Step 3 of 3 · Ringkasan hasil &amp; estimasi dekomposisi</span>
                    </div>
                    <div class="sr-bento-heading">
                        Sampah {escape(rec.category or "")} membutuhkan waktu {escape(short_decomp)} untuk terurai di alam
                    </div>
                    <div class="sr-bento-boxes">
                        <div class="sr-stat-tile">
                            <div class="sr-stat-val">{escape(rec.category or "-")}</div>
                            <div class="sr-stat-lbl">Kategori AI</div>
                        </div>
                        <div class="sr-stat-tile">
                            <div class="sr-stat-val">{escape(conf_pct_str)}</div>
                            <div class="sr-stat-lbl">Keyakinan</div>
                        </div>
                        <div class="sr-stat-tile">
                            <div class="sr-stat-val">{escape(short_bin)}</div>
                            <div class="sr-stat-lbl">Target Tong</div>
                        </div>
                        <div class="sr-stat-tile">
                            <div class="sr-stat-val">{escape(short_decomp)}</div>
                            <div class="sr-stat-lbl">Waktu Terurai</div>
                        </div>
                    </div>
                    <div class="sr-bento-bar">
                        <div class="sr-bento-bar-text">{escape(rec.examples)}</div>
                        <div class="sr-bento-bar-btn">{escape(rec.bin_color_guide)}</div>
                    </div>
                    <div class="sr-bento-foot">
                        Ambang batas keyakinan aktif: {confidence_threshold * 100:.0f}% · {escape(LOCAL_RULE_DISCLAIMER)}
                    </div>
                </div>
                """
            )

            # === REFERENSI 5: 50/50 SPLIT CARD (KIRI PUTIH LANGKAH PEMILAHAN — KANAN HITAM DAMPAK LINGKUNGAN) ===
            steps_html = "".join(
                f"<div style='margin-bottom:6px;'>{idx}. {escape(step)}</div>"
                for idx, step in enumerate(rec.preparation_steps, start=1)
            )
            upcycle_html = "".join(
                f"<div style='margin-bottom:6px;'>• {escape(idea)}</div>"
                for idea in rec.upcycling_ideas
            )

            st.html(
                f"""
                <div class="sr-split-shell">
                    <div class="sr-split-left">
                        <div class="sr-split-logo">{logo_img_html}</div>
                        <div class="sr-split-title">Panduan pemilahan &amp; guna ulang</div>
                        <div class="sr-split-sub">Langkah praktis menangani sampah {escape(rec.category or "")} sebelum dibuang.</div>

                        <div class="sr-field-lbl">Langkah persiapan pemilahan</div>
                        <div class="sr-field-box">{steps_html}</div>

                        <div class="sr-field-lbl">Ide guna ulang (Upcycling / DIY)</div>
                        <div class="sr-field-box">{upcycle_html}</div>

                        <div class="sr-btn-black-full">Target pembuangan: {escape(rec.bin_color_guide)}</div>
                        <div class="sr-or-divider">Manfaat daur ulang</div>
                        <div class="sr-btn-outline-full">{escape(rec.recycling_benefit)}</div>
                    </div>
                    <div class="sr-split-right">
                        <div>
                            <div style="font-size:0.75rem; font-weight:600; letter-spacing:0.08em; text-transform:uppercase; color:#ef4444; margin-bottom:10px;">
                                Sebab &amp; akibat jika dibuang sembarangan
                            </div>
                            <div class="sr-quote-text">
                                &ldquo;{escape(rec.littering_impact)}&rdquo;
                            </div>
                            <div class="sr-quote-author">
                                Edukasi Dampak Lingkungan SORTARA — Kategori {escape(rec.category or "")} ({escape(rec.decomposition_time)})
                            </div>
                        </div>
                    </div>
                </div>
                """
            )

        # Tabel distribusi probabilitas 6 kelas tetap tersedia di bagian bawah
        with st.expander("Lihat distribusi skor keyakinan 6 kelas", icon=":material/bar_chart:"):
            import pandas as pd

            prob_df = pd.DataFrame(
                [
                    {
                        "Kategori": cls_name,
                        "Probabilitas (%)": round(prob * 100.0, 2),
                    }
                    for cls_name, prob in prediction.class_probabilities.items()
                ]
            ).sort_values(by="Probabilitas (%)", ascending=False)
            st.dataframe(
                prob_df,
                hide_index=True,
                alt="Tabel distribusi skor keyakinan model untuk enam kategori sampah",
            )

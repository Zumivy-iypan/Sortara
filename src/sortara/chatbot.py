"""Chatbot FAQ 'Tanya SORTARA' dengan pembatasan konteks ketat seputar SORTARA & pengelolaan sampah."""

from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sortara.config import (
    CATEGORY_RULES,
    CLASS_LABELS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    LOCAL_RULE_DISCLAIMER,
    MAX_FILE_SIZE_MB,
)


@dataclass(frozen=True)
class FAQEntry:
    """Satu entri pengetahuan FAQ terstruktur milik SORTARA."""

    entry_id: str
    topic: str
    question: str
    patterns: tuple[str, ...]
    answer: str
    follow_ups: tuple[str, ...]


@dataclass(frozen=True)
class ChatResponse:
    """Hasil jawaban chatbot beserta status cakupan konteks dan tindak lanjut."""

    answer: str
    is_in_scope: bool
    matched_topic: str
    confidence: float
    source: str
    follow_ups: tuple[str, ...]


_SLANG_MAP: dict[str, str] = {
    "gmn": "gimana",
    "gmna": "gimana",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "gk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "bgt": "banget",
    "brp": "berapa",
    "kl": "kalau",
    "klo": "kalau",
    "kalo": "kalau",
    "pake": "pakai",
    "jg": "juga",
    "tp": "tapi",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "bs": "bisa",
    "ap": "apa",
    "dmn": "dimana",
    "knp": "kenapa",
    "bwt": "buat",
    "trus": "terus",
    "sm": "sama",
    "msk": "masuk",
    "sampah2": "sampah",
}

_GREETING_TOKENS: frozenset[str] = frozenset(
    {
        "halo",
        "hai",
        "helo",
        "hi",
        "hey",
        "hei",
        "yo",
        "oy",
        "oi",
        "p",
        "pagi",
        "siang",
        "sore",
        "malam",
        "permisi",
        "asalamualaikum",
        "salam",
        "tes",
        "test",
        "ping",
        "makasih",
        "trimakasih",
        "thanks",
        "thx",
        "tq",
        "oke",
        "ok",
        "sip",
        "siap",
        "mantap",
        "keren",
        "bagus",
        "baik",
        "paham",
        "mengerti",
        "noted",
        "bye",
        "dadah",
    }
)

_GREETING_FILLER_MODIFIERS: frozenset[str] = frozenset(
    {
        "sortara",
        "tara",
        "bot",
        "ai",
        "min",
        "admin",
        "kak",
        "bang",
        "bro",
        "sis",
        "teman",
        "sob",
        "ya",
        "yah",
        "dong",
        "nih",
        "deh",
        "banget",
        "banyak",
        "sekali",
        "semuanya",
        "selamat",
        "saya",
        "aku",
        "mau",
        "ingin",
        "boleh",
        "nanya",
        "tanya",
        "bertanya",
        "bantu",
        "tolong",
        "bisa",
        "ada",
        "apa",
        "kabar",
        "kabarnya",
        "siapa",
        "kamu",
        "anda",
        "coba",
        "sampai",
        "jumpa",
        "sama",
        "terima",
        "kasih",
        "you",
        "thank",
    }
)

_GREETING_PHRASES: tuple[str, ...] = (
    "terima kasih",
    "makasih banyak",
    "thank you",
    "selamat pagi",
    "selamat siang",
    "selamat sore",
    "selamat malam",
)

_CONVERSATIONAL_OPENER_PHRASES: tuple[str, ...] = (
    "apa kabar",
    "gimana kabarnya",
    "kamu siapa",
    "siapa kamu",
    "kamu bisa apa",
    "bisa bantu apa",
    "mau tanya",
    "mau nanya",
    "boleh tanya",
    "boleh nanya",
    "izin bertanya",
    "halo sortara",
    "hai sortara",
    "halo tara",
    "hai tara",
    "tanya tara",
    "coba tes",
    "test bot",
)

_CORE_ANCHOR_WORDS: frozenset[str] = frozenset(
    {
        "sortara",
        "tara",
        "sampah",
        "limbah",
        "tong",
        "pemilahan",
        "pilah",
        "memilah",
        "daur",
        "kompos",
        "komposter",
        "ecobrick",
        "plastik",
        "kertas",
        "kaca",
        "logam",
        "organik",
        "residu",
        "b3",
        "jelantah",
        "mobilenetv2",
        "klasifikasi",
        "live",
        "scanning",
        "scan",
    }
)

_DOMAIN_WORDS: frozenset[str] = frozenset(
    {
        # Aplikasi & Fitur SORTARA
        "sortara",
        "tara",
        "aplikasi",
        "web",
        "website",
        "fitur",
        "live",
        "scanning",
        "scan",
        "realtime",
        "kamera",
        "webcam",
        "upload",
        "unggah",
        "foto",
        "gambar",
        "tester",
        "sampel",
        "klasifikasi",
        "klasifikasikan",
        "deteksi",
        "prediksi",
        "model",
        "mobilenetv2",
        "onnx",
        "mediapipe",
        "akurasi",
        "evaluasi",
        "dataset",
        "ambang",
        "threshold",
        "keyakinan",
        "confidence",
        "slider",
        "privasi",
        "format",
        "jpg",
        "jpeg",
        "png",
        "buram",
        "gelap",
        "terang",
        "tema",
        "sidebar",
        "adit",
        "irfan",
        "panduan",
        "faq",
        # Sampah, Material & Pengelolaan Lingkungan
        "sampah",
        "limbah",
        "buang",
        "membuang",
        "pilah",
        "memilah",
        "pemilahan",
        "tong",
        "warna",
        "hijau",
        "kuning",
        "biru",
        "abu",
        "merah",
        "recycle",
        "recycling",
        "upcycle",
        "upcycling",
        "diy",
        "kompos",
        "komposter",
        "pengomposan",
        "ecobrick",
        "tpa",
        "terurai",
        "mengurai",
        "dekomposisi",
        "mikroplastik",
        "metana",
        "lindi",
        "lingkungan",
        "banjir",
        "polusi",
        "pencemaran",
        "b3",
        "berbahaya",
        "organik",
        "anorganik",
        "plastik",
        "botol",
        "gelas",
        "kresek",
        "sedotan",
        "styrofoam",
        "sachet",
        "saset",
        "bungkus",
        "kemasan",
        "kertas",
        "kardus",
        "koran",
        "majalah",
        "hvs",
        "karton",
        "kotak",
        "struk",
        "tisu",
        "tissue",
        "kaca",
        "beling",
        "pecah",
        "pecahan",
        "stoples",
        "toples",
        "cermin",
        "lampu",
        "neon",
        "logam",
        "kaleng",
        "aluminium",
        "besi",
        "baja",
        "seng",
        "kulit",
        "buah",
        "sayur",
        "sayuran",
        "daun",
        "makanan",
        "nasi",
        "tulang",
        "kopi",
        "teh",
        "ampas",
        "residu",
        "popok",
        "diapers",
        "pembalut",
        "puntung",
        "rokok",
        "masker",
        "baterai",
        "batere",
        "aki",
        "obat",
        "elektronik",
        "ewaste",
        "jelantah",
        "pet",
        "hdpe",
        "pp",
        "pvc",
        "ldpe",
        "ps",
        "kain",
        "baju",
        "sepatu",
        "karet",
        "kayu",
        "cangkang",
        "telur",
        "galon",
        "tutup",
        "sendok",
        "garpu",
        "mika",
        "foil",
        "tetrapak",
        "pizza",
        "kategori",
        "jenis",
        "sembarangan",
        "tempatnya",
        "penyakit",
        "nyamuk",
        "lalat",
        "bau",
        "menumpuk",
        "sungai",
        "laut",
        "selokan",
        "drainase",
    }
)

_INDONESIAN_STOP_WORDS: tuple[str, ...] = (
    "apa",
    "yang",
    "akan",
    "terjadi",
    "kalau",
    "aku",
    "saya",
    "kamu",
    "anda",
    "kita",
    "tidak",
    "pada",
    "di",
    "ke",
    "dari",
    "ini",
    "itu",
    "dan",
    "atau",
    "untuk",
    "dengan",
    "nya",
    "ya",
    "yah",
    "dong",
    "nih",
    "deh",
    "sih",
    "aja",
    "saja",
    "cuma",
    "bisa",
    "dapat",
    "jadi",
    "karena",
    "soalnya",
    "biar",
    "supaya",
    "agar",
    "tentang",
    "seputar",
    "adalah",
    "jika",
    "bila",
    "saat",
    "ketika",
    "masih",
    "sudah",
    "belum",
    "mau",
    "ingin",
    "lagi",
    "lebih",
    "paling",
    "sangat",
    "banget",
    "tolong",
    "coba",
)

_DOMAIN_PHRASES: tuple[str, ...] = (
    "daur ulang",
    "guna ulang",
    "tempat sampah",
    "bank sampah",
    "eco enzyme",
    "minyak jelantah",
    "cara pakai",
    "cara kerja",
    "cara foto",
    "mode gelap",
    "mode terang",
    "dark mode",
    "light mode",
    "confusion matrix",
    "test set",
    "sisa makanan",
    "kulit buah",
    "kotak pizza",
    "kaca pecah",
    "lampu neon",
    "baterai bekas",
    "obat kadaluarsa",
    "obat kedaluwarsa",
    "sampah elektronik",
    "e waste",
    "kertas berminyak",
    "botol plastik",
    "kaleng minuman",
    "tisu bekas",
    "tisu basah",
    "bungkus mie",
    "bungkus kopi",
    "gelas plastik",
    "kantong plastik",
    "plastik kresek",
    "tanya sortara",
    "tanya tara",
    "hasil klasifikasi",
    "hasil foto",
    "tong sampah",
    "waktu terurai",
    "lama terurai",
    "live scanning",
    "real time",
    "kotak deteksi",
    "kamera depan",
    "scan sampah",
    "onnx runtime",
)

_FOLLOWUP_CUES: tuple[str, ...] = (
    "penanganannya",
    "cara buangnya",
    "cara pilahnya",
    "tong apa",
    "tong mana",
    "warna tongnya",
    "lama terurainya",
    "berapa lama",
    "dampaknya",
    "manfaatnya",
    "ide upcycling",
    "ide daur ulang",
    "contohnya",
    "yang tadi",
    "barusan",
)

_SESSION_LAST_PHOTO_CUES: tuple[str, ...] = (
    "hasil klasifikasi tadi",
    "hasil foto tadi",
    "foto yang barusan",
    "prediksi tadi",
    "hasil tadi",
    "foto barusan",
    "klasifikasi barusan",
    "hasil scan tadi",
    "scan barusan",
)

_OFF_TOPIC_GUARD_WORDS: frozenset[str] = frozenset(
    {
        "presiden",
        "menteri",
        "pemilu",
        "politik",
        "partai",
        "resep",
        "masak",
        "memasak",
        "goreng",
        "bitcoin",
        "kripto",
        "crypto",
        "saham",
        "forex",
        "cuaca",
        "hujan",
        "gempa",
        "piala",
        "sepakbola",
        "bola",
        "nba",
        "film",
        "musik",
        "lagu",
        "artis",
        "selebriti",
        "anime",
        "game",
        "coding",
        "python",
        "javascript",
        "html",
        "css",
        "sql",
        "matematika",
        "kalkulus",
        "integral",
        "algoritma",
        "sejarah",
        "perang",
        "puisi",
        "dongeng",
        "cerpen",
        "pacar",
        "jodoh",
        "zodiak",
        "ramalan",
        "translasi",
        "terjemahkan",
    }
)

_FUZZY_DOMAIN_VOCAB: tuple[str, ...] = tuple(
    sorted(w for w in _DOMAIN_WORDS if len(w) >= 5)
)

_DEFAULT_FOLLOWUPS: tuple[str, ...] = (
    "Apa saja 6 kategori sampah yang didukung SORTARA?",
    "Bagaimana panduan warna tong sampah di SORTARA?",
    "Bagaimana cara mengambil foto agar hasil AI akurat?",
)

_OUT_OF_SCOPE_ANSWER: str = (
    "Waduh, maaf ya! Aku **Tara**, dan yang aku tahu cuma seputar **sampah, daur ulang, dan aplikasi SORTARA** "
    "aja nih. Jadi untuk topik di luar itu aku belum bisa bantu.\n\n"
    "Kalau ada pertanyaan soal pilah sampah atau cara pakai SORTARA, langsung tanya aja atau pilih saran di bawah!"
)


@dataclass(frozen=True)
class ItemGuidance:
    """Aturan cepat klasifikasi untuk benda sampah rumah tangga spesifik."""

    topic: str
    category_label: str
    bin_guide: str
    tip: str
    follow_ups: tuple[str, ...]


ITEM_CLASSIFICATION_MAP: dict[str, ItemGuidance] = {
    "kotak pizza": ItemGuidance(
        topic="Residu",
        category_label="Residu (Kertas/Kardus Berminyak)",
        bin_guide="Tong Abu-abu (Sampah Residu) atau pisahkan bagian bersih ke Tong Biru",
        tip=(
            "Bagian kardus yang terkena noda minyak keju atau saus **tidak dapat didaur ulang** menjadi bubur kertas "
            "dan harus dibuang ke **Tong Abu-abu (Residu)**. Jika tutup atasnya benar-benar bersih & kering, Anda bisa "
            "merobeknya dan memasukkannya ke **Tong Biru (Kertas)**."
        ),
        follow_ups=(
            "Apa saja contoh sampah Residu lainnya?",
            "Kenapa kertas kotor tidak bisa didaur ulang?",
            "Berapa lama sampah Kertas terurai?",
        ),
    ),
    "kardus berminyak": ItemGuidance(
        topic="Residu",
        category_label="Residu (Kardus Terkontaminasi Minyak)",
        bin_guide="Tong Abu-abu (Sampah Residu)",
        tip=(
            "Serat kertas atau kardus yang sudah meresap minyak sulit dipisahkan saat proses *pulping* pabrik daur ulang, "
            "sehingga sebaiknya dipisahkan ke **Tong Abu-abu (Residu)** atau dijadikan bahan bakar/kompos coklat secukupnya "
            "bila minyak nabati tidak berlebih."
        ),
        follow_ups=(
            "Bagaimana syarat sampah Kertas bisa didaur ulang?",
            "Apa saja contoh sampah Residu?",
        ),
    ),
    "kertas berminyak": ItemGuidance(
        topic="Residu",
        category_label="Residu",
        bin_guide="Tong Abu-abu (Sampah Residu)",
        tip=(
            "Kertas pembungkus gorengan, kertas nasi berminyak, dan tisu kotor termasuk **Residu** karena kontaminasi "
            "minyak merusak batch daur ulang kertas bersih."
        ),
        follow_ups=(
            "Bagaimana cara memilah sampah Kertas dengan benar?",
            "Apa dampak sampah Residu jika dicampur?",
        ),
    ),
    "struk belanja": ItemGuidance(
        topic="Residu",
        category_label="Residu (Kertas Termal / Struk)",
        bin_guide="Tong Abu-abu (Sampah Residu)",
        tip=(
            "Struk kasir atau resi ATM memakai kertas termal berlapis bahan kimia (seperti BPA/BPS), sehingga **tidak boleh** "
            "dicampur dengan kertas HVS/kardus daur ulang di Tong Biru. Masukkan ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Kertas apa saja yang aman masuk Tong Biru?",
            "Apa itu sampah Residu?",
        ),
    ),
    "tisu basah": ItemGuidance(
        topic="Residu",
        category_label="Residu",
        bin_guide="Tong Abu-abu (Sampah Residu)",
        tip=(
            "Tisu basah umumnya mengandung serat plastik sintetis sehingga tidak mudah hancur di air maupun kompos. "
            "Buang ke **Tong Abu-abu (Residu)**, jangan ke kloset atau Tong Biru."
        ),
        follow_ups=(
            "Bagaimana dengan tisu bekas biasa?",
            "Apa alternatif ramah lingkungan pengganti tisu?",
        ),
    ),
    "tisu bekas": ItemGuidance(
        topic="Residu",
        category_label="Residu",
        bin_guide="Tong Abu-abu (Sampah Residu)",
        tip=(
            "Tisu bekas berserat terlalu pendek dan sering terkontaminasi kotoran/cairan tubuh, sehingga tidak bisa didaur "
            "ulang di **Tong Biru (Kertas)**. Buang ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Kertas apa saja yang masuk kategori Kertas?",
            "Bagaimana cara mengurangi sampah Residu?",
        ),
    ),
    "minyak jelantah": ItemGuidance(
        topic="Penanganan Khusus (Minyak Jelantah)",
        category_label="Limbah Cair Khusus — Bukan 6 Kategori Padat",
        bin_guide="Wadah Botol Tertutup -> Pengepul Minyak Jelantah / Biodiesel",
        tip=(
            "**Jangan buang minyak jelantah ke wastafel, selokan, atau tanah** karena membeku menyumbat pipa dan mencemari "
            "air tanah. Dinginkan, saring, tampung ke dalam botol plastik/jeriken tertutup, lalu serahkan ke bank sampah "
            "atau titik pengumpulan jelantah untuk diolah menjadi biodiesel."
        ),
        follow_ups=(
            "Apa saja 6 kategori sampah yang didukung SORTARA?",
            "Bagaimana panduan penanganan sampah B3?",
        ),
    ),
    "baterai bekas": ItemGuidance(
        topic="Sampah B3 & Elektronik",
        category_label="Sampah B3 (Bahan Berbahaya & Beracun) — Di luar 6 kategori biasa",
        bin_guide="Dropbox Sampah B3 / E-Waste (Tong Merah jika tersedia)",
        tip=(
            "Baterai bekas mengandung logam berat (merkuri, timbal, litium) yang beracun jika bocor di TPA. "
            "**Jangan dicampur ke Tong Kuning atau Abu-abu biasa.** Rekatkan selotip di kutub baterai agar tidak korslet, "
            "simpan dalam wadah kering, lalu serahkan ke dropbox e-waste / fasilitas B3."
        ),
        follow_ups=(
            "Apa saja contoh sampah B3 lainnya?",
            "Apakah SORTARA mendeteksi sampah B3?",
        ),
    ),
    "lampu neon": ItemGuidance(
        topic="Sampah B3 & Elektronik",
        category_label="Sampah B3 (Mengandung Uap Merkuri)",
        bin_guide="Dropbox B3 / Pengumpulan Khusus (Tong Merah)",
        tip=(
            "Lampu neon/CFL mengandung merkuri berbahaya jika pecah di tempat sampah biasa. Bungkus dengan kemasan aslinya "
            "atau kardus tebal tanpa memecahkannya dan serahkan ke titik pengumpulan B3 setempat."
        ),
        follow_ups=(
            "Bagaimana cara aman membuang pecahan kaca botol biasa?",
            "Apa saja yang termasuk kategori Kaca di SORTARA?",
        ),
    ),
    "obat kadaluarsa": ItemGuidance(
        topic="Sampah B3 & Elektronik",
        category_label="Limbah Medis / B3 Rumah Tangga",
        bin_guide="Apotek / Puskesmas / Pengumpulan Limbah Medis",
        tip=(
            "Jangan membuang obat utuh langsung ke kloset atau tempat sampah terbuka karena dapat mencemari perairan atau "
            "disalahgunakan. Kembalikan ke apotek/fasilitas kesehatan yang menerima pemusnahan obat kedaluwarsa, atau ikuti "
            "panduan BPOM setempat."
        ),
        follow_ups=(
            "Masker bekas masuk kategori sampah apa?",
            "Apa itu kategori Residu di SORTARA?",
        ),
    ),
    "obat kedaluwarsa": ItemGuidance(
        topic="Sampah B3 & Elektronik",
        category_label="Limbah Medis / B3 Rumah Tangga",
        bin_guide="Apotek / Puskesmas / Pengumpulan Limbah Medis",
        tip=(
            "Serahkan obat kedaluwarsa ke fasilitas kesehatan/apotek pengumpul limbah farmasi setempat agar tidak "
            "mencemari air tanah atau disalahgunakan."
        ),
        follow_ups=(
            "Bagaimana cara membuang masker sekali pakai?",
            "Apa saja 6 kategori sampah di SORTARA?",
        ),
    ),
    "hp rusak": ItemGuidance(
        topic="Sampah B3 & Elektronik",
        category_label="Sampah Elektronik (E-Waste / B3)",
        bin_guide="Dropbox E-Waste Resmi / Service Center",
        tip=(
            "Perangkat elektronik seperti HP rusak, charger, atau kabel mengandung logam mulia sekaligus komponen baterai/B3. "
            "Hapus data pribadi, lalu serahkan ke titik dropbox e-waste resmi agar komponennya didaur ulang aman."
        ),
        follow_ups=(
            "Bagaimana penanganan baterai bekas?",
            "Apa itu kategori Logam?",
        ),
    ),
    "kabel bekas": ItemGuidance(
        topic="Sampah B3 & Elektronik",
        category_label="Sampah Elektronik (E-Waste)",
        bin_guide="Dropbox E-Waste / Bank Sampah Elektronik",
        tip=(
            "Kabel bekas mengandung tembaga berbalut PVC yang termasuk kategori elektronik (*e-waste*). Kumpulkan terpisah "
            "dari sampah organik/plastik biasa untuk diserahkan ke pengelola e-waste atau bank sampah."
        ),
        follow_ups=(
            "Apa saja contoh kategori Logam?",
            "Apakah SORTARA mendukung sampah elektronik?",
        ),
    ),
    "botol aqua": ItemGuidance(
        topic="Plastik",
        category_label="Plastik (Kode #1 PET)",
        bin_guide=CATEGORY_RULES["Plastik"].bin_color_guide,
        tip=(
            "Botol air mineral berbahan PET bernilai daur ulang tinggi. Kosongkan airnya, bilas singkat jika perlu, "
            "lepaskan label/tutup, lalu pipihkan sebelum dimasukkan ke **Tong Kuning**."
        ),
        follow_ups=(
            "Berapa lama botol plastik terurai di alam?",
            "Apa ide upcycling untuk botol plastik?",
        ),
    ),
    "botol plastik": ItemGuidance(
        topic="Plastik",
        category_label="Plastik",
        bin_guide=CATEGORY_RULES["Plastik"].bin_color_guide,
        tip=(
            "Kosongkan isi botol, bilas singkat agar tidak bau, remukkan/pipihkan untuk menghemat ruang, dan masukkan "
            "ke **Tong Kuning (Anorganik / Daur Ulang)**."
        ),
        follow_ups=(
            "Apa manfaat mendaur ulang sampah Plastik?",
            "Ide guna ulang botol plastik bekas?",
        ),
    ),
    "gelas plastik": ItemGuidance(
        topic="Plastik",
        category_label="Plastik (umumnya #5 PP)",
        bin_guide=CATEGORY_RULES["Plastik"].bin_color_guide,
        tip=(
            "Cuci sisa minuman manis pada gelas plastik dan buang plastik penutup (*lid* tipis) ke **Residu** bila berlapis "
            "aluminium tipis, sedangkan badan gelasnya masuk ke **Tong Kuning**."
        ),
        follow_ups=(
            "Sedotan plastik masuk kategori apa?",
            "Bagaimana cara memilah sampah Plastik?",
        ),
    ),
    "kantong kresek": ItemGuidance(
        topic="Plastik",
        category_label="Plastik (Film / LDPE-HDPE) atau Residu jika kotor",
        bin_guide="Tong Kuning (jika bersih) / Tong Abu-abu (jika berminyak atau kotor)",
        tip=(
            "Gunakan ulang kantong kresek yang masih bersih sebagai pelapis tempat sampah atau belanja ulang. Jika bersih "
            "dan dikumpulkan terpisah ke bank sampah penerima kresek, masukkan ke **Tong Kuning**; bila kotor terkena "
            "kuah/minyak, masukkan ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Apa itu Ecobrick untuk plastik tipis?",
            "Dampak plastik terhadap saluran air?",
        ),
    ),
    "sedotan": ItemGuidance(
        topic="Plastik",
        category_label="Plastik (sering ditolak mesin sortir kecil -> Residu)",
        bin_guide="Tong Abu-abu (Residu) atau botol Ecobrick",
        tip=(
            "Meski berbahan plastik (#5 PP), ukuran sedotan yang sangat kecil sering lolos dari mesin pemilah di pusat "
            "daur ulang. Kumpulkan bersih untuk dijadikan bahan isian **Ecobrick** atau buang ke **Tong Abu-abu**."
        ),
        follow_ups=(
            "Apa ide daur ulang atau Ecobrick?",
            "Kategori Plastik mencakup benda apa saja?",
        ),
    ),
    "styrofoam": ItemGuidance(
        topic="Residu",
        category_label="Residu (Polistirena #6 PS)",
        bin_guide="Tong Abu-abu (Sampah Residu)",
        tip=(
            "Kotak makanan styrofoam (EPS) sangat ringan namun memakan tempat dan hampir tidak diterima oleh bank sampah "
            "konvensional, terutama jika sudah terkena minyak makanan. Buang ke **Tong Abu-abu (Residu)** dan kurangi "
            "pemakaiannya dengan membawa wadah makan pakai ulang."
        ),
        follow_ups=(
            "Apa saja contoh sampah Residu lainnya?",
            "Kenapa sampah Residu perlu dipisah?",
        ),
    ),
    "bungkus mie": ItemGuidance(
        topic="Residu",
        category_label="Residu (Kemasan Sachet Komposit Multilapis)",
        bin_guide="Tong Abu-abu (Sampah Residu) atau bersihkan untuk Ecobrick",
        tip=(
            "Bungkus mie instan, kopi sachet, dan jajanan terdiri dari beberapa lapis plastik dan aluminium tipis sehingga "
            "sulit didaur ulang biasa. Masukkan ke **Tong Abu-abu (Residu)**, atau cuci & keringkan lalu padatkan menjadi **Ecobrick**."
        ),
        follow_ups=(
            "Bagaimana cara membuat Ecobrick sederhana?",
            "Apa perbedaan Plastik daur ulang dan Residu?",
        ),
    ),
    "sachet": ItemGuidance(
        topic="Residu",
        category_label="Residu (Kemasan Multilapis)",
        bin_guide="Tong Abu-abu (Sampah Residu) atau Ecobrick",
        tip=(
            "Kemasan sachet berlapis foil tidak dapat dilebur menjadi bijih plastik murni seperti botol PET. Pisahkan ke "
            "**Tong Abu-abu (Residu)** atau manfaatkan bersih-kering sebagai isian **Ecobrick**."
        ),
        follow_ups=(
            "Apa manfaat memisahkan sampah Residu?",
            "Apa saja 6 kategori SORTARA?",
        ),
    ),
    "kardus paket": ItemGuidance(
        topic="Kertas",
        category_label="Kertas & Kardus",
        bin_guide=CATEGORY_RULES["Kertas"].bin_color_guide,
        tip=(
            "Kardus paket sangat bagus untuk didaur ulang! Lepaskan lakban/selotip plastik serta resi termal, pastikan "
            "kardus tetap kering, lalu lipat rata sebelum ditaruh ke **Tong Biru**."
        ),
        follow_ups=(
            "Berapa lama kertas dan kardus terurai?",
            "Manfaat mendaur ulang 1 ton kertas?",
        ),
    ),
    "kertas hvs": ItemGuidance(
        topic="Kertas",
        category_label="Kertas",
        bin_guide=CATEGORY_RULES["Kertas"].bin_color_guide,
        tip=(
            "Manfaatkan sisi balik yang masih kosong sebagai kertas buram terlebih dahulu, lalu kumpulkan tanpa tercampur "
            "sampah basah menuju **Tong Biru (Khusus Kertas & Kardus)**."
        ),
        follow_ups=(
            "Apakah tisu dan struk belanja masuk Tong Biru?",
            "Ide guna ulang kertas bekas?",
        ),
    ),
    "koran": ItemGuidance(
        topic="Kertas",
        category_label="Kertas",
        bin_guide=CATEGORY_RULES["Kertas"].bin_color_guide,
        tip="Jaga koran bekas tetap kering dan bersih, ikat rapi, lalu arahkan ke **Tong Biru** atau bank sampah kertas.",
        follow_ups=(
            "Apa manfaat daur ulang kertas?",
            "Berapa lama kertas terurai di alam?",
        ),
    ),
    "kaleng soda": ItemGuidance(
        topic="Logam",
        category_label="Logam (Aluminium)",
        bin_guide=CATEGORY_RULES["Logam"].bin_color_guide,
        tip=(
            "Kaleng aluminium memiliki nilai daur ulang sangat tinggi dan menghemat hingga 95% energi dibanding menambang "
            "bijih baru. Kosongkan, bilas ringan, dan masukkan ke **Tong Kuning**."
        ),
        follow_ups=(
            "Berapa lama kaleng logam terurai?",
            "Ide upcycling kaleng bekas?",
        ),
    ),
    "kaleng susu": ItemGuidance(
        topic="Logam",
        category_label="Logam (Kaleng Baja/Tinplate)",
        bin_guide=CATEGORY_RULES["Logam"].bin_color_guide,
        tip=(
            "Cuci bersih sisa susu kental manis atau makanan kaleng agar tidak mengundang semut/tikus, waspadai tepi tutup "
            "yang tajam, lalu masukkan ke **Tong Kuning**."
        ),
        follow_ups=(
            "Apa dampak kaleng logam jika dibuang sembarangan?",
            "Berapa lama logam terurai di alam?",
        ),
    ),
    "aluminium foil": ItemGuidance(
        topic="Logam",
        category_label="Logam (atau Residu jika sangat berminyak)",
        bin_guide="Tong Kuning (jika bersih dikepal) / Tong Abu-abu (jika kotor berminyak)",
        tip=(
            "Aluminium foil yang masih bersih dari sisa makanan dapat dibersihkan dan digulung menjadi bola sebesar kepalan "
            "tangan agar terdeteksi di **Tong Kuning**. Jika penuh lemak/gosong, buang ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Apa saja contoh sampah Logam di SORTARA?",
            "Bagaimana cara membersihkan wadah logam sebelum dibuang?",
        ),
    ),
    "botol kaca": ItemGuidance(
        topic="Kaca",
        category_label="Kaca",
        bin_guide=CATEGORY_RULES["Kaca"].bin_color_guide,
        tip=(
            "Botol kaca bisa didaur ulang 100% berulang kali tanpa turun kualitas. Kosongkan & bilas isi botol, tutup rapat, "
            "dan taruh secara hati-hati ke **Tong Kuning**."
        ),
        follow_ups=(
            "Bagaimana jika botol kaca sudah pecah?",
            "Berapa lama kaca terurai?",
        ),
    ),
    "botol kecap": ItemGuidance(
        topic="Kaca",
        category_label="Kaca",
        bin_guide=CATEGORY_RULES["Kaca"].bin_color_guide,
        tip=(
            "Bilas sisa kecap atau saus dari dalam botol kaca hingga tidak mengundang serangga, lalu salurkan ke "
            "**Tong Kuning** atau gunakan ulang sebagai vas hidroponik meja."
        ),
        follow_ups=(
            "Apa ide upcycling dari botol atau stoples kaca?",
            "Apakah cermin dan lampu masuk kategori Kaca SORTARA?",
        ),
    ),
    "stoples": ItemGuidance(
        topic="Kaca",
        category_label="Kaca",
        bin_guide=CATEGORY_RULES["Kaca"].bin_color_guide,
        tip=(
            "Stoples kaca sangat cocok dicuci untuk dipakai ulang (*upcycle*) sebagai wadah bumbu dapur/kopi, atau ditaruh "
            "ke **Tong Kuning** dalam keadaan kosong."
        ),
        follow_ups=(
            "Berapa lama kaca terurai di alam?",
            "Bagaimana menangani pecahan kaca yang aman?",
        ),
    ),
    "beling": ItemGuidance(
        topic="Kaca",
        category_label="Kaca (Pecahan Kaca — Penanganan Aman)",
        bin_guide="Tong Kuning / Titik Kaca (terbungkus aman)",
        tip=(
            "Jangan buang beling atau pecahan kaca secara terbuka! Bungkus rapat pecahan kaca menggunakan kardus tebal atau "
            "koran berlapis, rekatkan selotip, dan beri tulisan **'AWAS KACA PECAH'** agar petugas kebersihan tidak terluka."
        ),
        follow_ups=(
            "Apakah cermin dan bohlam bisa dicampur dengan botol kaca?",
            "Berapa lama kaca bertahan di tanah?",
        ),
    ),
    "cermin": ItemGuidance(
        topic="Kaca",
        category_label="Residu / Kaca Berlapis Khusus (Tidak bisa dicampur botol kaca)",
        bin_guide="Tong Abu-abu (terbungkus kardus tebal bertanda peringatan)",
        tip=(
            "Meskipun sama-sama kaca, cermin memiliki lapisan perak/kimia di bagian belakang sehingga titik lelehnya berbeda "
            "dari botol kaca biasa. Bungkus aman dengan kardus dan masukkan ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Kaca jenis apa saja yang masuk kategori Kaca daur ulang?",
            "Cara membungkus pecahan kaca yang aman?",
        ),
    ),
    "kulit pisang": ItemGuidance(
        topic="Organik",
        category_label="Organik",
        bin_guide=CATEGORY_RULES["Organik"].bin_color_guide,
        tip=(
            "Kulit pisang dan kulit buah lainnya sangat cepat terurai dan kaya kalium untuk tanaman. Potong kecil lalu "
            "masukkan ke **Tong Hijau (Organik)** atau wadah komposter rumah tangga."
        ),
        follow_ups=(
            "Bagaimana cara mengolah sampah Organik menjadi Eco-Enzyme?",
            "Apa bahaya jika sampah organik tercampur plastik di TPA?",
        ),
    ),
    "kulit buah": ItemGuidance(
        topic="Organik",
        category_label="Organik",
        bin_guide=CATEGORY_RULES["Organik"].bin_color_guide,
        tip=(
            "Masukkan ke **Tong Hijau (Organik)**. Kulit buah segar seperti jeruk atau nanas juga bisa difermentasi "
            "bersama gula merah dan air (perbandingan 3:1:10) menjadi **Eco-Enzyme** pembersih alami!"
        ),
        follow_ups=(
            "Berapa lama sampah organik terurai?",
            "Apa manfaat pengomposan di rumah?",
        ),
    ),
    "sisa nasi": ItemGuidance(
        topic="Organik",
        category_label="Organik",
        bin_guide=CATEGORY_RULES["Organik"].bin_color_guide,
        tip=(
            "Sisa makanan seperti nasi atau sayur merupakan sampah **Organik**. Pastikan tidak tercampur plastik, karet "
            "gelang, atau tusuk gigi, lalu buang ke **Tong Hijau** atau biopori/komposter."
        ),
        follow_ups=(
            "Kenapa sampah organik menghasilkan gas metana di TPA?",
            "Contoh ide upcycling sampah organik?",
        ),
    ),
    "ampas kopi": ItemGuidance(
        topic="Organik",
        category_label="Organik",
        bin_guide=CATEGORY_RULES["Organik"].bin_color_guide,
        tip=(
            "Ampas kopi kaya nitrogen untuk kompos tanaman dan bisa digunakan langsung sebagai penyerap bau alami di kulkas "
            "setelah dikeringkan, lalu masuk ke **Tong Hijau (Organik)**."
        ),
        follow_ups=(
            "Bagaimana dengan kantong teh celup?",
            "Cara mengolah sampah organik di rumah?",
        ),
    ),
    "kantong teh": ItemGuidance(
        topic="Organik",
        category_label="Organik (isi daun teh) / Cek bahan kantongnya",
        bin_guide="Daun teh ke Tong Hijau (Organik); tali/klip/kantong sintetis ke Residu",
        tip=(
            "Banyak kantong teh celup modern memakai segel plastik PP atau staples logam. Sobek kantongnya: tuang **ampas "
            "daun teh** ke **Tong Hijau (Organik)** untuk kompos, dan buang kantong/benang sintetis ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Apa saja contoh sampah Organik?",
            "Mengapa sampah organik harus dipisah dari plastik?",
        ),
    ),
    "cangkang telur": ItemGuidance(
        topic="Organik",
        category_label="Organik",
        bin_guide=CATEGORY_RULES["Organik"].bin_color_guide,
        tip=(
            "Bilas singkat cangkang telur, remukkan hingga halus, lalu masukkan ke **Tong Hijau** atau campurkan langsung "
            "ke kompos/media tanam sebagai sumber kalsium alami."
        ),
        follow_ups=(
            "Berapa lama sampah organik terurai?",
            "Cara membuat kompos sederhana dari sampah dapur?",
        ),
    ),
    "daun kering": ItemGuidance(
        topic="Organik",
        category_label="Organik (Bahan Karbon / Coklat Kompos)",
        bin_guide=CATEGORY_RULES["Organik"].bin_color_guide,
        tip=(
            "Jangan membakar daun kering karena asapnya mencemari udara! Masukkan ke **Tong Hijau** atau campurkan dengan "
            "sisa sayur di komposter sebagai penyeimbang unsur karbon agar kompos tidak bau."
        ),
        follow_ups=(
            "Manfaat mengolah sampah organik jadi kompos?",
            "Bahaya sampah organik di TPA tertutup?",
        ),
    ),
    "popok": ItemGuidance(
        topic="Residu",
        category_label="Residu",
        bin_guide=CATEGORY_RULES["Residu"].bin_color_guide,
        tip=(
            "Popok sekali pakai dan pembalut mengandung gel penyerap polimer (*SAP*) serta lapisan plastik yang tidak dapat "
            "didaur ulang. Kosongkan kotoran ke kloset, lipat dan rekatkan rapat, lalu buang ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Apa saja contoh kategori Residu lainnya?",
            "Berapa lama residu terurai?",
        ),
    ),
    "pembalut": ItemGuidance(
        topic="Residu",
        category_label="Residu",
        bin_guide=CATEGORY_RULES["Residu"].bin_color_guide,
        tip=(
            "Pembalut sekali pakai termasuk kategori **Residu**. Bungkus rapi menggunakan kertas/pembungkusnya sebelum "
            "dimasukkan ke **Tong Abu-abu** dan jangan dibuang ke saluran kloset."
        ),
        follow_ups=(
            "Bagaimana dengan tisu dan popok?",
            "Panduan lengkap warna tong sampah?",
        ),
    ),
    "masker": ItemGuidance(
        topic="Residu",
        category_label="Residu (Kebersihan Khusus)",
        bin_guide="Tong Abu-abu (Sampah Residu) dalam kantong tertutup",
        tip=(
            "Masker medis sekali pakai terbuat dari serat *polypropylene* non-woven dan berpotensi membawa kuman. "
            "Gunting tali telinga atau lipat masker bekas pakai, bungkus terpisah, dan buang ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Kenapa sampah Residu tidak boleh masuk tong daur ulang?",
            "Apa saja 6 kategori SORTARA?",
        ),
    ),
    "puntung rokok": ItemGuidance(
        topic="Residu",
        category_label="Residu (Filter Selulosa Asetat)",
        bin_guide="Tong Abu-abu (Sampah Residu) — pastikan api padam total",
        tip=(
            "Filter puntung rokok adalah plastik selulosa asetat yang sangat lambat terurai dan mengandung residu nikotin/tar "
            "beracun. Pastikan bara sudah benar-benar padam lalu buang ke **Tong Abu-abu (Residu)**."
        ),
        follow_ups=(
            "Apa saja contoh sampah Residu di SORTARA?",
            "Apa dampak limbah B3 dan residu?",
        ),
    ),
}

# Urutkan pola kunci dari frasa terpanjang agar frasa majemuk ("kotak pizza", "tisu basah") selalu menang lebih dulu
_SORTED_ITEM_KEYS: tuple[str, ...] = tuple(
    sorted(ITEM_CLASSIFICATION_MAP.keys(), key=lambda s: (-len(s.split()), -len(s)))
)


def normalize_text(text: str) -> str:
    """Menormalisasi teks input (huruf kecil, hapus tanda baca, ubah singkatan umum Indonesia)."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    raw_tokens = cleaned.split()
    normalized_tokens = [_SLANG_MAP.get(tok, tok) for tok in raw_tokens]
    return " ".join(normalized_tokens)


def tokenize_text(normalized_text: str) -> set[str]:
    """Mengubah teks ternormalisasi menjadi himpunan token kata unik."""
    return set(normalized_text.split())


def _collapse_repeats(word: str) -> str:
    """Meringkas huruf berulang pada sapaan santai (mis. 'haii' -> 'hai', 'okeee' -> 'oke')."""
    return re.sub(r"(.)\1+", r"\1", word)


def _correct_domain_typos(normalized_text: str) -> str:
    """Memperbaiki salah ketik ringan pada kosakata domain agar pencocokan item & TF-IDF tetap akurat."""
    corrected: list[str] = []
    for tok in normalized_text.split():
        if len(tok) >= 5 and tok not in _DOMAIN_WORDS and tok not in _OFF_TOPIC_GUARD_WORDS:
            close = difflib.get_close_matches(tok, _FUZZY_DOMAIN_VOCAB, n=1, cutoff=0.84)
            corrected.append(close[0] if close else tok)
        else:
            corrected.append(tok)
    return " ".join(corrected)


def _contains_phrase(normalized_text: str, phrase: str) -> bool:
    """Mencocokkan frasa utuh berbasis batas kata regex agar tidak salah menebak substring."""
    norm_phrase = normalize_text(phrase)
    if not norm_phrase:
        return False
    return re.search(rf"(?<!\w){re.escape(norm_phrase)}(?!\w)", normalized_text) is not None


def _load_eval_summary() -> tuple[str, int, int]:
    """Membaca metrik evaluasi nyata dari evaluation_report.json jika tersedia."""
    report_path = DEFAULT_MODEL_PATH.parent / "evaluation_report.json"
    acc_str = "92,44%"
    total_imgs = 1500
    test_count = 225
    if report_path.exists():
        try:
            data: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
            acc_val = float(data["test_metrics"]["overall_accuracy"]) * 100.0
            acc_str = f"{acc_val:.2f}%".replace(".", ",")
            total_imgs = int(data["dataset_summary"]["total_images"])
            test_count = int(data["dataset_summary"]["test_count"])
        except Exception:
            pass
    return acc_str, total_imgs, test_count


def _format_category_answer(category_name: str, aspect: str = "full") -> str:
    """Menyusun jawaban ramah sehari-hari dari aturan resmi CATEGORY_RULES."""
    rule = CATEGORY_RULES[category_name]
    if aspect == "time":
        return (
            f"Kalau kategori **{rule.category}**, waktu terurainya sekitar **{rule.decomposition_time}**.\n\n"
            f"- **Bahaya kalau dibuang sembarangan:** {rule.littering_impact}\n"
            f"- **Saran buangnya:** {rule.bin_color_guide}"
        )
    if aspect == "bin":
        return (
            f"Sampah kategori **{rule.category}** bisa kamu arahkan ke **{rule.bin_color_guide}** ya.\n\n"
            f"**Tips sebelum buang:** {rule.handling_advice}"
        )
    if aspect == "impact":
        return (
            f"Ini dampak kalau sampah **{rule.category}** dibuang sembarangan:\n"
            f"{rule.littering_impact}\n\n"
            f"**Untungnya kalau didaur ulang:** {rule.recycling_benefit}"
        )
    if aspect == "upcycle":
        ideas_md = "\n".join(f"- {idea}" for idea in rule.upcycling_ideas)
        return (
            f"Banyak lho barang kategori **{rule.category}** yang masih bisa dipakai ulang!\n"
            f"{ideas_md}\n\n"
            f"**Manfaatnya buat lingkungan:** {rule.recycling_benefit}"
        )

    steps_md = "\n".join(f"{idx}. {step}" for idx, step in enumerate(rule.preparation_steps, start=1))
    ideas_md = "\n".join(f"- {idea}" for idea in rule.upcycling_ideas)
    return (
        f"Ini dia panduan lengkap dari Tara buat kategori **{rule.category}**:\n\n"
        f"- **Contoh bendanya:** {rule.examples}\n"
        f"- **Masuk tong mana:** {rule.bin_color_guide}\n"
        f"- **Lama terurai di alam:** {rule.decomposition_time}\n\n"
        f"**Langkah gampang sebelum dibuang:**\n{steps_md}\n\n"
        f"**Catatan penanganan:** {rule.handling_advice}\n\n"
        f"**Ide kreatif (Upcycling):**\n{ideas_md}\n\n"
        f"**Dampak kalau dibuang sembarangan:** {rule.littering_impact}"
    )


def _build_faq_entries() -> list[FAQEntry]:
    """Membangun basis pengetahuan FAQ lengkap SORTARA & pemilahan sampah dengan gaya santai Tara."""
    acc_str, total_imgs, test_count = _load_eval_summary()
    thresh_pct = int(round(DEFAULT_CONFIDENCE_THRESHOLD * 100))

    categories_lines = "\n".join(
        f"- **{cat}** -> *{CATEGORY_RULES[cat].bin_color_guide}* (Contoh: {CATEGORY_RULES[cat].examples})"
        for cat in CLASS_LABELS
    )

    entries: list[FAQEntry] = [
        FAQEntry(
            entry_id="about_sortara",
            topic="Tentang SORTARA",
            question="Apa itu SORTARA dan apa fungsinya?",
            patterns=(
                "apa itu sortara",
                "siapa itu tara",
                "jelaskan tentang sortara",
                "fungsi aplikasi sortara",
                "web apa ini",
                "tanya tara bisa apa",
                "tanya sortara bisa apa",
                "kegunaan website ini",
                "fitur utama sortara",
            ),
            answer=(
                "**SORTARA** (*Sort Smarter. Waste Better.*) itu web pintar berbasis AI yang bantu kamu mengenali "
                "jenis sampah lewat **Live Scanning real-time** maupun **satu foto**! Nanti langsung kelihatan "
                "jenis sampahnya, masuk tong warna apa, lama terurainya, sampai ide daur ulang dan dampaknya buat lingkungan.\n\n"
                "Saat ini SORTARA mendukung **6 kategori sampah** (*Plastik, Kertas, Kaca, Logam, Organik, dan Residu*), "
                "dan bisa kamu pakai gratis di HP maupun laptop tanpa perlu bikin akun."
            ),
            follow_ups=(
                "Jelaskan cara kerja fitur Live Scanning di SORTARA!",
                "Apa saja 6 kategori sampah yang didukung SORTARA?",
                "Bagaimana cara menggunakan klasifikasi foto di SORTARA?",
            ),
        ),
        FAQEntry(
            entry_id="live_scanning",
            topic="Live Scanning",
            question="Bagaimana cara kerja fitur Live Scanning di SORTARA?",
            patterns=(
                "live scanning",
                "fitur live scanning",
                "cara pakai live scanning",
                "jelasin soal fitur live scanning",
                "jelaskan fitur live scanning",
                "scan real time kamera depan",
                "kotak deteksi bergerak live",
                "kenapa kamera live scanning tidak deteksi wajah",
            ),
            answer=(
                "**Live Scanning** adalah fitur unggulan terbaru di **SORTARA** (ada di posisi paling atas menu *Workspace* di sidebar) "
                "buat memindai sampah secara *real-time*!\n\n"
                "**Cara kerjanya:**\n"
                "1. **Kamera Otomatis & Smart Mirror:** Begitu menu **Live Scanning** dibuka, kamera langsung menyala (di PC/laptop atau kamera depan HP tampil dengan efek cermin natural, sedangkan kamera belakang HP tampil normal tanpa mirror, dan kamera virtual seperti OBS otomatis dilewati).\n"
                "2. **Kotak Deteksi AR + Abaikan Manusia & Penjaga Bukan Sampah:** MediaPipe (`ObjectDetector`, `FaceDetector`, & `HandLandmarker`) mengunci **benda sampah yang kamu pegang** dengan kotak AR bergerak — objek manusia dan barang latar diabaikan agar layar tetap fokus menampilkan panduan *Arahkan satu benda sampah ke depan kamera*. Jika objek yang sama dipindai berulang dengan keyakinan di bawah **20%**, sistem otomatis menandainya sebagai **Bukan Sampah**.\n"
                "3. **Klasifikasi Instan (~6 ms):** Potongan persegi 1:1 di dalam kotak dikirim ke model MobileNetV2 **ONNX Runtime + 2-view TTA** (`~94,44%` akurasi uji) dengan penstabil multi-frame supaya label tidak berkedip.\n"
                "4. **Info Langsung di Bawah Kamera:** Langsung tampil **Kategori Sampah**, **Warna Tong**, **Persentase Keyakinan**, penjelasan singkat, serta tombol **Tanya Tara tentang ...**.\n\n"
                "Untuk kembali, klik **Kembali ke klasifikasi foto** di atas kamera (kamera otomatis mati saat keluar halaman demi privasi)."
            ),
            follow_ups=(
                "Bagaimana tips agar hasil Live Scanning lebih akurat?",
                "Apakah video Live Scanning disimpan oleh server?",
                "Kenapa Live Scanning di HP lewat Wi-Fi butuh HTTPS?",
            ),
        ),
        FAQEntry(
            entry_id="six_categories",
            topic="6 Kategori Sampah",
            question="Apa saja 6 kategori sampah yang didukung SORTARA?",
            patterns=(
                "kategori sampah apa saja",
                "cakupan kategori",
                "jenis sampah yang bisa dikenali",
                "berapa kelas model sortara",
                "daftar 6 kategori",
                "klasifikasi apa saja",
            ),
            answer=(
                f"Saat ini SORTARA bisa mengenali **{len(CLASS_LABELS)} kategori sampah utama**:\n\n"
                f"{categories_lines}\n\n"
                "Kalau mau lihat katalog lengkap sama gambar tong berwarnanya, kamu bisa cek menu "
                "**Cakupan 6 kategori & tong** di sidebar sebelah kiri ya."
            ),
            follow_ups=(
                "Bagaimana panduan warna tong sampah di SORTARA?",
                "Apakah baterai dan limbah B3 termasuk 6 kategori ini?",
                "Bagaimana jika foto memuat lebih dari satu benda?",
            ),
        ),
        FAQEntry(
            entry_id="bin_colors",
            topic="Warna Tong Sampah",
            question="Bagaimana panduan warna tong sampah di SORTARA?",
            patterns=(
                "arti warna tong sampah",
                "panduan warna tempat sampah",
                "tong hijau kuning biru abu abu",
                "masuk tong warna apa",
                "warna tong plastik kertas organik kaca logam residu",
                "perbedaan tong warna",
            ),
            answer=(
                "Biar nggak bingung pas mau buang sampah, ini panduan warna tong yang dipakai SORTARA:\n\n"
                "- **Tong Hijau (Organik):** Buat sisa makanan, kulit buah, sayuran, dan daun kering yang gampang membusuk/dikomposkan.\n"
                "- **Tong Kuning (Anorganik Daur Ulang):** Buat botol & wadah **Plastik**, **Kaleng Logam**, serta **Botol/Stoples Kaca** kosong.\n"
                "- **Tong Biru (Khusus Kertas):** Buat **Kertas** HVS, koran, majalah, dan kardus kering yang bersih dari minyak.\n"
                "- **Tong Abu-abu (Residu / Sisa Akhir):** Buat sampah **Residu** yang susah didaur ulang seperti sachet berlapis, popok, tisu kotor, dan styrofoam.\n"
                "- **Tong Merah / Dropbox Khusus (B3):** Buat limbah beracun kayak baterai bekas, lampu neon, obat kedaluwarsa, dan elektronik."
            ),
            follow_ups=(
                "Kotak pizza berminyak masuk tong warna apa?",
                "Berapa lama sampah Plastik terurai?",
                "Bagaimana cara memilah sampah Organik menjadi kompos?",
            ),
        ),
        FAQEntry(
            entry_id="how_to_use",
            topic="Cara Pakai Aplikasi",
            question="Bagaimana cara menggunakan SORTARA untuk mengklasifikasikan sampah?",
            patterns=(
                "cara pakai sortara",
                "bagaimana cara menggunakan web ini",
                "opsi input gambar",
                "cara foto sampah",
                "cara upload gambar tester",
                "langkah klasifikasi sampah",
            ),
            answer=(
                "Gampang banget! Kamu punya **2 mode utama** di sidebar *Workspace*:\n\n"
                "- **Live Scanning (Menu Teratas):** Cukup buka halamannya, kamera depan otomatis aktif dan langsung mengunci sampah yang kamu pegang secara *real-time*.\n"
                "- **Klasifikasi foto (3 Opsi Input):**\n"
                "  1. **Buka Kamera:** Potret langsung 1 objek sampah pakai kamera HP atau webcam laptop.\n"
                "  2. **Unggah atau Pilih File:** Pilih foto berformat **JPG, JPEG, atau PNG** (maksimal "
                f"**{MAX_FILE_SIZE_MB} MB**).\n"
                "  3. **Gunakan Gambar Tester:** Uji instan memakai sampel foto asli dari Test Set."
            ),
            follow_ups=(
                "Jelaskan cara kerja fitur Live Scanning di SORTARA!",
                "Bagaimana tips mengambil foto agar hasil AI akurat?",
                "Kenapa kamera tidak muncul atau izin kamera gagal?",
            ),
        ),
        FAQEntry(
            entry_id="photo_tips_low_conf",
            topic="Tips Foto & Ambang Keyakinan",
            question="Bagaimana cara mengambil foto agar akurat dan kenapa muncul peringatan keyakinan rendah?",
            patterns=(
                "tips foto sampah akurat",
                "kenapa keyakinan rendah",
                "kenapa belum dapat dikenali",
                "fungsi ambang keyakinan slider",
                "foto buram tidak terbaca",
                "cara atur threshold keyakinan",
            ),
            answer=(
                "Supaya AI SORTARA nggak salah tebak, ikuti tips simpel ini pas ambil foto:\n"
                "- Fokuskan kamera ke **1 benda sampah aja** di tengah layar.\n"
                "- Pastikan tempatnya **cukup terang** dan latar belakangnya nggak terlalu ramai.\n"
                "- Jangan sampai fotonya goyang/buram (*blur*) atau silau.\n\n"
                f"**Kenapa kadang muncul peringatan keyakinan rendah?** Secara default, ambang yakinnya diset di **{thresh_pct}%** "
                "(bisa kamu geser lewat *slider* di sidebar kiri dari 30%–90%). Kalau AI agak ragu di bawah angka itu, Tara & "
                "sistem sengaja minta kamu foto ulang daripada ngasih saran yang keliru."
            ),
            follow_ups=(
                "Apa keterbatasan sistem AI SORTARA?",
                "Apakah bisa mendeteksi banyak sampah sekaligus dalam satu foto?",
                "Berapa akurasi model AI SORTARA?",
            ),
        ),
        FAQEntry(
            entry_id="camera_troubleshooting",
            topic="Kamera & Format Berkas",
            question="Bagaimana cara kerja fitur kamera di HP maupun laptop dan format gambar apa yang didukung?",
            patterns=(
                "kamera tidak menyala",
                "izin kamera ditolak",
                "kamera hp lewat ip lokal",
                "pilih kamera usb",
                "format gambar apa yang didukung",
                "ukuran maksimal file upload",
            ),
            answer=(
                "- **Kalau buka di Laptop / PC:** Klik **Buka Kamera**, terus klik *Allow / Izinkan* di pop-up browser. "
                "Kalau ada kamera virtual kayak OBS terpasang, SORTARA otomatis mengutamakan kamera USB/webcam fisik kok.\n"
                "- **Kalau buka di HP:** Tombol **Buka Kamera** bakal langsung membuka kamera belakang HP kamu, jadi tetap "
                "lancar meskipun diakses lewat Wi-Fi lokal.\n"
                f"- **Format & Ukuran Foto:** Bisa pakai **JPG, JPEG, atau PNG** maksimal **{MAX_FILE_SIZE_MB} MB** "
                "(file rusak atau non-gambar otomatis ditolak)."
            ),
            follow_ups=(
                "Bagaimana tips mengambil foto sampah agar akurat?",
                "Apakah foto dari kamera disimpan oleh aplikasi?",
            ),
        ),
        FAQEntry(
            entry_id="ai_model_accuracy",
            topic="Model AI & Evaluasi",
            question="Bagaimana cara kerja AI dan berapa akurasi model SORTARA?",
            patterns=(
                "berapa akurasi model sortara",
                "teknologi ai apa yang dipakai",
                "arsitektur mobilenetv2",
                "jumlah dataset training dan test set",
                "halaman confusion matrix dan evaluasi",
                "seberapa cepat proses analisis ai",
            ),
            answer=(
                f"Di balik layar, SORTARA memakai model Computer Vision **MobileNetV2** (*Transfer Learning & Fine-Tuning*) "
                "yang kini dijalankan dengan akselerasi **ONNX Runtime + 2-view Test-Time Augmentation (TTA)**.\n\n"
                f"- **Data Belajar AI:** Total **{total_imgs:,} foto sampah asli** (~{total_imgs // len(CLASS_LABELS)} foto per kategori), dengan **{test_count} foto uji** "
                "yang benar-benar baru buat ngetes kepintaran modelnya.\n"
                f"- **Hasil Akurasi Uji:** Tembus **{acc_str}** di {test_count} sampel uji independen!\n"
                "- **Kecepatan Inferensi:** Sekitar **~6 ms per frame** untuk prediksi modelnya, plus *lazy loading* supaya web terbuka cepat.\n\n"
                "Kalau penasaran sama grafik lengkapnya, kamu bisa mampir ke menu **Confusion Matrix & Evaluasi** di sidebar ya."
            ),
            follow_ups=(
                "Jelaskan cara kerja fitur Live Scanning di SORTARA!",
                "Siapa pembuat dan tim pengembang SORTARA?",
                "Apa keterbatasan prediksi model AI SORTARA?",
            ),
        ),
        FAQEntry(
            entry_id="privacy_security",
            topic="Privasi & Keamanan",
            question="Apakah foto atau video kamera sampah disimpan di server?",
            patterns=(
                "apakah foto disimpan permanen",
                "apakah video live scanning disimpan",
                "privasi pengguna sortara",
                "apakah perlu daftar akun login",
                "keamanan gambar yang diupload",
            ),
            answer=(
                "Tenang aja, **privasi kamu aman!** Baik foto unggahan maupun *stream* kamera di **Live Scanning** cuma diproses "
                "sementara di memori sesi saat itu juga dan **tidak disimpan permanen** di server mana pun. Saat kamu keluar "
                "dari halaman Live Scanning, kamera juga otomatis langsung dimatikan. Gratis dan **tanpa login akun**!"
            ),
            follow_ups=(
                "Bagaimana cara menghapus foto yang sedang dianalisis?",
                "Bagaimana cara mengganti mode gelap dan terang?",
            ),
        ),
        FAQEntry(
            entry_id="ui_dark_mode",
            topic="Tampilan & Mode Gelap",
            question="Bagaimana cara mengganti mode gelap atau terang dan navigasi halaman di SORTARA?",
            patterns=(
                "cara ganti mode gelap dark mode",
                "switch light mode dan dark mode",
                "menu sidebar apa saja",
                "apakah web ini responsif di hp",
            ),
            answer=(
                "Gampang banget! Lihat di pojok kiri atas sidebar sebelah logo **SORTARA**, ada tombol **switch Matahari / Bulan** "
                "yang tinggal kamu klik buat pindah antara **Mode Terang** dan **Mode Gelap**.\n\n"
                "Di sidebar tersedia **6 menu utama**: *Live Scanning*, *Klasifikasi foto*, *Cakupan 6 kategori & tong*, "
                "*Tanya Tara*, *Confusion Matrix & Evaluasi*, serta *Tentang & Spesifikasi Model* — semuanya sudah responsif untuk HP maupun laptop."
            ),
            follow_ups=(
                "Jelaskan cara kerja fitur Live Scanning di SORTARA!",
                "Bagaimana cara menggunakan fitur kamera di HP?",
            ),
        ),
        FAQEntry(
            entry_id="b3_special_waste",
            topic="Sampah B3 & Elektronik",
            question="Bagaimana cara membuang sampah B3 seperti baterai, lampu neon, elektronik, atau obat?",
            patterns=(
                "sampah b3 berbahaya beracun",
                "baterai bekas lampu neon obat kedaluwarsa",
                "sampah elektronik e-waste kabel hp rusak",
                "apakah sortara mendukung limbah b3",
            ),
            answer=(
                "Nah, untuk sampah **B3 (Bahan Berbahaya & Beracun)** dan barang elektronik (*e-waste*) kayak **baterai, aki, "
                "lampu neon, cat, elektronik rusak, dan obat kedaluwarsa**, itu **di luar 6 kategori sampah harian** di SORTARA.\n\n"
                "**Biar aman, lakukan ini ya:**\n"
                "1. Jangan campur ke Tong Kuning, Biru, Hijau, atau Abu-abu biasa.\n"
                "2. Tutup kutub baterai pakai selotip dan bungkus lampu biar nggak pecah.\n"
                "3. Taruh ke **Tong Merah / Dropbox B3 & E-Waste** atau titik pengumpulan limbah berbahaya terdekat."
            ),
            follow_ups=(
                "Bagaimana cara aman membuang pecahan kaca?",
                "Bagaimana cara membuang minyak jelantah?",
            ),
        ),
        FAQEntry(
            entry_id="ecobrick_and_sachet",
            topic="Ecobrick & Sachet",
            question="Bagaimana cara membuat Ecobrick dari bungkus sachet atau plastik bersih?",
            patterns=(
                "cara membuat ecobrick",
                "fungsi ecobrick untuk bungkus mie sachet",
                "plastik kresek dan saset berlapis",
                "kemasan kopi dan mie instan masuk mana",
            ),
            answer=(
                "Kemasan *sachet* kayak bungkus kopi atau mie instan itu masuknya kategori **Residu** soalnya berlapis foil. "
                "Tapi kalau mau lebih ramah lingkungan, yuk sulap jadi **Ecobrick**:\n\n"
                "1. Cuci bersih dan keringkan dulu semua bungkus sachet/plastik bekas.\n"
                "2. Gunting kecil-kecil.\n"
                "3. Masukkan ke botol plastik bekas yang kering, terus padatkan pakai tongkat kayu sampai keras penuh.\n"
                "4. Bisa dipakai jadi bangku taman, pot, atau disetor ke bank sampah!"
            ),
            follow_ups=(
                "Apa saja contoh sampah Residu lainnya?",
                "Bagaimana panduan lengkap kategori Plastik?",
            ),
        ),
        FAQEntry(
            entry_id="composting_eco_enzyme",
            topic="Kompos & Eco-Enzyme",
            question="Bagaimana cara mengolah sampah organik di rumah menjadi kompos atau Eco-Enzyme?",
            patterns=(
                "cara membuat kompos dari sampah dapur",
                "cara membuat eco enzyme dari kulit buah",
                "pengolahan sampah organik di rumah",
                "kenapa sampah organik tidak boleh dicampur plastik",
            ),
            answer=(
                "Sampah **Organik** dari dapur itu paling asyik diolah ulang di rumah, lho:\n\n"
                "- **Bikin Kompos / Biopori:** Campur sisa sayur & kulit buah sama daun kering di wadah komposter tertutup, "
                "aduk rutin nanti jadi pupuk humus subur.\n"
                "- **Bikin Eco-Enzyme:** Campur **3 bagian kulit buah segar** (jeruk/nanas/apel), **1 bagian gula merah**, "
                "dan **10 bagian air** di wadah tertutup selama 3 bulan. Hasilnya jadi cairan pembersih serbaguna alami!\n\n"
                "Yang penting, pisahkan dari plastik supaya di TPA nggak menghasilkan **gas metana** pemicu pemanasan global."
            ),
            follow_ups=(
                "Berapa lama sampah Organik terurai di alam?",
                "Apakah tulang atau ampas kopi bisa masuk Tong Hijau?",
            ),
        ),
        FAQEntry(
            entry_id="littering_general_impact",
            topic="Dampak Buang Sampah Sembarangan",
            question="Apa yang terjadi kalau membuang sampah sembarangan atau tidak pada tempatnya?",
            patterns=(
                "buang sampah sembarangan",
                "tidak buang sampah pada tempatnya",
                "ga buang sampah pada tempatnya",
                "akibat buang sampah sembarangan",
                "dampak membuang sampah sembarangan",
                "bahaya sampah menumpuk",
                "kenapa harus buang sampah pada tempatnya",
                "apa yang terjadi kalau sampah tidak dipilah",
                "dampak sampah bagi lingkungan dan banjir",
            ),
            answer=(
                "Kalau sampah nggak dibuang pada tempatnya atau tercampur sembarangan, ada beberapa dampak serius yang bisa terjadi:\n\n"
                "1. **Banjir & Saluran Tersumbat:** Sampah plastik dan kemasan menyumbat selokan atau sungai sehingga air meluap saat hujan.\n"
                "2. **Pencemaran Tanah & Air:** Plastik terpecah jadi mikroplastik, sementara sampah yang membusuk melepas cairan beracun (*lindi*) ke air tanah.\n"
                "3. **Bau & Sumber Penyakit:** Tumpukan sampah jadi sarang nyamuk (DBD), lalat, dan tikus pembawa bakteri.\n"
                "4. **Gas Metana & Pemanasan Global:** Sampah organik yang tertimbun bersama plastik di TPA menghasilkan gas metana pemicu efek rumah kaca.\n"
                "5. **Merusak Bahan Daur Ulang:** Kertas dan plastik bersih jadi kotor terkontaminasi sehingga sulit didaur ulang lagi."
            ),
            follow_ups=(
                "Bagaimana panduan warna tong sampah di SORTARA?",
                "Apa saja 6 kategori sampah yang didukung SORTARA?",
                "Bagaimana cara mengolah sampah organik jadi kompos?",
            ),
        ),
        FAQEntry(
            entry_id="system_limitations",
            topic="Keterbatasan Sistem",
            question="Apa keterbatasan model AI SORTARA yang perlu diketahui pengguna?",
            patterns=(
                "keterbatasan sistem sortara",
                "apakah bisa deteksi banyak sampah dalam satu foto",
                "apakah prediksi ai selalu benar",
                "aturan daur ulang tiap daerah berbeda",
            ),
            answer=(
                "Biar ekspektasinya pas, ada beberapa hal yang perlu kamu tahu soal AI SORTARA:\n"
                "1. **Fokus 1 Benda Sampah Utama:** Baik di *Klasifikasi foto* maupun *Live Scanning*, AI dirancang buat mengunci **satu objek sampah dominan** (dan otomatis mengabaikan wajah/orang di Live Scanning).\n"
                "2. **Material Bening & Pencahayaan:** Di ruangan agak gelap, botol kaca bening dan plastik bening punya pantulan cahaya mirip, jadi usahakan cahaya cukup terang agar hasilnya makin tepat.\n"
                f"3. **Ikuti Aturan Daerahmu:** {LOCAL_RULE_DISCLAIMER}"
            ),
            follow_ups=(
                "Bagaimana tips mengambil foto agar AI tidak keliru?",
                "Siapa tim pengembang SORTARA?",
            ),
        ),
        FAQEntry(
            entry_id="team_info",
            topic="Tim Pengembang",
            question="Siapa tim yang mengembangkan SORTARA?",
            patterns=(
                "siapa pembuat sortara",
                "siapa tim pengembang adit dan irfan",
                "kontribusi adit dan irfan",
            ),
            answer=(
                "**SORTARA** dan **Tara** dibuat oleh dua anggota tim:\n"
                f"- **Adit (Aditya Rafaul):** Mengurusi dataset {total_imgs:,} foto, augmentasi, pelatihan MobileNetV2, dan evaluasi Confusion Matrix.\n"
                "- **Irfan (Irfan Dwiki):** Merancang UI/UX Streamlit, **Live Scanning real-time**, akselerasi **ONNX Runtime**, kamera lintas perangkat, mode gelap, serta asisten **Tara**."
            ),
            follow_ups=(
                "Bagaimana cara kerja model AI SORTARA?",
                "Jelaskan cara kerja fitur Live Scanning di SORTARA!",
            ),
        ),
    ]

    # Tambahkan FAQ lengkap dan FAQ spesifik aspek untuk keenam kategori utama
    for cat_name in CLASS_LABELS:
        rule = CATEGORY_RULES[cat_name]
        other_cats = [c for c in CLASS_LABELS if c != cat_name]
        entries.append(
            FAQEntry(
                entry_id=f"cat_full_{cat_name.lower()}",
                topic=cat_name,
                question=f"Bagaimana panduan lengkap sampah kategori {cat_name}?",
                patterns=(
                    f"sampah {cat_name.lower()}",
                    f"kategori {cat_name.lower()}",
                    f"contoh {cat_name.lower()}",
                    f"cara memilah {cat_name.lower()}",
                    f"cara buang {cat_name.lower()}",
                    f"tong {cat_name.lower()}",
                    f"berapa lama {cat_name.lower()} terurai",
                    f"dampak {cat_name.lower()}",
                    f"manfaat daur ulang {cat_name.lower()}",
                    f"ide upcycling {cat_name.lower()}",
                    rule.examples.lower(),
                ),
                answer=_format_category_answer(cat_name, "full"),
                follow_ups=(
                    f"Berapa lama sampah {cat_name} terurai di alam?",
                    f"Apa dampak jika sampah {cat_name} dibuang sembarangan?",
                    f"Bagaimana panduan sampah {other_cats[0]}?",
                ),
            )
        )

    return entries


def _detect_category_aspect(norm_query: str) -> str:
    """Mendeteksi aspek spesifik yang ditanyakan pada suatu kategori sampah."""
    if any(k in norm_query for k in ("berapa lama", "waktu terurai", "lama terurai", "dekomposisi", "mengurai")):
        return "time"
    if any(k in norm_query for k in ("tong", "warna tong", "tempat sampah", "dibuang ke mana")):
        return "bin"
    if any(k in norm_query for k in ("dampak", "bahaya", "akibat", "mencemari", "manfaat daur ulang")):
        return "impact"
    if any(k in norm_query for k in ("upcycle", "upcycling", "guna ulang", "diy", "kreasi", "dimanfaatkan")):
        return "upcycle"
    return "full"


class SortaraChatbot:
    """Mesin ChatAI FAQ khusus SORTARA dengan penjaga konteks ketat (Strict Scope Guardrail)."""

    def __init__(self) -> None:
        self.entries: list[FAQEntry] = _build_faq_entries()
        corpus = [
            normalize_text(f"{e.topic} {e.question} {' '.join(e.patterns)}")
            for e in self.entries
        ]
        self._word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            stop_words=list(_INDONESIAN_STOP_WORDS),
        )
        self._word_matrix = self._word_vectorizer.fit_transform(corpus)
        self._char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        self._char_matrix = self._char_vectorizer.fit_transform(corpus)

    def _is_pure_greeting(self, norm_query: str, tokens: set[str]) -> bool:
        """Memeriksa apakah input berupa sapaan, filler pembuka obrolan, atau ucapan terima kasih."""
        if not tokens or len(tokens) > 6:
            return False
        if tokens & _OFF_TOPIC_GUARD_WORDS:
            return False
        # Jika sudah mengandung pertanyaan substantif seputar sampah/fitur aplikasi, proses ke FAQ utama
        substantive_domain = _DOMAIN_WORDS - {"sortara", "tara", "ai", "bot"}
        if tokens & substantive_domain:
            return False

        collapsed_tokens = {_collapse_repeats(tok) for tok in tokens}
        collapsed_query = " ".join(_collapse_repeats(tok) for tok in norm_query.split())
        opener_phrases = _GREETING_PHRASES + _CONVERSATIONAL_OPENER_PHRASES
        if any(
            _contains_phrase(norm_query, phrase) or _contains_phrase(collapsed_query, phrase)
            for phrase in opener_phrases
        ):
            return True

        return bool(collapsed_tokens & _GREETING_TOKENS) and collapsed_tokens.issubset(
            _GREETING_TOKENS | _GREETING_FILLER_MODIFIERS
        )

    def _mentions_core_domain(self, norm_query: str, tokens: set[str]) -> bool:
        """Memeriksa keberadaan kata jangkar utama sampah atau SORTARA."""
        if tokens & _CORE_ANCHOR_WORDS:
            return True
        return any(
            _contains_phrase(norm_query, p)
            for p in (
                "daur ulang",
                "tempat sampah",
                "tong sampah",
                "minyak jelantah",
                "eco enzyme",
                "bank sampah",
                "live scanning",
                "scan sampah",
            )
        )

    def _is_in_domain(
        self,
        norm_query: str,
        tokens: set[str],
        *,
        has_context: bool,
    ) -> bool:
        """Menentukan secara ketat apakah pertanyaan berada dalam konteks SORTARA atau sampah."""
        # Tolak kata luar-konteks (politik, kripto, coding, resep, bola, cuaca, dll.)
        # kecuali pengguna secara eksplisit membahas konteks sampah / SORTARA
        if (tokens & _OFF_TOPIC_GUARD_WORDS) and not self._mentions_core_domain(norm_query, tokens):
            return False

        # Kecocokan tepat terhadap kosakata domain (token-level, bebas false-positive substring)
        if tokens & _DOMAIN_WORDS:
            return True

        # Kecocokan frasa domain berbasis batas kata regex
        if any(_contains_phrase(norm_query, phrase) for phrase in _DOMAIN_PHRASES):
            return True

        # Toleransi salah ketik (typo) terbatas pada kata domain yang cukup panjang (>= 5 huruf)
        for tok in tokens:
            if len(tok) >= 5 and tok not in _OFF_TOPIC_GUARD_WORDS:
                if difflib.get_close_matches(tok, _FUZZY_DOMAIN_VOCAB, n=1, cutoff=0.84):
                    return True

        # Izinkan pertanyaan lanjutan pendek hanya jika ada topik kategori aktif pada sesi chat
        if has_context and any(_contains_phrase(norm_query, cue) for cue in _FOLLOWUP_CUES):
            return True

        return False

    def _find_specific_item(self, norm_query: str) -> ItemGuidance | None:
        """Mencari item rumah tangga spesifik menggunakan pencocokan batas kata regex."""
        for item_key in _SORTED_ITEM_KEYS:
            if _contains_phrase(norm_query, item_key):
                return ITEM_CLASSIFICATION_MAP[item_key]
        # Cek toleransi typo satu token terhadap item spesifik
        for tok in norm_query.split():
            if len(tok) >= 5:
                single_word_items = [k for k in _SORTED_ITEM_KEYS if " " not in k and len(k) >= 5]
                close = difflib.get_close_matches(tok, single_word_items, n=1, cutoff=0.86)
                if close:
                    return ITEM_CLASSIFICATION_MAP[close[0]]
        return None

    def _detect_explicit_category(self, tokens: set[str]) -> str | None:
        """Mendeteksi jika pengguna menyebut langsung nama salah satu dari 6 kategori SORTARA."""
        for cat in CLASS_LABELS:
            if cat.lower() in tokens:
                return cat
        return None

    def _build_sortara_system_prompt(
        self,
        last_predicted_category: str | None = None,
        last_confidence: float | None = None,
    ) -> str:
        """Menyusun system prompt lengkap berisi fakta SORTARA & aturan pembatasan konteks untuk Gemini."""
        acc_str, total_imgs, test_count = _load_eval_summary()
        thresh_pct = int(round(DEFAULT_CONFIDENCE_THRESHOLD * 100))

        cat_summary_lines: list[str] = []
        for cat_name in CLASS_LABELS:
            rule = CATEGORY_RULES[cat_name]
            cat_summary_lines.append(
                f"- {rule.category} | Tong: {rule.bin_color_guide} | Terurai: {rule.decomposition_time} | "
                f"Contoh: {rule.examples} | Saran: {rule.handling_advice} | Dampak: {rule.littering_impact}"
            )
        categories_block = "\n".join(cat_summary_lines)

        session_block = ""
        if last_predicted_category and last_predicted_category in CATEGORY_RULES:
            conf_txt = f"{last_confidence * 100:.1f}%" if last_confidence is not None else "-"
            session_block = (
                f"\nKonteks foto terakhir yang barusan diuji user di halaman utama: kategori '{last_predicted_category}' "
                f"(keyakinan {conf_txt}). Jika user bertanya soal foto terakhir/barusan, kaitkan ke hasil tersebut.\n"
            )

        return (
            "Kamu adalah Tara, asisten virtual resmi untuk aplikasi web SORTARA (Smart Waste Classification System).\n"
            "Gaya bicara: santai, hangat, ramah seperti bahasa obrolan sehari-hari ('aku'/'Tara' dan 'kamu'), namun tetap sopan, jelas, dan praktis.\n\n"
            "ATURAN KONTEKS KETAT:\n"
            "1. Kamu Boleh menjawab: sapaan santai/filler obrolan ('haii', 'apa kabar', 'makasih', 'kamu siapa'), "
            "dan SEMUA pertanyaan yang berhubungan dengan sampah, pemilahan sampah, warna tong, daur ulang, eco-enzyme, "
            "ecobrick, kompos, dampak membuang sampah sembarangan, sampah B3/elektronik, minyak jelantah, serta fitur dan "
            "cara penggunaan aplikasi web SORTARA.\n"
            "2. Kamu WAJIB MENOLAK pertanyaan di luar topik sampah & SORTARA (misal politik, pemilu, resep masakan, "
            "coding/pemrograman, matematika, olahraga/bola, cuaca, kripto/saham, sejarah, artis, gosip). Jika di luar topik, "
            "awalin jawabanmu PERSIS dengan tag `[OUT_OF_SCOPE]` diikuti penolakan santai dan sopan ala Tara yang mengarahkan "
            "user kembali bertanya seputar sampah atau SORTARA.\n\n"
            "FAKTA RESMI APLIKASI & MODEL SORTARA:\n"
            "- Nama & Tagline: SORTARA ('Sort Smarter. Waste Better.'), dibuat oleh Adit (AI/Dataset) & Irfan (Web UI/UX).\n"
            "- Fungsi: Web klasifikasi 6 kategori sampah berbasis MobileNetV2 (ONNX Runtime + 2-view TTA, ~6 ms/frame) dengan dua mode utama: Live Scanning real-time dan Klasifikasi Foto.\n"
            f"- Akurasi Model: {acc_str} pada {test_count} foto Test Set terpisah (total dataset {total_imgs:,} gambar).\n"
            "- Fitur Unggulan — Live Scanning (menu paling atas di sidebar): Otomatis menyalakan kamera (kamera depan PC/HP tampil dengan efek cermin/mirror yang natural, sedangkan kamera belakang HP tampil normal tanpa mirror; melewati kamera virtual seperti OBS). Menggunakan MediaPipe (ObjectDetector efficientdet_lite2, FaceDetector, & HandLandmarker) untuk mengunci benda sampah yang dipegang dengan kotak AR bergerak sambil mengabaikan manusia dan latar (layar tetap bersih menampilkan panduan 'Arahkan satu benda sampah ke depan kamera'). Jika sistem memindai objek yang sama berulang dengan tingkat keyakinan di bawah 20%, barulah objek itu ditandai sebagai 'Bukan Sampah' (kotak merah). Untuk benda sampah, AI memotong persegi 1:1, menstabilkan prediksi multi-frame, lalu langsung menampilkan kategori sampah, warna tong, keyakinan (%), penjelasan singkat, dan tombol 'Tanya Tara tentang ...' di bawah kamera (beserta tombol 'Kembali ke klasifikasi foto'). Kamera otomatis mati saat keluar halaman.\n"
            f"- Halaman Klasifikasi Foto (3 Opsi Input): (1) Buka Kamera (utama, dukung HP & PC), (2) Upload JPG/JPEG/PNG maks {MAX_FILE_SIZE_MB} MB, (3) Gambar Tester dari Test Set.\n"
            f"- Guardrail Keyakinan & Privasi: Ambang default {thresh_pct}% (bisa digeser via slider sidebar 30%-90%). Foto & video Live Scanning diproses sementara di memori tanpa disimpan permanen dan tanpa login akun. Catatan akses HP via Wi-Fi lokal (--server.address 0.0.0.0): fitur Live Scanning real-time membutuhkan HTTPS atau origin aman browser agar izin live camera bisa menyala.\n"
            "- Navigasi & UI: Tersedia 6 menu sidebar (Live Scanning, Klasifikasi foto, Cakupan 6 kategori & tong, Tanya Tara, Confusion Matrix & Evaluasi, Tentang & Spesifikasi Model) serta switch Mode Gelap/Terang animasi lingkaran di samping logo.\n\n"
            "PANDUAN 6 KATEGORI SAMPAH SORTARA:\n"
            f"{categories_block}\n\n"
            "KASUS KHUSUS RUMAH TANGGA:\n"
            "- Sampah B3 (baterai, lampu neon, obat kedaluwarsa, elektronik/e-waste): TIDAK masuk 6 kategori biasa -> kumpulkan terpisah ke Tong Merah / Dropbox B3.\n"
            "- Kotak pizza/kertas berminyak, tisu bekas/basah, struk termal, popok, masker, sachet kopi/mie: masuk Residu (Tong Abu-abu); kemasan sachet bersih-kering bisa dijadikan Ecobrick.\n"
            "- Minyak jelantah: jangan dibuang ke wastafel/selokan -> simpan di botol tertutup dan serahkan ke pengepul biodiesel.\n"
            f"- Disclaimer: {LOCAL_RULE_DISCLAIMER}\n"
            f"{session_block}"
        )

    def _infer_topic_from_answer(self, query: str, answer: str) -> str:
        """Menentukan topik singkat dari teks pertanyaan/jawaban untuk membantu konteks lanjutan."""
        tokens = tokenize_text(normalize_text(f"{query} {answer}"))
        if "live" in tokens or "scanning" in tokens or "scan" in tokens:
            return "Live Scanning"
        for cat in CLASS_LABELS:
            if cat.lower() in tokens:
                return cat
        if "b3" in tokens or "baterai" in tokens or "elektronik" in tokens:
            return "Sampah B3 & Elektronik"
        if "kamera" in tokens or "upload" in tokens or "foto" in tokens:
            return "Cara Pakai Aplikasi"
        return "Tara · Panduan SORTARA"

    def _call_gemini_api(
        self,
        user_query: str,
        *,
        chat_history: list[dict[str, Any]] | None = None,
        api_key: str | None = None,
        gemini_model: str | None = None,
        last_predicted_category: str | None = None,
        last_confidence: float | None = None,
    ) -> ChatResponse | None:
        """Memanggil Gemini REST API dengan system prompt SORTARA; mengembalikan None bila key kosong atau gagal."""
        resolved_key = (
            (api_key or "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )
        if not resolved_key:
            return None

        configured_model = (gemini_model or "").strip() or os.environ.get("GEMINI_MODEL", "").strip()
        candidate_models: list[str] = []
        for m in (
            configured_model,
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
            "gemini-3.5-flash",
            "gemini-flash-latest",
        ):
            if m and m not in candidate_models:
                candidate_models.append(m)

        contents: list[dict[str, Any]] = []
        if chat_history:
            for item in chat_history[-6:]:
                role = "model" if item.get("role") == "assistant" else "user"
                text = str(item.get("content", "")).strip()
                if text:
                    contents.append({"role": role, "parts": [{"text": text}]})
        contents.append({"role": "user", "parts": [{"text": user_query}]})

        system_prompt = self._build_sortara_system_prompt(
            last_predicted_category=last_predicted_category,
            last_confidence=last_confidence,
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 650},
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": resolved_key,
        }

        for model_name in candidate_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=12)
                if resp.status_code != 200:
                    continue
                body = resp.json()
                parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                visible_parts = [
                    str(p.get("text", ""))
                    for p in parts
                    if isinstance(p, dict) and not p.get("thought") and p.get("text")
                ]
                raw_text = "\n".join(visible_parts).strip()
                if not raw_text and parts and isinstance(parts[-1], dict):
                    raw_text = str(parts[-1].get("text", "")).strip()
                if not raw_text:
                    continue

                if raw_text.startswith("[OUT_OF_SCOPE]"):
                    clean_text = raw_text[len("[OUT_OF_SCOPE]") :].strip() or _OUT_OF_SCOPE_ANSWER
                    return ChatResponse(
                        answer=clean_text,
                        is_in_scope=False,
                        matched_topic="Di luar konteks",
                        confidence=0.95,
                        source="gemini_guardrail",
                        follow_ups=_DEFAULT_FOLLOWUPS,
                    )

                inferred_topic = self._infer_topic_from_answer(user_query, raw_text)
                follow_ups = _DEFAULT_FOLLOWUPS
                if inferred_topic in CATEGORY_RULES:
                    follow_ups = (
                        f"Berapa lama sampah {inferred_topic} terurai di alam?",
                        f"Apa ide guna ulang untuk sampah {inferred_topic}?",
                        "Bagaimana panduan warna tong sampah di SORTARA?",
                    )
                elif inferred_topic == "Live Scanning":
                    follow_ups = (
                        "Bagaimana tips agar hasil Live Scanning lebih akurat?",
                        "Apakah video Live Scanning disimpan di server?",
                        "Bagaimana panduan warna tong sampah di SORTARA?",
                    )
                return ChatResponse(
                    answer=raw_text,
                    is_in_scope=True,
                    matched_topic=inferred_topic,
                    confidence=0.95,
                    source="gemini_api",
                    follow_ups=follow_ups,
                )
            except Exception:
                continue

        return None

    def answer_question(
        self,
        query: str,
        *,
        last_topic: str | None = None,
        last_predicted_category: str | None = None,
        last_confidence: float | None = None,
        chat_history: list[dict[str, Any]] | None = None,
        api_key: str | None = None,
        gemini_model: str | None = None,
    ) -> ChatResponse:
        """Menjawab pertanyaan pengguna secara terfokus pada domain sampah & SORTARA."""
        raw_query = (query or "").strip()
        if not raw_query:
            return ChatResponse(
                answer=(
                    "Hai! Aku **Tara** — silakan ketik aja pertanyaan kamu soal **SORTARA** atau **pilah-pilih sampah** "
                    "(misalnya soal 6 kategori sampah, warna tong, cara daur ulang, atau cara pakai web ini)."
                ),
                is_in_scope=True,
                matched_topic="Panduan Bertanya",
                confidence=1.0,
                source="greeting",
                follow_ups=_DEFAULT_FOLLOWUPS,
            )

        # Prioritaskan Gemini API (jika API key tersedia) untuk pemahaman kalimat bebas & konteks multi-turn
        gemini_reply = self._call_gemini_api(
            raw_query,
            chat_history=chat_history,
            api_key=api_key,
            gemini_model=gemini_model,
            last_predicted_category=last_predicted_category,
            last_confidence=last_confidence,
        )
        if gemini_reply is not None:
            return gemini_reply

        norm_query = normalize_text(raw_query)
        tokens = tokenize_text(norm_query)

        # 1. Tangani sapaan, filler obrolan ringan, atau ucapan terima kasih dengan gaya santai Tara
        if self._is_pure_greeting(norm_query, tokens):
            collapsed_tokens = {_collapse_repeats(tok) for tok in tokens}
            collapsed_query = " ".join(_collapse_repeats(tok) for tok in norm_query.split())
            closing_tokens = {"makasih", "trimakasih", "thanks", "thx", "tq", "oke", "ok", "sip", "siap", "mantap", "keren", "paham", "dadah", "bye"}
            if (collapsed_tokens & closing_tokens) or _contains_phrase(collapsed_query, "terima kasih"):
                greet_answer = (
                    "Sama-sama! Senang banget bisa bantu. Kalau nanti nemu sampah lain yang bikin bingung, "
                    "tinggal panggil **Tara** lagi ya!"
                )
            elif any(
                _contains_phrase(collapsed_query, phrase)
                for phrase in ("apa kabar", "gimana kabarnya", "kamu siapa", "siapa kamu", "kamu bisa apa", "bisa bantu apa", "mau tanya", "mau nanya", "boleh tanya", "boleh nanya", "izin bertanya")
            ):
                greet_answer = (
                    "Kabar baik, makasih udah nanya! Aku **Tara**, asisten SORTARA yang siap bantu kamu soal "
                    "**pilah-pilih sampah** (6 kategori, warna tong, daur ulang) dan **cara pakai web ini**. Mau tanya apa nih?"
                )
            else:
                greet_answer = (
                    "Haii! Aku **Tara**, asisten SORTARA.\n\n"
                    "Kalau kamu bingung sampah tertentu masuk tong warna apa, cara daur ulangnya gimana, "
                    "atau mau tanya soal cara pakai web SORTARA, langsung aja tanya ke aku ya!"
                )
            return ChatResponse(
                answer=greet_answer,
                is_in_scope=True,
                matched_topic="Sapaan & Bantuan Tara",
                confidence=1.0,
                source="greeting",
                follow_ups=_DEFAULT_FOLLOWUPS,
            )

        # 2. Pertanyaan merujuk pada hasil klasifikasi foto terakhir di sesi aktif
        if any(_contains_phrase(norm_query, cue) for cue in _SESSION_LAST_PHOTO_CUES):
            if last_predicted_category and last_predicted_category in CATEGORY_RULES:
                aspect = _detect_category_aspect(norm_query)
                conf_txt = f"{last_confidence * 100:.1f}%" if last_confidence is not None else "-"
                base_answer = _format_category_answer(last_predicted_category, aspect)
                return ChatResponse(
                    answer=(
                        f"Dari foto yang barusan kamu cek, hasilnya masuk kategori **{last_predicted_category}** "
                        f"(tingkat keyakinan **{conf_txt}**).\n\n{base_answer}"
                    ),
                    is_in_scope=True,
                    matched_topic=last_predicted_category,
                    confidence=1.0,
                    source="session_context",
                    follow_ups=(
                        f"Berapa lama sampah {last_predicted_category} terurai di alam?",
                        f"Apa ide guna ulang untuk sampah {last_predicted_category}?",
                        "Bagaimana jika hasil prediksi SORTARA terasa keliru?",
                    ),
                )
            return ChatResponse(
                answer=(
                    "Hmm, sepertinya kamu belum menguji foto apa pun di sesi ini deh. Coba ke menu **Klasifikasi foto** dulu, "
                    "terus ambil foto atau coba gambar tester, nanti aku bantu jelasin hasilnya!"
                ),
                is_in_scope=True,
                matched_topic="Cara Pakai Aplikasi",
                confidence=0.95,
                source="session_context",
                follow_ups=(
                    "Bagaimana cara menggunakan SORTARA untuk mengklasifikasikan foto sampah?",
                    "Apa saja 6 kategori sampah yang didukung SORTARA?",
                ),
            )

        # 3. Guardrail ketat (fallback lokal): tolak pertanyaan di luar konteks sampah / web SORTARA
        active_category_ctx = (
            last_topic
            if last_topic in CATEGORY_RULES
            else (last_predicted_category if last_predicted_category in CATEGORY_RULES else None)
        )
        if not self._is_in_domain(norm_query, tokens, has_context=active_category_ctx is not None):
            return ChatResponse(
                answer=_OUT_OF_SCOPE_ANSWER,
                is_in_scope=False,
                matched_topic="Di luar konteks",
                confidence=0.0,
                source="guardrail",
                follow_ups=_DEFAULT_FOLLOWUPS,
            )

        # Terapkan koreksi salah ketik ringan pada kata kunci sampah/SORTARA sebelum pencarian lanjutan
        corrected_query = _correct_domain_typos(norm_query)
        corrected_tokens = tokenize_text(corrected_query)

        # 4. Tangani pertanyaan lanjutan berbasis topik kategori aktif (mis. setelah bertanya "Plastik", user tanya "berapa lama terurainya?")
        explicit_cat = self._detect_explicit_category(corrected_tokens)
        if explicit_cat is None and active_category_ctx is not None:
            if any(_contains_phrase(corrected_query, cue) for cue in _FOLLOWUP_CUES) and not any(
                k in corrected_tokens for k in ("sortara", "kamera", "upload", "akurasi", "privasi", "baterai", "jelantah")
            ):
                aspect = _detect_category_aspect(corrected_query)
                ans = _format_category_answer(active_category_ctx, aspect)
                return ChatResponse(
                    answer=ans,
                    is_in_scope=True,
                    matched_topic=active_category_ctx,
                    confidence=0.92,
                    source="followup_context",
                    follow_ups=(
                        f"Ide guna ulang sampah {active_category_ctx}?",
                        f"Dampak jika sampah {active_category_ctx} dibuang sembarangan?",
                        "Bagaimana panduan warna tong sampah di SORTARA?",
                    ),
                )

        # 5. Cek pencocokan benda sampah spesifik sehari-hari terlebih dahulu (kecuali pertanyaan tentang cara kerja/akurasi SORTARA)
        item_hit = self._find_specific_item(corrected_query)
        if item_hit is not None and not (corrected_tokens & {"akurasi", "dataset", "mobilenetv2", "privasi", "slider"}):
            ans = (
                f"Nah, untuk benda tersebut:\n"
                f"- **Kategori:** {item_hit.category_label}\n"
                f"- **Masuk tong mana:** {item_hit.bin_guide}\n\n"
                f"**Tips dari Tara:** {item_hit.tip}"
            )
            return ChatResponse(
                answer=ans,
                is_in_scope=True,
                matched_topic=item_hit.topic,
                confidence=0.95,
                source="item_lookup",
                follow_ups=item_hit.follow_ups,
            )

        # 6. Jika pengguna menanyakan aspek spesifik pada salah satu dari 6 kategori secara langsung
        if explicit_cat is not None and not (corrected_tokens & {"akurasi", "dataset", "evaluasi", "confusion"}):
            aspect = _detect_category_aspect(corrected_query)
            if aspect != "full":
                ans = _format_category_answer(explicit_cat, aspect)
                return ChatResponse(
                    answer=ans,
                    is_in_scope=True,
                    matched_topic=explicit_cat,
                    confidence=0.93,
                    source="category_aspect",
                    follow_ups=(
                        f"Bagaimana panduan lengkap sampah kategori {explicit_cat}?",
                        f"Ide guna ulang (upcycling) untuk sampah {explicit_cat}?",
                        "Bagaimana panduan warna tong sampah di SORTARA?",
                    ),
                )

        # 7. Pencocokan hybrid TF-IDF (word + character n-gram) pada seluruh basis pengetahuan FAQ
        q_word_vec = self._word_vectorizer.transform([corrected_query])
        q_char_vec = self._char_vectorizer.transform([corrected_query])
        word_sims = cosine_similarity(q_word_vec, self._word_matrix).ravel()
        char_sims = cosine_similarity(q_char_vec, self._char_matrix).ravel()
        scores = 0.65 * word_sims + 0.35 * char_sims

        if explicit_cat is not None:
            for idx, entry in enumerate(self.entries):
                if entry.topic == explicit_cat:
                    scores[idx] += 0.18

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        best_entry = self.entries[best_idx]

        # Apabila skor kemiripan sangat rendah dan tidak ada kata jangkar kuat, beri batasan tegas
        if best_score < 0.16 and not self._mentions_core_domain(corrected_query, corrected_tokens) and explicit_cat is None:
            return ChatResponse(
                answer=_OUT_OF_SCOPE_ANSWER,
                is_in_scope=False,
                matched_topic="Di luar konteks",
                confidence=round(best_score, 3),
                source="guardrail",
                follow_ups=_DEFAULT_FOLLOWUPS,
            )

        if best_score < 0.16:
            return ChatResponse(
                answer=(
                    "Pertanyaan kamu masih nyambung sama sampah/SORTARA nih, cuma Tara agak kurang nangkep maksud spesifiknya.\n\n"
                    "Biar makin jelas, kamu bisa coba tanya seperti:\n"
                    "- Benda spesifik (misal: *kotak pizza berminyak, botol plastik, baterai bekas, minyak jelantah*)\n"
                    "- Panduan 6 kategori (*Plastik, Kertas, Kaca, Logam, Organik, Residu*) & warna tong\n"
                    "- Cara pakai kamera, upload foto, atau akurasi model SORTARA."
                ),
                is_in_scope=True,
                matched_topic="Klarifikasi Konteks Sampah",
                confidence=round(best_score, 3),
                source="faq_clarification",
                follow_ups=_DEFAULT_FOLLOWUPS,
            )

        return ChatResponse(
            answer=best_entry.answer,
            is_in_scope=True,
            matched_topic=best_entry.topic,
            confidence=round(min(best_score, 1.0), 3),
            source="faq_tfidf",
            follow_ups=best_entry.follow_ups,
        )

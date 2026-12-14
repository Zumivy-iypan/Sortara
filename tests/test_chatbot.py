import pytest

from sortara.chatbot import SortaraChatbot
from sortara.config import CLASS_LABELS


@pytest.fixture(scope="module")
def bot() -> SortaraChatbot:
    return SortaraChatbot()


@pytest.fixture(autouse=True)
def _isolate_api_keys(monkeypatch: pytest.MonkeyPatch):
    """Memastikan uji unit lokal berjalan deterministik tanpa terpengaruh API key environment."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


@pytest.mark.parametrize(
    "greeting",
    [
        "halo",
        "hai",
        "haii",
        "haii tara",
        "halo tara",
        "tara kamu siapa?",
        "halooo",
        "hiii",
        "pagiii",
        "halo sortara",
        "mau tanya dong",
        "boleh nanya?",
        "apa kabar",
        "terima kasih",
        "makasih banyak",
        "makasihhh",
        "okeee sippp",
        "tes",
        "p",
    ],
)
def test_chatbot_greetings_in_scope(bot: SortaraChatbot, greeting: str):
    resp = bot.answer_question(greeting)
    assert resp.is_in_scope is True
    assert resp.source == "greeting"
    assert "Tara" in resp.answer
    assert len(resp.follow_ups) >= 2


def test_chatbot_greeting_plus_waste_question_answers_question(bot: SortaraChatbot):
    resp = bot.answer_question("haii botol plastik masuk tong warna apa?")
    assert resp.is_in_scope is True
    assert resp.source != "greeting"
    assert "Kuning" in resp.answer


def test_chatbot_empty_input_prompts_user(bot: SortaraChatbot):
    resp = bot.answer_question("   ")
    assert resp.is_in_scope is True
    assert "SORTARA" in resp.answer


def test_chatbot_core_sortara_faqs(bot: SortaraChatbot):
    resp_cats = bot.answer_question("Apa saja 6 kategori sampah yang didukung SORTARA?")
    assert resp_cats.is_in_scope is True
    for cls_name in CLASS_LABELS:
        assert cls_name in resp_cats.answer

    resp_bins = bot.answer_question("Bagaimana panduan warna tong sampah di SORTARA?")
    assert resp_bins.is_in_scope is True
    assert "Tong Hijau" in resp_bins.answer
    assert "Tong Kuning" in resp_bins.answer
    assert "Tong Biru" in resp_bins.answer
    assert "Tong Abu-abu" in resp_bins.answer

    resp_usage = bot.answer_question("Bagaimana cara pakai web ini untuk foto sampah?")
    assert resp_usage.is_in_scope is True
    assert "Buka Kamera" in resp_usage.answer

    resp_acc = bot.answer_question("Berapa akurasi model AI SORTARA?")
    assert resp_acc.is_in_scope is True
    assert "92" in resp_acc.answer or "MobileNetV2" in resp_acc.answer

    resp_priv = bot.answer_question("Apakah foto saya disimpan permanen di server?")
    assert resp_priv.is_in_scope is True
    assert "tidak disimpan permanen" in resp_priv.answer.lower()


@pytest.mark.parametrize("category", CLASS_LABELS)
def test_chatbot_answers_each_of_six_categories(bot: SortaraChatbot, category: str):
    resp = bot.answer_question(f"Bagaimana panduan dan contoh sampah {category}?")
    assert resp.is_in_scope is True
    assert category in resp.answer


def test_chatbot_specific_tricky_household_items(bot: SortaraChatbot):
    pizza = bot.answer_question("Kotak pizza berminyak masuk kategori mana?")
    assert pizza.is_in_scope is True
    assert "Residu" in pizza.answer
    assert "Tong Abu-abu" in pizza.answer

    baterai = bot.answer_question("Baterai bekas dibuang kemana ya?")
    assert baterai.is_in_scope is True
    assert "B3" in baterai.answer
    assert "Tong Kuning" in baterai.answer or "Dropbox" in baterai.answer

    jelantah = bot.answer_question("Minyak jelantah sebaiknya dibuang ke mana?")
    assert jelantah.is_in_scope is True
    assert "wastafel" in jelantah.answer.lower()

    botol = bot.answer_question("Botol plastik masuk tong warna apa?")
    assert botol.is_in_scope is True
    assert "Kuning" in botol.answer

    kulit = bot.answer_question("Kulit pisang termasuk sampah apa?")
    assert kulit.is_in_scope is True
    assert "Organik" in kulit.answer

    kaleng = bot.answer_question("Kaleng soda aluminium masuk mana?")
    assert kaleng.is_in_scope is True
    assert "Logam" in kaleng.answer

    sachet = bot.answer_question("Bungkus mie instan sachet masuk kategori apa?")
    assert sachet.is_in_scope is True
    assert "Residu" in sachet.answer


def test_chatbot_handles_typos_and_slang(bot: SortaraChatbot):
    r1 = bot.answer_question("plastk msk tong ap?")
    assert r1.is_in_scope is True
    assert "Plastik" in r1.answer or "Kuning" in r1.answer

    r2 = bot.answer_question("karduss berminyak gmn buangnya")
    assert r2.is_in_scope is True
    assert "Residu" in r2.answer


def test_chatbot_context_followup_and_session_classification(bot: SortaraChatbot):
    followup = bot.answer_question("Berapa lama terurainya?", last_topic="Plastik")
    assert followup.is_in_scope is True
    assert followup.matched_topic == "Plastik"
    assert "100 – 500 tahun" in followup.answer

    session_reply = bot.answer_question(
        "Bagaimana penanganan hasil foto tadi?",
        last_predicted_category="Organik",
        last_confidence=0.94,
    )
    assert session_reply.is_in_scope is True
    assert session_reply.source == "session_context"
    assert "Organik" in session_reply.answer
    assert "94.0%" in session_reply.answer


@pytest.mark.parametrize(
    "off_topic_query",
    [
        "siapa presiden indonesia sekarang?",
        "resep nasi goreng spesial yang enak",
        "buatkan kode python untuk sorting list",
        "berapa hasil 25 dikali 4?",
        "siapa pemenang piala dunia 2022?",
        "harga bitcoin hari ini berapa?",
        "cuaca di bandung hari ini cerah atau hujan?",
        "jelaskan sejarah perang dunia kedua",
        "siapa artis paling terkenal saat ini?",
    ],
)
def test_chatbot_strictly_rejects_out_of_scope_queries(bot: SortaraChatbot, off_topic_query: str):
    resp = bot.answer_question(off_topic_query)
    assert resp.is_in_scope is False
    assert resp.source == "guardrail"
    assert resp.matched_topic == "Di luar konteks"
    assert len(resp.follow_ups) >= 2


def test_chatbot_local_answers_littering_consequence(bot: SortaraChatbot):
    resp = bot.answer_question("kalo aku ga buang sampah pada tempatnya, apa yang akan terjadi?")
    assert resp.is_in_scope is True
    assert resp.source == "faq_tfidf"
    assert "banjir" in resp.answer.lower() or "pencemaran" in resp.answer.lower()
    assert "kamera" not in resp.answer.lower()
    assert "obs" not in resp.answer.lower()


def test_chatbot_gemini_api_in_scope_and_out_of_scope_with_mock(monkeypatch: pytest.MonkeyPatch, bot: SortaraChatbot):
    captured: list[dict] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    def _fake_post_in_scope(url: str, *, headers: dict, json: dict, timeout: int):
        captured.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "Haii! Aku Tara. Kalau buang sampah sembarangan, selokan bisa mampet dan bikin banjir lho."
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr("sortara.chatbot.requests.post", _fake_post_in_scope)
    resp = bot.answer_question(
        "kalo aku ga buang sampah pada tempatnya kenapa?",
        chat_history=[{"role": "user", "content": "haii tara"}, {"role": "assistant", "content": "Haii! Aku Tara."}],
        api_key="dummy-gemini-key",
        gemini_model="gemini-2.5-flash",
    )
    assert resp.is_in_scope is True
    assert resp.source == "gemini_api"
    assert "banjir" in resp.answer.lower()
    assert captured[0]["headers"]["x-goog-api-key"] == "dummy-gemini-key"
    assert "dummy-gemini-key" not in captured[0]["url"]
    assert len(captured[0]["json"]["contents"]) == 3

    def _fake_post_out_of_scope(url: str, *, headers: dict, json: dict, timeout: int):
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "[OUT_OF_SCOPE] Waduh maaf ya, Tara cuma bisa bantu soal sampah dan SORTARA aja nih."
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr("sortara.chatbot.requests.post", _fake_post_out_of_scope)
    oos = bot.answer_question("siapa pemenang liga champions?", api_key="dummy-gemini-key")
    assert oos.is_in_scope is False
    assert oos.source == "gemini_guardrail"
    assert "[OUT_OF_SCOPE]" not in oos.answer

    def _fake_post_error(url: str, *, headers: dict, json: dict, timeout: int):
        raise RuntimeError("network offline")

    monkeypatch.setattr("sortara.chatbot.requests.post", _fake_post_error)
    fallback = bot.answer_question("Botol plastik masuk tong warna apa?", api_key="dummy-gemini-key")
    assert fallback.is_in_scope is True
    assert fallback.source != "gemini_api"
    assert "Kuning" in fallback.answer


def test_chatbot_explains_live_scanning_feature(bot: SortaraChatbot):
    resp = bot.answer_question("jelasin aku soal fitur live scanning")
    assert resp.is_in_scope is True
    assert resp.matched_topic == "Live Scanning"
    assert "Live Scanning" in resp.answer
    assert "kamera depan" in resp.answer.lower()
    assert "tidak menggunakan kamera real-time" not in resp.answer.lower()


def test_chatbot_system_prompt_includes_live_scanning_and_latest_metrics(bot: SortaraChatbot):
    prompt = bot._build_sortara_system_prompt()
    assert "Live Scanning" in prompt
    assert "ONNX" in prompt
    assert "6 menu sidebar" in prompt
    assert "94,44%" in prompt


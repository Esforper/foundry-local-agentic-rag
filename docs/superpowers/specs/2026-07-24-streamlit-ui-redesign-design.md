# Tasarım Dokümanı — Streamlit Arayüz Yenileme ("Şık + Sağlam")

**Tarih:** 2026-07-24
**Durum:** Tasarım onaylandı, uygulamaya geçiliyor
**İlgili:** [2026-07-22-disiplin-rag-asistani-design.md](2026-07-22-disiplin-rag-asistani-design.md)

## 1. Amaç ve Kapsam

Mevcut `app.py` işlevsel ama görsel olarak "standart Streamlit" görünümünde (düz `text_input` +
buton, tek `st.spinner`, sade `expander`'lar, hiç tema yok). Amaç: **daha havalı, profesyonel ve
demoda etkileyici** bir arayüz — ama sürdürülebilirliği ve mevcut RAG mantığını bozmadan.

Seçilen yaklaşım: **Dengeli paket** — Streamlit'in kendi modern yetenekleri tam kullanılır (Katman
A), üzerine seçmece hafif bileşen kütüphaneleri eklenir (Katman B). Görsel yön: **açık + kurumsal**
(disiplin süreçleri temasına uygun resmî, güvenilir hava).

**Kapsam dışı:** RAG mantığının kendisi (retrieve/answer/agent karar mekanizmaları), model seçimi,
Streamlit'ten başka bir framework'e geçiş, ağır özel React bileşeni yazımı.

## 2. Görsel Kimlik

**Yön:** Açık + kurumsal, Microsoft/Fluent esintili.

| Öğe | Değer |
|---|---|
| Taban tema | `light` |
| Vurgu (primary) | `#0078D4` (Microsoft mavisi) |
| İçerik zemini | `#FFFFFF` |
| Bölüm/panel zemini | `#F5F7FA` |
| Ana metin | `#1B1B1F` |
| İkincil metin | `#5C5C66` |
| Başarı / uyarı / hata | `#107C10` / `#F7A600` / `#D13438` |
| Font | Temiz sans-serif (Segoe UI / Inter hissi) |
| Köşe yarıçapı | Hafif yuvarlak (kartlar ~10px) |
| Kart | İnce kenarlık + yumuşak gölge |

**Uygulama:** `.streamlit/config.toml` (tema tokenları) + `app.py` içinde küçük bir global CSS
bloğu (kart/rozet/boşluk detayları). CSS bloğu tek bir yardımcı fonksiyonda (`_inject_css()`)
toplanır; dağınık `unsafe_allow_html` çağrıları yapılmaz.

## 3. Modül Yapısı

Mevcut tek `app.py` büyüyecek. UI yardımcılarını ayırarak `app.py`'yi orkestrasyon katmanı olarak
tutuyoruz:

```
app.py                 # sayfa kurulumu, sekmeler, akış (ince orkestrasyon)
ui/
  __init__.py
  theme.py             # _inject_css(), sabitler (renkler), config.toml ile uyumlu
  components.py        # kart, rozet, skor-bar, metric, verdict kartı, boş-durum
  chat.py              # sohbet geçmişi render + chat_message balonları
  agent_view.py        # multi-agent canlı status + ajan adımları (steps) görselleştirme
assets/
  lottie/              # yerel Lottie JSON dosyaları (offline çalışsın diye gömülü)
```

**İzolasyon ilkesi:** Her modülün tek sorumluluğu var; `app.py` bunları çağırır. RAG katmanına
(`rag/`) yalnızca streaming için minimal ekleme yapılır (bkz. §5).

## 4. Özellik Tasarımı

### 4.1 Sohbet sekmesi (en büyük fark)
- `text_input` + buton → **`st.chat_message`** balonları + **`st.chat_input`**.
- Konuşma geçmişi `st.session_state["messages"]` içinde tutulur; her yeniden çalıştırmada render.
- Yanıt modu (Basit RAG / Multi-agent) seçimi sohbetin üstünde küçük bir segmented kontrol.
- Cevap **`st.write_stream`** ile token token akar (daktilo efekti). Bkz. §5.
- Her asistan mesajının altında kaynaklar/doğrulama/ajan-adımları ilgili bileşenlerle gösterilir.

### 4.2 Multi-agent canlı akış (demonun yıldızı)
- Tek spinner yerine **`st.status`**: adımlar canlı güncellenir ve genişler:
  `🧭 Planlanıyor → 🔍 Getiriliyor → ✍️ Sentezleniyor → ✅ Doğrulanıyor`.
- Orchestrator adım adım ilerlerken UI'a durum bildirir (bkz. §5 — orchestrator opsiyonel callback).
- Bittiğinde ajan hattı **antd `steps`** (veya native fallback) ile özet görsel olarak çizilir.

### 4.3 Kaynak ve doğrulama görselleştirme
- **`annotated-text`** ile cevabı dayandıran kaynak parçalarının önemli cümleleri vurgulanır.
- Benzerlik skoru düz metin yerine **skor-bar / renkli rozet** (yüksek=yeşil, orta=amber).
- Doğrulayıcı verdict'i (`grounded`/`partial`/`ungrounded`) renkli **verdict kartı** olarak.

### 4.4 Belgeler sekmesi
- Belge yokken **Lottie** boş-durum animasyonu + kısa yönlendirme.
- Üstte **`st.metric`** kartları: toplam belge sayısı, toplam parça sayısı.
- Belge listesi kart/tablo görünümünde; sil butonu ikon olarak, onay `st.toast` ile geri bildirim.

### 4.5 Genel cila
- Yükleme/işleme sırasında Lottie animasyon; başarıda `st.toast`.
- Başlık alanı: uygulama adı + "Yerel & çevrimdışı" rozeti + model bilgisi şık bir başlık kartında.

## 5. RAG Katmanına Minimal Ekleme (Streaming)

Mevcut fonksiyonlar **bozulmadan**, üzerine streaming varyantı eklenir:

1. `FoundryClient.chat_stream(system_prompt, user_prompt) -> Iterator[str]`
   - `client.chat.completions.create(..., stream=True)`; her `chunk.choices[0].delta.content` yield.
   - Mevcut `chat()` aynen kalır (verifier/planner/synthesizer onu kullanmaya devam eder).
2. `answer.answer_query_stream(question, client, k) -> (Iterator[str], sources)`
   - Bağlamı kurar, `chat_stream` döndürür; kaynaklar ayrıca döner. UI: önce `st.write_stream(gen)`,
     sonra kaynakları render eder.
3. Multi-agent: `Orchestrator.answer(question, on_step: Callable[[str], None] | None = None)`
   - Her aşamada `on_step("plan"|"retrieve"|"synthesize"|"verify")` çağrılır; UI bunu `st.status`'a
     bağlar. Final cevabın streaming'i opsiyonel (ilk sürümde sentez sonrası tek seferde yazılabilir;
     istenirse synthesizer da `synthesize_stream` ile akıtılır).

**Not:** Streaming yalnızca sunum/UX içindir; grounding, kaynak atıf ve "bilmiyorum" davranışı
değişmez.

## 6. Bağımlılıklar

`requirements.txt`'e eklenecek (hepsi hafif, saf-Python entegrasyon):
- `streamlit-lottie` — Lottie animasyonları (yerel JSON ile offline).
- `st-annotated-text` — vurgulu kaynak metni.
- `streamlit-extras` — stylable container, metric kartları, rozetler.
- `streamlit-antd-components` — steps/tag bileşenleri (ajan hattı).

**Offline ilkesi korunur:** Lottie JSON'ları `assets/lottie/` altında yerelde tutulur; çalışma
anında ağ çağrısı yapılmaz.

## 7. Uygulama Sırası (kademeli, her adım tek başına çalışır)

1. **Temel:** `.streamlit/config.toml` + `ui/theme.py` (`_inject_css`) + başlık kartı. → görünüm anında değişir.
2. **Belgeler sekmesi:** metric kartları + Lottie boş durum + kart listesi + toast.
3. **Sohbet iskeleti:** `st.chat_message`/`st.chat_input` + `session_state` geçmiş (henüz streaming yok).
4. **Streaming:** `chat_stream` + `answer_query_stream` + `st.write_stream`.
5. **Kaynak/doğrulama görselleştirme:** skor-bar, verdict kartı, `annotated-text`.
6. **Multi-agent canlı akış:** `on_step` callback + `st.status` + antd steps.
7. **Cila turu:** animasyonlar, boşluk/tipografi ince ayarı, tutarlılık.

## 8. Riskler ve Kararlar

- **Bağımlılık riski:** Bileşen kütüphaneleri (özellikle antd) Streamlit sürümüne duyarlı olabilir.
  Karar: her biri eklendikten sonra ayrı test; sorun çıkarsa native fallback (antd steps → native
  `st.columns` adımları) kullanılır. `streamlit==1.60` hedeflenir.
- **Offline:** Lottie ve fontlar yerelde; CDN'e bağımlı hiçbir görsel yok.
- **Performans:** Yerel SLM zaten yavaş; streaming *algılanan* hızı artırır (asıl fayda burada).
- **Kapsam kayması:** Katman C (embedding scatter, glassmorphism, özel React) bilinçli olarak
  dışarıda; istenirse ayrı bir spec ile ele alınır.

## 9. Başarı Kriterleri

- Uygulama açık-kurumsal temayla, tutarlı kart/tipografiyle açılıyor.
- Sohbet gerçek balonlarla ve geçmişle çalışıyor; Basit RAG cevabı token token akıyor.
- Multi-agent modda adımlar canlı görülüyor; ajan hattı görsel olarak çiziliyor.
- Kaynaklar vurgulu, skorlar bar/rozetle, doğrulama renkli kartla gösteriliyor.
- Tamamen offline; mevcut RAG davranışı (grounding, atıf, "bilmiyorum") değişmemiş.

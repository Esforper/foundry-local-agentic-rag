# foundry-local-agentic-rag

> **Yerel Disiplin Süreçleri Asistanı** — Fully offline, Turkish **RAG → agentic → multi-agent** assistant built on Microsoft **Foundry Local**.
>
> 🎓 Microsoft yaz stajı projesi · 🧠 SLM (küçük dil modeli) tabanlı · 🔌 %100 çevrimdışı · 🇹🇷 Türkçe

Bir üniversitenin disiplin yönetmeliği/prosedür belgelerini yükleyip, sorulara **yalnızca o belgelere
dayanarak** kaynak göstererek cevap veren bir asistan. Tüm model çalışması cihaz üstünde (Foundry Local)
gerçekleşir — veri hiçbir yere gitmez.

**Örnek senaryo:** *"Sınavda telefonla kopya çekerken yakalanan bir öğrenci için süreç, ceza seçenekleri,
savunma hakkı ve süreler nelerdir?"* → sistem ilgili maddeleri farklı belgelerden getirip birleştirir.

## 🗺️ Yol Haritası

Proje basit RAG'den başlayıp aşamalı olarak agentic ve multi-agent mimariye büyür:

- [x] **Faz 1 — RAG (MVP):** Belge yönetimi + kalıcı depolama + tek adımlı RAG + Streamlit arayüz ✅
- [ ] **Faz 2 — Agentic:** Tek ajan + araç kullanımı (function calling / ReAct); ajan *ne zaman* arama yapacağına kendi karar verir
- [ ] **Faz 3 — Multi-agent:** Orkestratör soruyu alt-sorulara böler → uzman retriever ajanlar → **doğrulayıcı ajan** (halüsinasyon/kaynak kontrolü). **SLM-öncelikli** desen: rutin işleri küçük model yapar, yalnızca zor akıl yürütmede daha büyüğe yükseltilir.

## 🏗️ Mimari (Faz 1)

```
Belgeler → chunk → embed → SQLite   |   Soru → embed → benzerlik → en yakın K parça → yerel LLM → kaynak-atıflı cevap
```

| Modül | Sorumluluk |
|---|---|
| `rag/config.py` | Ayarlar (model alias'ları, chunk boyutu, top-K) |
| `rag/store.py` | SQLite (documents + chunks, CASCADE silme) |
| `rag/foundry_client.py` | Foundry Local sarmalayıcı (chat + embeddings) |
| `rag/ingest.py` | Belge işleme (çıkar → chunk → embed → kaydet, hash idempotent) |
| `rag/retrieve.py` | Cosine benzerlik ile getirme |
| `rag/answer.py` | Bağlam + prompt + kaynak-atıflı cevap |
| `app.py` | Streamlit arayüz (Belgeler + Sohbet sekmeleri) |

## ⚙️ Kurulum (Windows)

1. **Foundry Local** kur ve doğrula:
   ```powershell
   winget install Microsoft.FoundryLocal
   foundry --version
   ```
2. Kullanılabilir modelleri gör (doğru alias'ları seçmek için):
   ```powershell
   foundry model list
   ```
3. Python sanal ortamı + bağımlılıklar:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install foundry-local-sdk-winml openai streamlit pypdf numpy
   ```
4. (Gerekirse) `rag/config.py` içindeki `CHAT_MODEL_ALIAS` / `EMBED_MODEL_ALIAS` değerlerini
   `foundry model list` çıktısındaki gerçek alias'larla güncelle.

## ▶️ Çalıştırma

```powershell
streamlit run app.py
```

- **📁 Belgeler** sekmesi: PDF/TXT yükle, listele, sil. Yüklenen belgeler SQLite'ta **kalıcıdır**
  (her açılışta yeniden işlenmez).
- **💬 Sohbet** sekmesi: soru sor, kaynak-atıflı cevap al.

> İlk açılışta Foundry Local execution provider'ları ve modelleri indirir (birkaç dakika). Sonrası hızlıdır.

## 🧰 Teknoloji

Foundry Local · Qwen3 (chat) · qwen3-embedding-0.6b (embeddings) · Streamlit · SQLite · pypdf · numpy · Python

## 📝 Notlar

- Sohbet modeli varsayılan `qwen3-4b` (GTX 1650'ye sığar, hızlı, Türkçesi iyi). Daha kaliteli ama
  yavaş isteğe: `qwen2.5-7b` / `qwen3-8b`. Daha hızlı: `qwen3-1.7b` / `phi-4-mini`. (config'te tek satır.)
- Python 3.11–3.13 önerilir; kurulumda wheel sorunu olursa bu sürümlerle bir venv kur.
- Asistanın cevapları **bilgilendirme amaçlıdır, resmî bir görüş değildir.**

---

*Tasarım dokümanı: [`docs/superpowers/specs/2026-07-22-disiplin-rag-asistani-design.md`](docs/superpowers/specs/2026-07-22-disiplin-rag-asistani-design.md)*

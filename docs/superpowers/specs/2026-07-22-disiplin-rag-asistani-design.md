# Tasarım Dokümanı — Öğrenci Disiplin Süreçleri RAG Asistanı

**Tarih:** 2026-07-22
**Durum:** MVP tasarımı onaylandı, uygulamaya geçiliyor

## 1. Amaç ve Kapsam

Türkçe, tamamen **yerel/çevrimdışı** çalışan bir soru-cevap asistanı. Kullanıcı üniversitenin
disiplin yönetmeliği ve prosedür belgelerini yükler; sistem, sorulara **yalnızca bu belgelere
dayanarak**, kaynak (belge/madde) göstererek cevap verir. Microsoft **Foundry Local** ile
cihaz üstünde SLM (küçük dil modeli) inference + **RAG** (Retrieval-Augmented Generation) deseni.

**Örnek senaryo:** "Sınavda telefonla kopya çekerken yakalanan bir öğrenci için süreç, ceza
seçenekleri, savunma hakkı ve süreler nelerdir?" → sistem ilgili maddeleri farklı belgelerden
getirip birleştirerek cevaplar.

**Fazlar:**
- **Faz 1 (MVP):** Tek adımlı RAG + belge yönetimi + Streamlit arayüz. *(Bu dokümanın odağı.)*
- **Faz 2 (sonraki):** Multi-agent — soru ayrıştırma + uzman ajanlar + doğrulayıcı ajan.

## 2. Gereksinimler

**Fonksiyonel (MVP):**
- Belge yükleme (PDF/TXT/MD), listeleme, silme; **kalıcı** (SQLite dosyası).
- Yüklemede otomatik ingest; **hash ile idempotent** (aynı içerik iki kez işlenmez).
- Soru → en ilgili K parçayı getir → yerel LLM ile cevap üret.
- Cevapta **kaynak atıf** (belge adı) ve "resmî görüş değildir" notu.
- Bağlam yetersizse **"bilmiyorum"** davranışı (halüsinasyon önleme).
- Streamlit arayüz: **Belgeler** sekmesi + **Sohbet** sekmesi.

**Fonksiyonel olmayan:**
- Tamamen offline (ilk model indirme hariç ağ yok).
- Hedef donanım: Intel i5-10300H / 24 GB RAM / GTX 1650 4 GB (NPU yok).
- Dil: Türkçe.

## 3. Teknoloji Yığını

| Katman | Seçim |
|---|---|
| Runtime | Microsoft Foundry Local (OpenAI-uyumlu yerel REST servisi) |
| SDK | `foundry-local-sdk-winml` (Windows) + `openai` |
| Sohbet modeli | `qwen2.5-7b-instruct` (Türkçe kalitesi iyi) — yavaşsa `qwen2.5-1.5b` / `phi-4-mini` |
| Embedding modeli | `qwen3-embedding-0.6b` (çok dilli) |
| Arayüz | Streamlit |
| PDF | pypdf |
| Vektör benzerliği | numpy (cosine, brute-force) — Faz 2'de `sqlite-vec` |
| Veri | SQLite (yerleşik `sqlite3`) |

**Model seçim notu:** İlk adımda `qwen2.5-7b-instruct` ile `qwen2.5-1.5b` hız/Türkçe-kalite
kıyası yapılıp biri seçilecek (config'te tek satır değişiklik).

## 4. Mimari

```
[Belgeler (PDF/TXT)]
      │ (1) yükle → metin çıkar → chunk'la → embed'le → kaydet
      ▼
  [SQLite]  documents + chunks (metin + embedding + kaynak)
      │
Soru ─(2)─► embed'le ─(3)─► cosine benzerlik ─► en yakın K parça
                                                      │
                        (4) prompt = sistem + bağlam + soru
                                                      ▼
                             [Foundry Local — Qwen2.5] ─► kaynak-atıflı cevap
```

**Modüller (her biri tek sorumlulukta):**
- `rag/config.py` — yollar, model alias'ları, sabitler.
- `rag/store.py` — SQLite şeması + belge/chunk CRUD.
- `rag/foundry_client.py` — Foundry Local sarmalayıcı (chat + embeddings).
- `rag/ingest.py` — tek dosya ingest: çıkar → chunk → embed → kaydet (hash idempotent).
- `rag/retrieve.py` — `get_top_chunks(query, k)` cosine benzerlik.
- `rag/answer.py` — `answer_query(question)` retrieve + prompt + chat + kaynak.
- `app.py` — Streamlit arayüz (iki sekme).

## 5. Veri Modeli (SQLite)

```sql
documents(
  id PK, filename, source_name, file_hash UNIQUE, uploaded_at, chunk_count
)
chunks(
  id PK, doc_id FK→documents.id ON DELETE CASCADE,
  ordinal, section, text, embedding (JSON float listesi)
)
```
`PRAGMA foreign_keys = ON` → belge silinince chunk'lar otomatik silinir.

## 6. Prompt Tasarımı

Sistem promptu şu kuralları dayatır: (1) yalnızca verilen bağlamı kullan, (2) bağlamda yoksa
"bilmiyorum" de, uydurma, (3) Türkçe cevap ver, (4) hangi belgeye dayandığını belirt,
(5) sonuna "bilgilendirme amaçlıdır, resmî görüş değildir" notu ekle. Sıcaklık düşük (0.1).

## 7. Hata Yönetimi

- Foundry Local servisi/model yüklenemezse arayüzde net hata.
- PDF'ten metin çıkmazsa (taranmış görüntü PDF) → "metin çıkarılamadı" uyarısı.
- Hiç belge yokken soru → "önce belge yükleyin" mesajı.
- Aynı dosya tekrar yüklenirse → "zaten yüklü, atlandı".

## 8. Test / Doğrulama

- Cevaplanabilir + cevaplanamaz soru seti (kopya senaryosu dahil).
- Kaynak doğruluğu: getirilen parçalar gerçekten ilgili mi?
- "Bilmiyorum" davranışı: belgede olmayan soruda uydurmuyor mu?
- Performans: tipik soruda cevap süresi (model seçim kararına girdi).

## 9. Faz 2 — Multi-agent (uygulandı ✅)

`rag/agents/` altında dört ajan + orkestratör:
- **Planlayıcı** (`planner.py`): soruyu alt-sorulara böler (fiil → ceza → prosedür → süre).
- **Getirici**: her alt-soru için `retrieve.get_top_chunks` ile bağlam toplar (dedupe'lı).
- **Sentezleyici** (`synthesizer.py`): alt-soru bağlamlarını tek, kaynak-atıflı cevaba birleştirir.
- **Doğrulayıcı** (`verifier.py`): cevabın bağlama dayandığını denetler (grounded/partial/ungrounded).
- **Orkestratör** (`orchestrator.py`): plan → getir → sentezle → doğrula akışını yürütür, bir "trace" döndürür.

Arayüzde **⚡ Basit RAG** ve **🧠 Multi-agent** modları yan yana; multi-agent modunda ajan adımları
ve doğrulama sonucu gösterilir. **SLM-öncelikli**: tüm ajanlar aynı yerel küçük modelde (Foundry
Local) çalışır. Belge yönetimi ve SQLite katmanı aynen korunur. Ayarlar: `SUBQ_TOP_K`,
`MAX_SUBQUESTIONS`, `ENABLE_VERIFIER` (config.py).

## 10. Kapsam Dışı (YAGNI)

Kullanıcı yönetimi/auth, bulut senkronizasyonu, çoklu-kullanıcı eşzamanlılığı, gelişmiş vektör
veritabanı (Faz 2), streaming cevap (opsiyonel iyileştirme), belge sürüm takibi.

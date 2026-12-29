# Offline RAG Assistant

**English summary.** A Turkish question-answering assistant for university regulations that runs entirely on the device with Microsoft Foundry Local. Built as the project for the online Microsoft Türkiye AI Innovators program, summer 2026.

- **Flow:** a LangGraph graph lets a small language model pick one of three tools (search documents, fetch an article by number, or answer without documents), then writes the answer, repairs it if needed and checks it. Tool rounds are capped at 2.
- **Retrieval:** structure-aware chunking by article, then dense and BM25 search merged with reciprocal rank fusion.
- **Checks:** answers cite their sources and pass a lexical grounding check. If the small model starts repeating itself, the answer is regenerated once with a shorter context.
- **What I measured:** on a CPU-only laptop, reading the prompt took 89% of the response time, so the work went into shrinking the context rather than the answer. Answers still take tens of seconds on that machine.
- **Stack:** Python, LangGraph, LangChain, Foundry Local (qwen3), SQLite, Streamlit.

The rest of this document is in Turkish.

---

> **Yerel Okul Yönetmeliği Asistanı** — Tamamen çevrimdışı, Türkçe **RAG** asistanı.
> **LangGraph + LangChain** üzerine kurulu, Microsoft **Foundry Local** ile çalışır.
>
> 🎓 Microsoft Türkiye AI Innovators programı projesi (Yaz 2026) · 🧠 SLM (küçük dil modeli) tabanlı · 🔌 %100 çevrimdışı · 🇹🇷 Türkçe

Bir üniversitenin **yönetmelik, yönerge ve kılavuz** belgelerini yükleyip — eğitim-öğretim ve sınav
yönetmeliği, öğrenci disiplin süreçleri, burs yönergesi, etik ilkeler — sorulara **yalnızca o belgelere
dayanarak** kaynak göstererek cevap veren bir asistan. Tüm model çalışması cihaz üstünde gerçekleşir —
veri hiçbir yere gitmez.

**Örnek senaryo:** *"Bursum hangi durumlarda kesilir?"* → ajan `belge_ara` aracını kendi sorgusuyla
çağırır, Burs Yönergesi'nden ilgili **maddeyi** getirir, cevabı o maddeye dayandırır ve cevabın
gerçekten kaynaklardan geldiğini denetleyip damgalar.

---

## 🤖 Ne yapar? Kararı modelin verdiği bir graf

Klasik RAG her soruya aynı işlemi uygular: ara → cevapla. Burada **model kendi kararını
veriyor** — hangi aracı çağıracağını seçiyor, ve bu seçim cevabın nasıl yazılacağını da
belirliyor:

```
                         Soru
                          │
                   ┌──────▼──────┐
                   │  araç seç   │   kısa LLM turu (max 200 token)
                   └──────┬──────┘
                          │
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
   belge_ara         madde_getir         genel_cevap
   (hibrit RAG)     (madde çağrısı)   (belge gerekmiyor)
        └────────┬────────┘                  │
                 ▼                           ▼
      kaynak-atıflı cevap              serbest cevap
                 │                           │
                 ▼                           │
      🔁 bozulduysa onar                     │
                 │                           │
                 ▼                           ▼
      ✅ dayanak kontrolü               (kontrol yok — belge iddiası yok)
```

**İstenen ayrım tam olarak bu:** RAG araması bir araç, belgesiz normal cevap ayrı bir araç.
`belge_ara` ile gelen cevap kaynak gösterir ve dayanak kontrolünden geçer; `genel_cevap` ile
gelen cevap ne kaynak gösterir ne de denetlenir — çünkü ortada denetlenecek bir belge iddiası
yoktur.

**Model araç çağırmazsa ne olur?** Küçük modeller bunu yapar. Graf iki şekilde toparlar:
çağrıyı düz metin olarak yazmışsa ayrıştırır, hiç çağırmamışsa soruyu kendisi `belge_ara`'ya
verir. Yani ajan başarısız olduğunda sistem **klasik RAG'e düşer**, boş cevaba değil.

**Neden LangGraph?** Akış bir durum makinesi olarak tanımlı: düğümler, koşullu kenarlar ve
`messages` üzerindeki reducer'lar. Bunun ölçülebilir karşılığı arayüzde görünüyor — hangi
düğümün çalıştığı, hangi aracın hangi sorguyla çağrıldığı ve ne döndüğü canlı akıyor
(`stream_mode=["values","updates","messages","custom"]`).

---

## 🗺️ Yol Haritası

Proje basit RAG'den başlayıp aşamalı olarak agentic mimariye büyüdü:

- [x] **Faz 1 — RAG (MVP):** Belge yönetimi + SQLite kalıcı depolama + tek adımlı RAG + Streamlit arayüz
- [x] **Faz 2 — Çok ajanlı:** Planlayıcı → Getirici → Sentezleyici → Doğrulayıcı boru hattı
- [x] **Faz 3 — Test & Değerlendirme:** plan-uyum matrisi · birim testleri · canlı değerlendirme · getirme teşhisi
- [x] **Faz 4 — Agentic (bu sürüm):** Faz 2'nin *sabit* boru hattı, **karar veren** bir sisteme dönüştü:
  yönlendirici ajan (0 LLM çağrısı) · tool-calling ajanı · yapı-farkında parçalama ·
  hibrit getirme · ölçüme dayalı gecikme optimizasyonu
  → [tasarım notu](docs/superpowers/specs/2026-08-25-agentic-rag-yeniden-tasarim.md)
- [x] **Faz 5 — LangGraph'a taşıma (bu sürüm):** dört elle yazılmış rota tek bir grafa
  indirildi · araçlar LangChain `@tool` · **RAG araması ile belgesiz cevap ayrı araçlar** ·
  arayüz tek soru-cevap alanına sadeleşti, araç çağrıları görünür kaldı
  → [tasarım notu](docs/superpowers/specs/2026-08-31-langgraph-arac-ajani.md)
- [ ] **Gelecek fikirler:** `sqlite-vec` vektör indeksi, çok turlu konuşma hafızası,
  yeniden sıralama (rerank) — üçü de bu donanımda gecikme bütçesine sığmıyor
  ([neden](docs/superpowers/specs/2026-08-25-agentic-rag-yeniden-tasarim.md#yapılmayanlar))

---

## 🧩 Mimari

| Modül | Sorumluluk |
|---|---|
| `rag/config.py` | Ayarlar + **profiller** (`RAG_PROFILE=fast\|balanced\|quality`) |
| `tools/record_demo.py` | Demo ekran kaydını betikle alır (Playwright, 1920×1080 + sahne manifesti) |
| `tools/assemble_demo.py` | Kaydı kurgular: bekleme sahnelerini hızlandırır, `cue_sheet.md` üretir |
| `rag/chunking.py` | **Yapı-farkında parçalama** (BÖLÜM → MADDE → a/b maddeleri) |
| `rag/store.py` | SQLite (documents + chunks + section, CASCADE silme) |
| `rag/foundry_client.py` | Foundry Local sarmalayıcı (chat + stream + **tool-calling** + embeddings) |
| `rag/ingest.py` | Belge işleme (çıkar → parçala → göm → kaydet, hash idempotent) |
| `rag/retrieve.py` | **Hibrit getirme**: dense cosine + BM25, RRF ile birleştirme |
| `rag/answer.py` | Bağlam bütçesi + prompt + kaynak-atıflı cevap |
| `rag/reindex.py` | Korpusu güncel parçalama kurallarıyla yeniden indeksleme |
| `rag/graph/tools.py` | **LangChain araçları**: `belge_ara` · `madde_getir` · `genel_cevap` |
| `rag/graph/agent.py` | **LangGraph grafı**: seç → araçlar → cevapla → onar → doğrula |
| `rag/graph/llm.py` | `ChatOpenAI`'ı Foundry Local'e bağlar (araç turu / cevap turu) |
| `rag/graph/state.py` | Graf durumu + reducer'lar (kanıt turlar arası birikir) |
| `rag/focus.py` | **Cümle odaklama**: getirilen parçalardan cevabı taşıyan 2-3 cümle (model çağırmaz) + üretim çökerse alıntı yedeği |
| `rag/verify.py` | **Dayanak kontrolü** (sözcüksel, bedava; LLM sürümü opsiyonel) |
| `app.py` · `ui/` | Streamlit arayüz (Sohbet · Belgeler · Testler) |
| `eval/` · `tests/` | Plan-uyum matrisi, birim testleri, canlı değerlendirme |

---

## 🔍 Parçalama neden yeniden yazıldı? (projenin en önemli düzeltmesi)

İlk sürüm metni **her 900 karakterde bir** kesiyordu. Bir yönetmelik korpusunda bu, cevabı
yorumlamak için gereken tek şeyi kaybettiriyor: **maddenin başlığını.**

Eski parçalama şöyle bir parça üretiyordu:

```
r aya kadar uzaklaştırma cezasını gerektiren eylemler şunlardır:
1) Öğrenme ve öğretme hürriyetini engelleyici ...
```

Bu parça tek başına kullanılamaz — kelime ortasından başlıyor, ve daha kötüsü, bu maddeler
*kınama* cezasına mı yoksa *uzaklaştırma* cezasına mı ait belli değil. Kınama listesinin yanında
getirildiğinde model ikisini ayırt edemez ve **yanlış cezayı söyler**.

Yeni parçalayıcı önce belgenin kendi yapısını çözümlüyor, sonra boyut bütçesine paketliyor.
Her parça başlık yolunu (breadcrumb) metninin içinde taşıyor:

```
[MADDE 54 › a) Kınama]
a) Kınama: Öğrenciye kusurlu davranışlarından dolayı kınandığının bildirilmesidir...
5) Sınavlarda kopyaya teşebbüs etmek,

[MADDE 54 › c) Yükseköğretim kurumundan bir yarıyıl için uzaklaştırma]
...
3) Sınavlarda kopya çekmek veya çektirmek,
```

Artık *kopyaya teşebbüs* ile *kopya çekmek* ayrı cezalara ait olduklarını kendileri söylüyor.
Bu davranış `tests/test_chunking.py::test_each_offence_list_carries_its_own_penalty_heading`
ile kilitlendi.

Ek olarak: sayfa numaraları (`1 / 30`) temizleniyor, satır sonu tirelemesi onarılıyor,
parçalar **asla kelime ortasından** bölünmüyor, ve her parçanın `section` bilgisi SQLite'a yazılıyor
(bu alan eskiden şemada vardı ama hiç doldurulmuyordu).

---

## ⚡ Gecikme: neyin pahalı olduğunu ölçtük

Referans makine: **i5-10300H, CPU-only çıkarım** (bu makinede Foundry Local kataloğu GPU varyantı
sunmuyor — `foundry model list` → `Device: CPU`).

İlk ölçüm, optimizasyon önceliklerini tersine çevirdi:

```
qwen3-4b · 3916 karakter prompt · 600 token bütçe
  toplam 227.8 sn  →  prefill (prompt okuma) 202.6 sn  +  decode (yazma) 25.2 sn
```

**Gecikmenin %89'u prefill.** Yani cevabı kısaltmak neredeyse hiçbir şey kazandırmıyor;
kazanç **bağlamı küçültmekte**. Prompt boyutuna göre ölçüm:

| Model | 476 karakter | 1276 karakter | 2476 karakter | decode |
|---|---|---|---|---|
| `qwen3-4b` | 19.6 sn | 40.5 sn | ~78 sn | 3.3 tok/sn |
| `qwen3-1.7b` | 9.9 sn | 20.3 sn | 37.5 sn | 5.2 tok/sn |

Bu veriye dayanan kararlar:

1. **`MAX_CONTEXT_CHARS`** — modele giden metin için sert bir tavan. En büyük tek kaldıraç.
2. **Profiller** — üçü de aynı embedding modelini kullanır, yani profil değiştirmek dizini
   geçersiz kılmaz (yeniden ingest/reindex gerekmez):

   | Profil | Sohbet modeli | top-k | Bağlam | Ne zaman |
   |---|---|---|---|---|
   | `fast` (varsayılan) | qwen3-1.7b | 3 | 1800 | En hızlısı; üretim kalitesi dalgalı |
   | `balanced` | qwen3-4b | 3 | 1800 | Büyük model, küçük bağlam bütçesi |
   | `quality` | qwen3-4b | 4 | 3200 | En iyi cevap, en uzun bekleme |

   `balanced` iki ölçümün kesişiminden çıktı: gecikmeyi prefill belirliyor (yani bağlam pahalı),
   ama asıl bozulan bileşen 1.7B modelin üretimi. Bu profil modele para verir, bağlama vermez.
3. **Yönlendirici** — gereksiz ajanları hiç çalıştırmaz. Alan dışı soru modele **hiç gitmez**.
4. **Doğrulayıcı LLM'den çıkarıldı** — eski doğrulayıcı tüm bağlamı ikinci kez modele gönderiyordu
   (~40 sn). Yerine sözcüksel dayanak kontrolü: cevabın her cümlesinin kelime dağarcığı kaynak
   metinlerde geçiyor mu? Bedava, anlık, ve kendisi halüsinasyon göremez.
   (LLM sürümü `verify_with_model` olarak duruyor.)
5. **Ajan başına token bütçeleri** — planlayıcıya 600 token vermenin anlamı yok.
6. **Streaming** — ilk token yine ~30 sn sonra geliyor ama kullanıcı boş ekrana bakmıyor.

> **Dürüst sonuç:** bu donanımda cevaplar hâlâ saniyeler değil, onlarca saniye sürüyor.
> Planın "~1-3 sn" hedefi CPU-only bir makinede küçük bir model için gerçekçi değil;
> ölçüm bunu göstermek ve nedenini açıklamak için var.

### Sessiz bir hata: bağlamın kendisi modeli bozuyordu

Uçtan uca ilk denemede cevap şuna dönüştü:

> Sınavda kopya çeken öğrenciye, **kopya çeken öğrencinin sınav notu, kopya çeken
> öğrencinin sınav notu, kopya çeken öğrencinin sınav notu, …**

Tehlikeli yanı şu: döngüdeki **her kelime gerçekten kaynak metinden geliyor**,
dolayısıyla sözcüksel dayanak kontrolü bu cevabı *kusursuz derecede dayanaklı*
olarak puanlıyordu. Akıcı, kaynaklı, ve tamamen işe yaramaz.

İlk hipotez decoding parametreleriydi. Sıcaklığı 0.1'den 0.4'e çıkarmak bazı
koşularda düzeltti — ama tutarlı değildi (0.7 yine çöktü). Asıl sebep başkaydı:

| Bağlam | Sıcaklık | Prompt | Süre | Sonuç (2 koşu) |
|---|---|---|---|---|
| 3 parça | 0.4 | 1860 karakter | 140 sn | ❌ 2/2 dejenere |
| **1 parça** | **0.4** | **913 karakter** | **37 sn** | ✅ **2/2 temiz** |
| 1 parça | 0.7 | 913 karakter | 57–118 sn | ⚠️ 1/2 |

Getirilen üçüncü parça kılavuzun **ek form şablonlarından** biriydi:

```
İmza :          İmza :
Tarih / Saat :  Tarih / Saat :
Adı Soyadı :    Adı Soyadı :
EK-3 Tanık İfadeye Çağrı **/**/20** Sayı:
```

Yani modelin bağlamında, tekrar eden etiket çiftlerinden oluşan **işlenmiş bir
"tekrar et" örneği** duruyordu. Bu bir decoding sorunu değil, bir **veri kalitesi**
sorunuydu. Üç katmanlı çözüm:

1. **Ingest'te ele** — `chunking.is_boilerplate` etiket-ağırlıklı ve yer tutucu
   yoğun blokları dizine hiç almıyor — kılavuzun ek form sayfaları (16 parça) dizine girmiyor.
   Kural iki koşullu, çünkü bir *Tanımlar* maddesi de `ANO :` biçimindedir — ama
   onun etiketlerinin ardında gerçek tanımlar vardır.
2. **Bağlam bütçesini sert bir tavana bağla** (`MAX_CONTEXT_CHARS`) — prefill baskın
   olduğu için modele giden karakter sayısı doğrudan gecikme demek.
3. **Yine de olursa yakala ve onar** — çünkü bu bir *azaltma*, ortadan kaldırma değil.
   Doğrulayıcı üç çöküş biçimini tespit ediyor: **ifade döngüsü** (aynı 5-gram 3'ten
   fazla kez), **karakter dizisi** ("e3333…"), ve **yineleme** (aynı pasajın iki ayrı
   başlık altında kopyalanması). Ajan cevabı tek seferlik, **tek parça bağlamla**
   yeniden üretiyor. Onarımın asıl kaldıracı kısa bağlam, sıcaklık değil — tabloya
   göre 0.7'ye çıkmak işleri *kötüleştiriyor*. İkinci deneme de çökerse ilki
   korunuyor ve `ungrounded` işaretleniyor; bozuk cevap yeşil rozetle gösterilmiyor.

   Dedektörün **eşiği ölçümle düzeltildi**. İlk sürüm "karakter çeşitliliği < 0.05"
   diyordu; bu korpustaki sağlıklı Türkçe cevaplar 0.036–0.047 arasında ölçülünce
   dedektör *doğru* cevapları da bozuk sayıp her soruda ikinci bir üretim
   tetikledi — gecikme iki katına çıktı ve iyi bir cevabın yerine tek parçadan
   üretilmiş zayıf bir cevap geçti. Eşik 0.03'e indirildi ve yineleme kontrolü
   eklendi. Ayrıca onarım artık **ret cümlesi döndüremiyor**: tek parça bağlam
   "bilgi yok" diyebilir, oysa bilgi görmediği parçalardaydı — yanlış bir ret,
   işaretlenmiş bozuk bir cevaptan daha zararlı.

> **Yan bulgu:** `frequency_penalty` bu Foundry Local sürümünde (0.10.2) alanı
> **göndermenin kendisi** üretimi bozuyor — değeri `0.0` olsa bile. Sıfırdan
> farklıysa boş cevap, sıfırsa bozuk cevap. Bu yüzden parametre hiç gönderilmiyor.

Kararlar `tests/test_chunking.py` ve
`tests/test_plan_conformance.py::test_decoding_avoids_greedy_collapse` ile kilitli.

---

## 🛠️ Araçlar ve grafın kararları

`qwen3` ailesi Foundry Local kataloğunda **tool-calling** destekliyor
(`foundry model info qwen3-4b` → `Capabilities: reasoning, tool-calling`).
Program modele bağlam *vermiyor* — model kendi arıyor:

| Araç | Ne yapar | Cevap nasıl yazılır |
|---|---|---|
| `belge_ara(sorgu, adet)` | Belgelerde hibrit arama | Kaynak-atıflı, dayanak kontrollü |
| `madde_getir(madde)` | Maddeyi numarasıyla getirir (aramak yerine) | Kaynak-atıflı, dayanak kontrollü |
| `genel_cevap(konu)` | Belge gerekmeyen sorular (selamlaşma, kapsam) | Serbest, kaynaksız, kontrolsüz |

Araçlar LangChain'in `content_and_artifact` biçimini kullanıyor: **metin** modele,
**parça nesneleri** grafa gidiyor. Yani atıflar, modele gösterilen metinden yeniden
ayrıştırılmıyor — bu, eski sürümde kaynakların kaybolduğu yerdi.

Her tur, konuşmanın tamamını yeniden gönderir; CPU'da bu doğrudan gecikme çarpanı demek.
Bu yüzden `MAX_TOOL_ROUNDS` bir kalite ayarı değil, **sert bir bütçe** (varsayılan 2) ve
ikinci tur yalnızca **ilk arama boş dönerse** çalışıyor. Araç sonuçları `TOOL_RESULT_CHARS`
ile kırpılıyor.

**İki tur, iki prompt.** Araç seçmek ile düzyazı yazmak farklı işler; ikisini tek prompt'a
vermek burada kırıldı — model, araç talimatlarını elinde tutarken cevap yazması istenince
**talimat listesinin kendisini** yazdı. Graf bu ayrımı düğüm sınırı olarak koruyor: `select`
düğümü yalnızca araç seçiyor, `answer` düğümü `rag/answer.py`'ın prompt'uyla yazıyor.

---

## ⚙️ Kurulum (Windows)

```powershell
winget install Microsoft.FoundryLocal
foundry --version

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Kullanılabilir model alias'larını görmek için: `foundry model list`
(gerekirse `rag/config.py` içindeki profil model adlarını güncelleyin.)

## ▶️ Çalıştırma

```powershell
# Foundry Local servisi zaten çalışıyorsa (foundry status → Ready), uygulamayı ona
# BAĞLA. Aksi halde uygulama kendi servisini kurmaya çalışır ve ilk açılışta
# execution provider indirmesine takılır — bu makinede CUDA EP indirmesi 12 dakika
# sonra hâlâ %10'daydı. Bağlanınca ilk cevap 4.5 saniyede geldi.
$env:FOUNDRY_BASE_URL = "http://127.0.0.1:55544/v1"   # foundry status'ün yazdığı URL

streamlit run app.py                                # hız profili (varsayılan)
$env:RAG_PROFILE="balanced"; streamlit run app.py   # büyük model, aynı bağlam bütçesi
$env:RAG_PROFILE="quality";  streamlit run app.py   # kalite profili

# Profil değiştirmeden önce ilgili modeli belleğe al (bir kereliğine):
foundry model load qwen3-4b
```

- **💬 Sohbet** — soru sor. Mod seçici: **Otomatik** (yönlendirici karar verir) · **Basit** · **Derin** · **Araçlı**.
  Her cevabın üstünde yönlendiricinin *neden* o rotayı seçtiği, altında süre, doğrulama sonucu,
  araç çağrıları ve kaynaklar (madde yolu ile) görünür.
- **📁 Belgeler** — PDF/TXT/MD yükle, sil. Her belgenin **nasıl parçalandığını** (madde yapısı)
  açıp inceleyebilirsin.
- **🧪 Testler** — plan-uyum matrisi, birim testleri, canlı değerlendirme.

> İlk açılışta Foundry Local execution provider'ları ve modelleri indirir (birkaç dakika).

### Hangi modele bağlandığına dikkat et (ölçüldü: 8.5 sn ⟷ 61 sn)

`foundry server start` ile açılan sunucu, yalnızca **CPU** varyantını sunuyor
(`qwen3-1.7b-generic-cpu`) — çalıştırma sağlayıcıları (execution provider) kayıtlı
olmadığı için CUDA yapısı katalogda görünmüyor. Aynı soru, aynı adım:

| Yüklü varyant | Araç seçme turu | Toplam |
|---|---|---|
| `qwen3-1.7b-cuda-gpu` | **8.5 sn** | ~30 sn |
| `qwen3-1.7b-generic-cpu` | **61 sn** | 141–234 sn |

CUDA yapısını almanın yolu SDK'nın EP kaydını bir kez çalıştırmasıdır — uygulamayı
`FOUNDRY_BASE_URL` vermeden bir kez açmak bunu yapar. Sonrasında `attach()` zaten
hızlandırılmış varyantı tercih eder (`_pick_variant`).

**Profil `fast`'te kalmalı.** `balanced` (qwen3-4b) denendi ve ölçümle reddedildi: bu
makinedeki `qwen3-4b-generic-gpu` yapısı "2+2 kaç eder?" sorusuna bile cevap veremiyor,
ham sohbet şablonu işaretlerini metin olarak basıyor. Aynı 8 soruluk bataryada
1.7b **5/8** ve 8-45 sn, 4b 4/8 (üçü sahte) ve 47-161 sn
([ayrıntı](docs/superpowers/specs/2026-08-31-langgraph-arac-ajani.md#qwen3-4b-denendi-ve-reddedildi-2026-09-01)).

### Loglar

Her soru diske iz bırakır:

```
logs/asistan.log     satır satır: hangi düğüm, hangi araç, ne kadar sürdü, ne sonuçlandı
logs/sorular.jsonl   soru başına tek JSON satırı — araçlar, kaynaklar, doğrulama, cevap
```

Bir cevabın neden bozulduğunu anlamak için `.log`, "modelin kaç kez yanlış aracı
seçtiğini" saymak için `.jsonl` dosyasına bak. Streamlit'in kendi hataları (ör.
tarayıcı sekmesi kapanınca Windows'un attığı `ConnectionResetError`) da aynı dosyaya
düşer — o hata zararsızdır, websocket bağlantısının koparılmasının Windows'taki
karşılığıdır, uygulamayı etkilemez.

### Parçalama kuralları değişince

```powershell
python -m rag.reindex                                       # Foundry Local'ı başlatır
python -m rag.reindex --attach http://127.0.0.1:PORT/v1     # çalışan servise bağlan
```

Parçalama değişikliği her gömülü vektörü etkiler; bu komut `data/documents/` içindeki dosyalardan
dizini yeniden kurar (yeniden yükleme gerekmez). Port için `foundry status`.

---

## 🧪 Test & Değerlendirme

**Birim testleri** — mock'lu istemci kullanır, **model gerektirmez**, saniyeler içinde çalışır:

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

Kapsam: yapı-farkında parçalama (madde başlıklarının korunduğunun kanıtı), hibrit getirme,
grafın dalları (araç çağrısı gelmediğinde aramaya düşme, metne yazılmış çağrıyı kurtarma,
bozuk cevabı onarma), iki araç ayrımı, dayanak kontrolü, bağlam bütçesi, SQLite CASCADE silme
ve plan-uyum kontrolleri. Graf testleri LangChain'in sahte sohbet modellerini enjekte eder —
küçük modelin hatalı davranışları ancak böyle deterministik olarak test edilebilir.

**Canlı değerlendirme** — gerçek modeli çalıştırır:

```powershell
python -m eval.run_eval                      # 🤖 LangGraph araç ajanı
python -m eval.run_eval --mode simple        # ⚡ tek adım RAG baseline (ajansız)
python -m eval.run_eval --mode both          # baseline + ajan, aynı sorular
python -m eval.run_eval --limit 3            # hızlı deneme
python -m eval.run_eval --attach http://127.0.0.1:PORT/v1   # çalışan servise bağlan
python -m eval.run_eval --resume             # yarım kalan koşuyu tamamla
```

Rapor artık **her sorunun hangi rotaya gittiğini** ve rota dağılımını da yazıyor —
yönlendiricinin davranışı da bir sonuç.

**Getirme teşhisi** — sadece embedding çağırır (dakikalar değil saniyeler):

```powershell
python -m eval.retrieval_probe --attach http://127.0.0.1:PORT/v1
```

Yanlış cevabın iki farklı sebebi vardır: (a) doğru parça hiç getirilmedi, (b) getirildi ama model
kullanamadı. Bu probe (a)'yı ölçer — beklenen belge getirilmediyse hiçbir prompt iyileştirmesi
o soruyu kurtaramaz.

---

## ⚠️ Bilinen sınır

*"Savunma hakkı ve süresi nedir"* gibi sorular doğru maddeyi **#1 sırada** getiriyor
(`MADDE 54 › (5) Savunma hakkı`, benzerlik 0.717). Ama *"hangi disiplin cezaları
verilebilir"* tipi sorular ceza listesine ulaşamıyor: o parçaların metin ağırlığı
kendi suç listelerinde, soru ise parçanın *başlığıyla* eşleşiyor.

Çözümü (sorgu genişletme / yeniden sıralama) ek model çağrısı gerektiriyor ve bu
donanımda gecikme bütçesine sığmıyor. Ölçüldü, kaydedildi, gizlenmedi —
`eval/retrieval_probe.py` bu tür sorunları tespit etmek için var.

## 🧰 Teknoloji

Foundry Local · Qwen3 (chat, tool-calling) · qwen3-embedding-0.6b · **LangGraph** · **LangChain**
· Streamlit · SQLite · pypdf · numpy · Python

## 📝 Notlar

- **Profil**: varsayılan `fast` (`qwen3-1.7b`); `balanced` ve `quality` `qwen3-4b` kullanır.
  Üçü de aynı embedding modeliyle çalıştığı için profil değiştirince dizin korunur.
- **Alaka eşiği** (`MIN_RELEVANCE = 0.40`): en iyi getirilen parçanın benzerliği bu eşiğin altındaysa
  asistan cevap üretmek yerine *"yeterli bilgi bulunmuyor"* der ve **modele hiç gitmez**.
  Değerlendirme verisinden ayarlandı (alan-dışı benzerlik ~0.26–0.32, gerçek cevaplar ≥0.43).
- **Qwen3 "düşünme" modu** varsayılan olarak kapalı (`DISABLE_THINKING`): grounded Türkçe cevaplar için
  gereksiz muhakemeyi ve token israfını önler.
- **Taranmış PDF'ler**: gömülü yazı katmanı olmayan PDF'ler (ör. `Etik Davranış İlkeleri`) tespit edilip
  açık bir mesajla reddediliyor — sessizce boş indekslenmiyor. Çözüm: OCR ya da metin tabanlı sürüm.
- Asistanın cevapları **bilgilendirme amaçlıdır, resmî bir görüş değildir.**

---

*Tasarım dokümanı: [`docs/superpowers/specs/2026-07-22-disiplin-rag-asistani-design.md`](docs/superpowers/specs/2026-07-22-disiplin-rag-asistani-design.md)*

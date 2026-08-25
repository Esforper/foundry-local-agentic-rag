# Agentic RAG Yeniden Tasarımı — Tasarım Notu

**Tarih:** 2026-08-25
**Durum:** Uygulandı
**Öncesi:** [Faz 1 tasarımı](2026-07-22-disiplin-rag-asistani-design.md) · [Arayüz tasarımı](2026-07-24-streamlit-ui-redesign-design.md)

---

## Neden

Faz 2'de eklenen "multi-agent" katmanı aslında **sabit bir pipeline**'dı:
her soru için Planlayıcı → Getirici → Sentezleyici → Doğrulayıcı çalışıyordu.
Karar veren bir yanı yoktu, araç kullanmıyordu, ve — bu makinede — her soru
155–335 saniye sürüyordu.

Bu notta üç değişikliğin gerekçesi var: **ölçüm**, **parçalama**, **rotalama**.

---

## 1. Ölçüm: neyin pahalı olduğunu bilmiyorduk

İlk profilleme (i5-10300H, CPU-only, `qwen3-4b`):

```
3916 karakter prompt · 600 token bütçe
  toplam 227.8 sn  =  prefill 202.6 sn  +  decode 25.2 sn
```

**Gecikmenin %89'u prefill.** Bu tek sayı optimizasyon önceliklerini tersine çevirdi.
Sezgisel olan "cevabı kısalt" hamlesi neredeyse hiçbir şey kazandırmıyor;
kazanç **modele gönderilen karakter sayısını** düşürmekte.

Prompt boyutuna göre ölçüm:

| Model | 476 kar | 1276 kar | 2476 kar | decode |
|---|---|---|---|---|
| `qwen3-4b` | 19.6 sn | 40.5 sn | ~78 sn | 3.3 tok/sn |
| `qwen3-1.7b` | 9.9 sn | 20.3 sn | 37.5 sn | 5.2 tok/sn |

Prefill yaklaşık lineer: `≈ 6 sn + 0.013 sn/karakter` (1.7b için).

**Kararlar:**

| Karar | Gerekçe |
|---|---|
| `MAX_CONTEXT_CHARS` (sert tavan) | En büyük tek kaldıraç. Bağlam = gecikme. |
| Profiller (`fast` / `quality`) | Model boyutu prefill'i ~2×, decode'u ~1.6× etkiliyor. |
| Doğrulayıcı LLM'den çıkarıldı | Tüm bağlamı ikinci kez göndermek ~40 sn. Sözcüksel kontrol bedava. |
| Ajan başına token bütçesi | Planlayıcı kısa JSON döndürüyor; 600 token bütçesi sadece risk. |
| Alt-sorular arası parça tekilleştirme | Aynı parçayı iki kez göndermek prefill'i iki kez ödemek demek. |
| Streaming | İlk token yine ~30 sn, ama kullanıcı boş ekrana bakmıyor. |

**Kabul edilen sınır:** Planın "~1-3 sn" hedefi CPU-only bir makinede gerçekçi değil.
Bunu gizlemek yerine ölçüp raporluyoruz.

---

## 2. Parçalama: sessiz bir doğruluk hatası

Eski parçalayıcı her 900 karakterde bir kesiyordu. Ürettiği parçalardan biri:

```
r aya kadar uzaklaştırma cezasını gerektiren eylemler şunlardır:
1) Öğrenme ve öğretme hürriyetini engelleyici ... eylemlerde bulunmak,
```

İki ayrı sorun:

1. **Kelime ortasından başlıyor** (`r aya`) — gömme kalitesini düşürür.
2. **Daha ciddisi:** bu maddeler hangi cezaya ait belli değil. `MADDE 54` altında
   `a) Kınama`, `b) bir hafta–bir ay uzaklaştırma`, `c) bir yarıyıl uzaklaştırma`,
   `ç) iki yarıyıl uzaklaştırma` var ve **her birinin kendi numaralı listesi**.
   Başlıksız bir liste getirildiğinde model yanlış cezayı atfedebilir.

Bu bir performans sorunu değil, **doğruluk** sorunu — ve hiçbir prompt iyileştirmesi
düzeltemez, çünkü bilgi parçanın içinde hiç yok.

### Çözüm

`rag/chunking.py`: önce belgenin kendi yapısı çözümleniyor, sonra boyut bütçesine paketleniyor.

```
Seviye 1  belge başlığı (büyük harf kapak satırları)
Seviye 2  BİRİNCİ BÖLÜM / İKİNCİ KISIM
Seviye 3  MADDE n   (önündeki tek satırlık başlık "MADDE 1 (Amaç)" olarak katlanır)
Seviye 4  a) Kınama:  — iki nokta ile biten harfli tanım bendi
```

Her parça başlık yolunu **metninin içinde** taşıyor (yalnızca metadata olarak değil —
böylece başlık gömme aramasına da katılıyor):

```
[MADDE 54 › a) Kınama]
a) Kınama: ... 5) Sınavlarda kopyaya teşebbüs etmek,
```

**Uygulama notları / tuzaklar:**

- Başlık seviyeleri **seyrek** (BÖLÜM'süz bir belgede 1 → 3 atlar). Yol listesindeki
  konum seviyeye eşit değil; ilk sürüm `del path[level-1:]` yaptığı için `c)` bendi
  `a)` bendinin **altına** yerleşti. Düzeltme: `(seviye, etiket)` çiftlerinden bir yığın.
- Kapak sayfası ardışık büyük-harf satırlarından oluşuyor; her biri ayrı bölüm sayılırsa
  gövdesiz minik parçalar üretiyor. Ardışık başlık satırları tek başlıkta birleştiriliyor.
- Gövdesi çok kısa bloklar bir sonrakine katlanıyor; iki **kardeş** birleşince
  etiket olarak ortak ata alınıyor (birinin başlığını almak diğerinin metnini yanlış atfeder).
- Belge adı breadcrumb'dan düşürülüyor — `source_name` zaten atıfta görünüyor ve
  her parçanın ~90 karakterini yiyor.

**Sonuç:** 214 → **294 parça**, **%100'ünde `section` dolu** (eskiden bu sütun hiç doldurulmuyordu).
Davranış `tests/test_chunking.py::test_each_offence_list_carries_its_own_penalty_heading`
ile kilitlendi.

---

## 3. Rotalama: karar vermeyi mimarinin parçası yapmak

CPU çıkarımında **bir ajanı çalıştırmamak** en değerli optimizasyon.
`RouterAgent` soruyu ve getirme sonucunu inceleyip dört rotadan birini seçiyor —
ve bunu **hiç LLM çağırmadan** yapıyor (maliyeti bir gömme çağrısı, ki onu
seçtiği rota zaten yapacaktı; sonuç rotaya devrediliyor, yeniden hesaplanmıyor).

| Rota | Ne zaman | LLM çağrısı |
|---|---|---|
| `reddet` | boş soru, ya da en iyi benzerlik < `MIN_RELEVANCE` | **0** |
| `basit` | tek odaklı soru | 1 |
| `derin` | bileşik soru (karşılaştırma, birden çok soru kelimesi + bağlaç) | 2 |
| `arac` | soru bir maddeye atıf yapıyor (`madde 54`, `54. madde`) | 2–3 |

### Ölçümün düzelttiği bir kural

İlk sürümde "kanıt ≥3 belgeye yayılmışsa derin rota" kuralı vardı. Gerçek veride
*"Sınavda kopya çeken öğrenciye hangi ceza verilir?"* bu kurala takılıp derin rotaya gitti —
**ilk token 60 saniye**. Oysa bu tek bir bilgi talebi ve basit rota zaten üç belgeden de
parça getiriyor. Kural düzeltildi: dağınık kanıt tek başına ayrıştırma sebebi değil,
yalnızca **uzun** bir soruyla birleştiğinde.

Ders: yönlendirici sezgileri de ölçülmeli. `tests/test_agents.py` bu davranışı kilitliyor.

---

## 3b. En sinsi hata: bağlamın kendisi modeli bozuyordu

Uçtan uca ilk denemede cevap şuna dönüştü:

> Sınavda kopya çeken öğrenciye, **kopya çeken öğrencinin sınav notu, kopya çeken
> öğrencinin sınav notu, kopya çeken öğrencinin sınav notu, …**

ve bir başka koşuda düpedüz `e33333333333333…`.

Tehlikeli yanı: döngüdeki her kelime gerçekten getirilen bağlamdan geliyor, yani
**sözcüksel dayanak kontrolü bunu kusursuz dayanaklı sayıyordu.** Akıcı, kaynaklı,
ve tamamen işe yaramaz.

### Yanlış iz: decoding parametreleri

İlk hipotez düşük sıcaklıktı. Aynı soru ve bağlamla, en çok tekrar eden 5-gram sayılarak:

| Ayar | Tekrar | Sonuç |
|---|---|---|
| `temperature=0.1` | 34× | dejenere |
| `+ frequency_penalty=0.4` | — | **cevap boş** |
| `temperature=0.3 + presence_penalty=0.3` | 21× | dejenere |
| `temperature=0.4, top_p=0.9` | 2× | temiz |
| `temperature=0.6, top_p=0.85` | 1× | temiz |
| `temperature=0.7, top_p=0.8` | 34× | dejenere |

Sıcaklık monoton bir kaldıraç değildi, ve 0.4'e geçtikten sonra bile uygulama
çökmeye devam etti. Parametre ekseni tükendi.

> Yan bulgu: `frequency_penalty` bu Foundry Local sürümünde (0.10.2) alanı
> **göndermenin kendisi** üretimi bozuyor — değeri `0.0` olsa bile. Bu yüzden
> `_decoding()` alanı yalnızca sıfırdan farklıysa ekliyor.

### Gerçek sebep: bağlam

Bağlam boyutunu değiştirince tablo netleşti:

| Bağlam | Sıcaklık | Prompt | Süre | Sonuç (2 koşu) |
|---|---|---|---|---|
| 3 parça | 0.4 | 1860 karakter | 140 sn | 2/2 **dejenere** |
| 1 parça | 0.4 | 913 karakter | **37 sn** | 2/2 **temiz** |
| 1 parça | 0.7 | 913 karakter | 57–118 sn | 1/2 |

Getirilen üçüncü parça kılavuzun **ek form şablonlarından** biriydi:

```
İmza :        İmza :
Tarih / Saat :  Tarih / Saat :
Adı Soyadı :   Adı Soyadı :
EK-3 Tanık İfadeye Çağrı **/**/20** Sayı:
```

Yani modelin bağlamında, tekrar eden etiket çiftlerinden oluşan **işlenmiş bir
"tekrar et" örneği** duruyordu. 1.7B'lik bir model buna bakıp aynısını yapmaya
başlıyor. Bu bir decoding sorunu değil, bir **veri kalitesi** sorunuydu.

### Üç katmanlı çözüm

1. **Ingest'te ele** (`chunking.is_boilerplate`): etiket-ağırlıklı ve gövdesi
   boş bloklar, ve yer tutucu (`**/**/20**`) yoğunluğu yüksek metinler dizine
   hiç girmiyor; elenen 16 parçanın tamamı kılavuzun ek form sayfaları.
   Kural iki koşullu: bir *Tanımlar* maddesi de `ANO :` biçimindedir, ama onun
   etiketlerinin ardında gerçek tanımlar vardır — bu yüzden "etiket oranı yüksek"
   tek başına yetmiyor, "etiket dışı metin yok denecek kadar az" da gerekiyor.
2. **Bağlam bütçesini sert bir tavana bağla** (`MAX_CONTEXT_CHARS`) — prefill baskın
   olduğu için modele giden karakter sayısı doğrudan gecikme demek.

   > Bir ara `top_k` 3 → 2'ye de düşürülmüştü, ama bu ölçüm form şablonu hâlâ
   > indeksteyken yapılmıştı. Şablonlar elenince gerekçe kalktı ve k=2 ölçülebilir
   > biçimde recall'u düşürdü: *"hangi disiplin cezaları verilebilir"* sorusu artık
   > MADDE 54'ün ceza listesine ulaşamıyor, asistan cevaplayabileceği bir soruyu
   > reddediyordu. k=3'e geri dönüldü. Ders: bir ayarı, altındaki veri hatası
   > düzelmeden kalibre etmeyin.
3. **Yine de olursa yakala ve onar** — çünkü ilk iki katman riski *azaltıyor*,
   sıfırlamıyor (tablodaki 1 parça / 0.7 satırı). `verifier.degeneracy()` iki
   çöküş biçimini de (ifade döngüsü ve karakter dizisi) tespit ediyor;
   orchestrator cevabı **tek seferlik** ve **tek parça bağlamla** yeniden
   üretiyor. Onarımın kaldıracı kısa bağlam; sıcaklık yalnızca 0.4 → 0.45
   kadar oynatılıyor, çünkü ölçüm daha yükseğinin işleri kötüleştirdiğini
   gösteriyor. İkinci deneme de çökerse ilki korunuyor ve doğrulayıcı
   `ungrounded` diyor — kullanıcı bozuk cevabı yeşil rozetle görmüyor.

Ders: dayanak kontrolü "kelimeler kaynaktan mı geliyor" sorusunu cevaplar,
"cevap işe yarıyor mu" sorusunu değil. İkisi ayrı denetim gerektiriyor.

---

## 3c. Asıl ders: bu model **her şablonu devam ettiriyor**

Yukarıdaki üç düzeltmeden sonra bile canlı değerlendirmede iki soru üst üste bozuldu.
Cevaplara bakınca ortak payda çıktı — üçü de aynı davranışın farklı yüzleri:

| Nerede | Modele verilen | Modelin yazdığı |
|---|---|---|
| Sentezleyici | `### Alt-soru:` başlıkları | `### ALT-SORU:` diye kendi başlıkları |
| Araçlı ajan | Numaralı kural listesi | Kural listesinin kendisi |
| Basit rota | `Soru: … <<< kaynaklar >>>` | Prompt'un tamamı, soru ve kaynaklar dahil |

1.7B'lik bir model talimatı *okumak* yerine, gördüğü yapıyı **devam ettiriyor**.
Her seferinde iskeleti biraz daha "taklit edilmez" yapmaya çalışmak (markdown yerine
`<<<`, sonra başka bir ayıraç…) bu yüzden kaybedilen bir yarış.

### Çözüm: kullanıcı turunda hiç şablon bırakma

| | Önce | Sonra |
|---|---|---|
| **system** | rol + kurallar | rol + kurallar + **kaynak metinler** |
| **user** | `Soru: … / İlgili belge parçaları: <<< … >>>` | **yalnızca sorunun kendisi** |

Modelin gördüğü son şey artık düz bir soru; onun tek doğal devamı bir cevap.
Ayrıca cevap prompt'una iki kural eklendi — ikisi de gözlemlenen bozulmaya karşı:
*"Aynı maddeyi ya da cümleyi birden fazla kez yazma"* ve *"en fazla 5 madde"*.
(Bir cevap, aynı maddeyi yedi kez yazarak `MAX_OUTPUT_TOKENS` sınırına dayanmıştı.)

Bu, prompt yazımını bir üslup meselesi olmaktan çıkarıp **arayüz tasarımı** meselesi
yapıyor: küçük modele ne söylediğinden çok, ne *gösterdiğin* belirleyici.

---

## 4. Araç kullanan ajan

`qwen3` ailesi Foundry Local kataloğunda tool-calling destekliyor. Araçlı rotada
program modele bağlam **vermiyor** — model kendi arıyor:

- `belge_ara(sorgu, adet)` — hibrit arama
- `madde_getir(madde)` — maddeyi numarasıyla getir (aramak yerine)
- `belgeleri_listele()` — kapsamı gör

**Maliyet modeli tasarımı belirledi:** her tur konuşmanın tamamını yeniden gönderiyor,
yani tur sayısı doğrudan gecikme çarpanı. `MAX_TOOL_ROUNDS` bir kalite ayarı değil
**sert bir bütçe** (2); bütçe bitince modele "elindekiyle cevapla" deniyor.
Araç sonuçları `TOOL_RESULT_CHARS` ile kırpılıyor.

### İki tur, iki prompt

İlk sürümde tek bir sistem prompt'u hem araç seçmeyi hem cevap yazmayı anlatıyordu.
Sonuç, canlı testte şu oldu — model **prompt'un kendisini cevap diye yazdı**:

> "Araç sonucu geldikten sonra: - Bilgi yeterliyse cevabı yaz. - Yeterli değilse
> farklı bir sorguyla bir kez daha ara. Cevap kuralların: - YALNIZCA araçlardan…"

Parçalama bölümündeki `###` başlığı taklidiyle aynı sınıf hata: küçük model, verilen
düzeni bir *çıktı şablonu* sanıyor. Ayırdık:

| Tur | Prompt | İş |
|---|---|---|
| Döngü (≤2 tur) | kısa, yalnızca araç seçme | hangi aracı, hangi sorguyla |
| Kapanış | `rag.answer`'ın prompt'u | getirilenlerden cevabı yaz |

Yan faydalar: araç turu artık 200 token bütçesiyle koşuyor (model araç yerine
düzyazı yazmaya kalkarsa tam bir cevap süresi yakmıyor), ve nihai cevap basit
rotayla **aynı** prompt'u kullandığı için dayanak kontrolü de aynı şeye ayarlı.
Ölçülen etki: araçlı rota **176 sn → 90 sn**.

### Üçüncü tuzak: metin olarak yazılan araç çağrısı

Prompt ayrımından sonra bir hata daha çıktı — model araç çağrısını `tool_calls`
alanında değil, **düz metin olarak** üretti:

```json
{"name": "belge_ara", "arguments": {"sorgu": "MADDE 54-(Değişik:..."}}
```

Döngü "araç çağrısı yok" diye okuyup bu ham JSON'u cevap olarak döndürdü.
İki düzeltme:

1. `_tool_call_in_text()` — metne yazılmış çağrıyı tanıyıp çalıştırıyor.
2. **Döngü artık modelin ham mesajını hiçbir zaman cevap olarak döndürmüyor.**
   Cevap her koşulda `_compose()`'dan geliyor; araçlar hiç içerik getirmediyse
   model cevap yazmaya davet bile edilmiyor, doğrudan "yeterli bilgi bulunmuyor"
   deniyor. Araçsız üretilmiş bir metin, tanım gereği dayanaksızdır.

Dayanak kontrolü döngünün **dışında** yapılıyor: modelden "kaynaklara dayan" diye rica
etmek yerine, yazdığı cevap gerçekten getirdiği parçalara karşı denetleniyor.
Araçlar hiç içerik getirmediyse model cevap yazmaya **hiç davet edilmiyor** —
boşluğu doldurması istenmiyor, doğrudan "yeterli bilgi bulunmuyor" deniyor.

---

## 5. Hibrit getirme

Saf dense arama, bu korpusun cevabı belirleyen tam terimlerinde (madde numarası,
*kınama*, *yarıyıl*) zayıf. BM25 tersi: tam terimde keskin, başka sözcüklerle
anlatımda kör. İkisi **RRF** ile birleştiriliyor (skorlar değil sıralamalar
birleştiği için ölçek kalibrasyonu gerekmiyor).

Türkçe sondan eklemeli: *uzaklaştırma / uzaklaştırılan / uzaklaştırılmasına* tek kavram,
üç token. Tam bir kök bulucu yerine token'lar sabit uzunlukta kırpılıyor
(`LEXICAL_STEM_LEN`) — kaba ama BM25'i kullanılabilir kılan tam olarak bu.

Ayrıca: getirme dizini artık **korpus parmak iziyle önbelleklenmiş**. Eskiden her
sorguda 300+ parçanın gömme vektörü JSON'dan yeniden ayrıştırılıyordu.

---

## Yol boyunca düzeltilen diğer hatalar

| Hata | Etki |
|---|---|
| Boş korpusta `np.linalg.norm(..., axis=1)` | Belge yokken her sorgu çöküyordu |
| Başarısız dosya yine de `data/documents/`'a yazılıyordu | Eval her koşuda aynı bozuk dosyayı yeniden deniyordu |
| Tek istekte 90 parça gömme | Uzun belgede tek timeout tüm dosyanın işini çöpe atıyordu |
| Türkçe Windows konsolunda `✓` (cp1254) | CLI, iş bittikten **sonra** rapor satırında çöküyordu |
| Örtüşme kuyruğu parçayı limitin üstüne itiyordu | `CHUNK_SIZE` sözü tutulmuyordu |
| `ensure_documents_ingested` tuple dönüyor, `main` sayı basıyordu | Rapor satırı anlamsızdı |
| Araç yolunda `/no_think` uygulanmıyordu | `<think>` bloğu cevaba sızıyor, token israfı |
| `tool_choice="required"` destekleniyor sanılıyordu | Foundry Local'da hiç araç çağrısı üretmiyor |
| `supports_tools()` tanımlı ama kontrol edilmiyordu | Araçsız modelde sessizce dayanaksız cevap |
| `pandas` import ediliyor ama `requirements.txt`'te yok | Temiz kurulumda Testler sekmesi çöküyordu |

---

## Ölçülen sonuç

- Parçalama: 214 → **294 parça**, section kapsamı **%0 → %100**, form şablonları elendi
- Alan dışı soru: **1.5–1.9 sn**'de reddediliyor, modele hiç gitmiyor
- Basit rota: ilk token ~25–32 sn, tam cevap **41–46 sn** (öncesi 155–335 sn)
- Araçlı rota: model `madde_getir("MADDE 54")` çağırıyor, cevap tamamen dayanaklı
- Birim testleri: 47 → **88**, hepsi modelsiz ve ~7 saniyede

## Bilinen sınır: "hangi cezalar verilebilir" tipi sorular

Fıkra seviyesi eklendikten sonra *"savunma hakkı ve süresi nedir"* sorusu doğru bölümü
**#1 sırada (0.717)** getiriyor. Ama *"Sınavda kopya çeken bir öğrenciye hangi disiplin
cezaları verilebilir?"* hâlâ ceza listesine ulaşamıyor.

Sebep getirme tarafında: cevabı taşıyan parçalar `MADDE 54 › a) Kınama` ve
`› c) bir yarıyıl uzaklaştırma`, ama bu parçaların metin ağırlığı kendi suç listelerinde
(*"1) Yükseköğretim kurumu yetkililerince istenilen bilgileri yanıltmak…"*). "Kopya"
kelimesi içlerinde tek bir satır; gömme vektörü genel disiplin diline kayıyor. Soru ise
"hangi cezalar var" diye soruyor — yani parçanın *başlığıyla* eşleşiyor, gövdesiyle değil.

Bunu çözmenin bilinen yolları — sorgu genişletme (query expansion) ve yeniden sıralama
(rerank) — ikisi de ek model çağrısı demek ve bu donanımda gecikme bütçesine sığmıyor
(bkz. *Yapılmayanlar*). Kayda geçiriliyor, çünkü **ölçülmemiş bir sınır, olmayan bir
sınır gibi görünür.**

## Yapılmayanlar

- `sqlite-vec` vektör indeksi — 294 parçada numpy zaten yeterli, karmaşıklık haklı değil.
- Yeniden sıralama (cross-encoder) — ikinci bir model yüklemek bu makinede karşılanamaz.
- Çok turlu konuşma hafızası — her tur bağlamı büyütür, yani gecikmeyi büyütür.
- SLM → LLM yükseltme (escalation) — bulut gerektirir, çevrimdışı kuralını bozar.

# Video Senaryosu — Kısa Teknik Tanıtım (2:50)

> **Sürüm notu (2026-08-31):** Bu senaryo, `kayit/disiplin-rag-demo.mp4` kaydının
> alındığı **Faz 4** sürümünü anlatır — dört rotalı yönlendirici ve mod seçicili arayüz.
> Faz 5'te mimari tek bir LangGraph grafına, arayüz de tek soru-cevap alanına indi
> ([tasarım notu](superpowers/specs/2026-08-31-langgraph-arac-ajani.md)); yeni bir kayıt
> alınacaksa bu metin önce güncellenmeli.

**Hedef kitle:** LinkedIn / portföy · teknik ama projeye yabancı izleyici
**Ton:** hızlı tempolu, iddiasız, ölçüme dayalı
**Format:** ekran kaydı + seslendirme (yüz kamerası opsiyonel, sadece açılış/kapanış)

**Anlatının omurgası:** *"Yerel bir RAG asistanı yaptım. Sonra ölçtüm — ve iki kez
apaçık görünen açıklama yanlış çıktı."* Bu bir ürün tanıtımı değil, bir hata ayıklama hikâyesi.

---

## ⚠️ Önce oku: kaydın tek gerçek zorluğu

Model bu makinede **CPU'da** çalışıyor. Bir cevap **40–85 saniye** sürüyor.
Videoda bunu gerçek zamanlı göstermek imkânsız. Çözüm — ve bu bir kaçamak değil,
video boyunca **açıkça söylenecek** bir şey:

1. **Soruyu sor, kaydı durdurma.** Cevap akarken ekranı kaydetmeye devam et.
2. **Kurguda hızlandır.** Bekleme kısımlarını 8×–10× hızlandır ve köşeye
   `⏩ 10× hızlandırıldı` yaz. İzleyici aldatılmış hissetmez, aksine dürüst durur.
3. **Streaming senin lehine.** İlk token ~25–40 sn'de geliyor, sonra metin akıyor —
   akan metin hızlandırılmış hâlde bile iyi görünür.
4. **Yönlendirici anı gerçek zamanlı.** Rota kararı **~1.4 sn**. Reddedilen soru
   ise **hiç modele gitmiyor**. Videonun en güçlü canlı anı bu.

**Kayıt öncesi kontrol listesi**
- [ ] `foundry status` → servis Ready, `qwen3-1.7b` + `qwen3-embedding-0.6b` yüklü
- [ ] **`$env:FOUNDRY_BASE_URL` = `foundry status`'ün yazdığı URL + `/v1`.** Bu olmadan
      uygulama kendi servisini kurmaya kalkıyor ve execution provider indirmesine
      takılıyor — ölçüldü: 12 dakika sonra hâlâ %10. Bağlanınca ilk cevap 4.5 sn.
- [ ] Gereksiz uygulamaları kapat (RAM darboğazı gecikmeyi ikiye katlıyor)
- [ ] `python -m pytest` → 104 test yeşil (Testler sekmesinde canlı göstereceksin)
- [ ] Sohbet geçmişi temiz; Belgeler sekmesinde 7 belge, ~294 parça
- [ ] Tarayıcı zoom %110–125, gizli sekme, bildirimler kapalı
- [ ] Ekran 1920×1080, Streamlit geniş (wide) modda

---

## 🎬 Sahne planı

### [0:00 – 0:18] Açılış — problem · CANLI
**Ekran:** Bir yönetmelik PDF'i açık, hızlıca kaydırılıyor. Sonra uygulamanın ana ekranı.

> "Bir üniversitenin disiplin yönetmeliği 30 sayfa. Sekiz ayrı belge var, ve bir sorunun
> cevabı genelde ikisine birden dağılmış durumda.
> Ben de bu belgeleri okuyup **sadece onlara dayanarak** cevap veren bir asistan yaptım.
> Tamamen bilgisayarın kendi üstünde çalışıyor — Microsoft **Foundry Local** ile.
> İnternet yok, bulut yok, veri hiçbir yere gitmiyor."

**Görsel not:** başlıktaki `Yerel & çevrimdışı` rozetine bir saniye zoom.

---

### [0:18 – 0:38] Tez — karar veren bir sistem
**Ekran:** README'deki mimari diyagramı; dört rota sırayla vurgulanır.

> "Ama işin ilginç kısmı şu: bu klasik bir RAG değil.
> Klasik RAG her soruya aynı işlemi uygular. Burada önce bir **yönlendirici ajan**
> soruya bakıyor ve dört stratejiden birini seçiyor: reddet, basit, derin, ya da araç kullan.
> Üstelik bu kararı **hiç model çalıştırmadan** veriyor."

**Görsel not:** son cümlede `0 LLM çağrısı` etiketini ekrana bindir.

---

### [0:38 – 1:05] Canlı demo #1 — yönlendirici · GERÇEK ZAMANLI, KURGU YOK
**Ekran:** Sohbet sekmesi, mod **🤖 Otomatik**. İki soru arka arkaya.

1. `Yemekhanede bugün öğle yemeğinde ne var?` → rota kartı:
   *"En iyi benzerlik 0.29 < eşik 0.40 — alan dışı."*
   Ekranda **7.0 sn** yazıyor; bu ekran kaydı yükü altındaki rakam. Kayıt yokken
   aynı soru **1.3–1.7 sn** (kapanıştaki gecikme grafiğinde u1/u2/u3 satırları).
   Seslendirmede rakam telaffuz etme, "saniyeler içinde" de — ekranda ne yazıyorsa o doğru.
2. `Öğrenciler sınav sırasında hangi kurallara uymak zorundadır?` → rota kartı:
   *"Tek odaklı soru — tek adımda cevaplanabilir."* → 66 sn'de 7 maddelik, `grounded` cevap.

> ⚠️ **Soru değişti, sebebi ölçüm.** Senaryonun ilk hâlinde burada
> `Sınavda kopya çeken öğrenciye hangi ceza verilir?` vardı. Bu soru bu korpusun
> bilinen getirme boşluğuna denk geliyor: ceza listesi getirilemiyor ve model
> kendi prompt iskeletini (`KAYNAK METİNLER: … **CEVAP:**`) ekrana kusuyor.
> 117 sn sürüp `ungrounded` çıkıyor. Kamerada gösterilecek soru değil.

> "Alan dışı soru modele **hiç gitmiyor**. Benzerlik eşiğin altında kalınca sistem
> daha en baştan reddediyor — saniyeler içinde, ve bir dakikadan fazla kazandırıyor.
> İkinci soru odaklı, o yüzden basit rota seçildi."

**Görsel not:** rota kartındaki *sebep* satırının altını çiz. Şeffaflık burada satılıyor.

---

### [1:05 – 1:32] Parçalama hatası — yanlış cezayı söyleten şey
**Ekran:** Belgeler → "Öğrenci Disiplin Soruşturması Kılavuzu" → *"nasıl parçalandı?"* aç.
Yan yana: eski parça (hazır ekran görüntüsü) vs yeni breadcrumb'lı liste.

> "İlk sürüm metni her 900 karakterde bir kesiyordu. Bir yönetmelikte bu,
> **maddenin başlığını** kaybettiriyor.
>
> Şuna bakın — ortaya çıkan parça: *'…cezasını gerektiren eylemler şunlardır: bir…'*
> Bu maddeler **kınama** cezasına mı ait, **uzaklaştırma**ya mı? Belli değil.
> Model ikisini karıştırıp yanlış cezayı söyleyebilir.
>
> Yeni parçalayıcı önce belgenin kendi yapısını çözüyor — bölüm, madde, bentler —
> ve her parçaya ait olduğu **madde yolunu** yazıyor."

**Görsel not:** `[MADDE 54 › a) Kınama]` ve `[MADDE 54 › c) … bir yarıyıl uzaklaştırma]`
etiketlerini büyüt. Eski taraf kırmızı, yeni taraf yeşil çerçeve.

---

### [1:32 – 2:00] Canlı demo #2 — araç kullanan ajan · ⏩ hızlandır
**Ekran:** Sohbet → `Madde 54'e göre kınama cezası hangi eylemleri kapsar?`
Akış: rota kartı → adım göstergesi `Araç Seç → Gözlemle → Cevapla` →
"Ajanın yaptığı araç çağrıları" panelini aç → kaynaklarda madde yolu.

> "Üçüncü strateji araçlı mod. Burada modele bağlamı ben vermiyorum — model kendi arıyor.
> Soruda bir madde numarası geçtiğini görüyor ve `madde_getir` aracını çağırıyor:
> arama yapmak yerine maddeyi doğrudan numarasıyla çekiyor.
> Sonra tam metni okuyup cevabı yazıyor."

**Görsel not:** araç çağrıları panelini açtığın an ⏩ etiketini kaldır (o kısım gerçek zamanlı).
`madde_getir(madde='MADDE 54')` satırının altını çiz.

---

### [2:00 – 2:35] Ölçüm — iki kez yanıldığım yer ⭐ videonun kalbi
**Ekran:** Testler sekmesi → birim testleri (88 yeşil) → gecikme grafiği.
Sonra Belgeler sekmesinde bir form şablonu parçası (hazır ekran görüntüsü).

> "Ve ölçüm. Burada iki kez, apaçık görünen açıklama yanlış çıktı.
>
> **Birincisi:** yavaşlığın modelin cevap yazmasından geldiğini sanıyordum.
> Ölçtüm — gecikmenin **yüzde seksen dokuzu prompt'u okumak**tı. Yani cevabı kısaltmak
> hiçbir şey kazandırmıyor; kazanç bağlamı küçültmekte.
>
> **İkincisi daha ilginç.** Bir noktada cevap kendini tekrarlamaya başladı:
> *'kopya çeken öğrencinin sınav notu, kopya çeken öğrencinin sınav notu…'*
> Sıcaklık ayarlarıyla oynadım, düzelmedi. Sebep modelde değildi — **belgelerdeydi**.
> Kılavuzun ek sayfalarında boş formlar var: *'İmza : İmza : Tarih : Tarih :'*.
> Bunları da indekslemişim. Yani modelin bağlamında, tekrar eden etiket çiftlerinden
> oluşan hazır bir *'tekrar et'* örneği duruyordu — ve model onu taklit ediyordu.
>
> Formları eleyip bağlamı küçültünce hem düzeldi hem hızlandı: aynı soru
> **140 saniyede bozuk** cevap yerine **37 saniyede** düzgün cevap veriyor.
> Yine de garanti değil — o yüzden asistan kendi cevabını denetliyor: bozulma
> tespit ederse fark edip yeniden üretiyor."

**Görsel not:** `%89 prefill` yazısını grafiğe bindir. Sonra form şablonunu göster ve
`140 sn ❌ → 37 sn ✅` karşılaştırmasını büyük yaz.

---

### [2:35 – 2:50] Kapanış · CANLI
**Ekran:** README'nin başı / GitHub repo.

> "Özetle: yerel çalışan, kaynak gösteren, ve **ne zaman cevap vermemesi gerektiğini bilen**
> bir asistan. Ama benim asıl öğrendiğim şu oldu — bir RAG sisteminde en pahalı hatalar
> modelde değil, **verinin içinde** duruyor.
> Kod, testler ve ölçüm raporları repoda. İzlediğiniz için teşekkürler."

---

## 🎙️ Seslendirme metni (kesintisiz — okumak için)

> Bir üniversitenin disiplin yönetmeliği 30 sayfa. Sekiz ayrı belge var, ve bir sorunun cevabı genelde ikisine birden dağılmış durumda. Ben de bu belgeleri okuyup sadece onlara dayanarak cevap veren bir asistan yaptım. Tamamen bilgisayarın kendi üstünde çalışıyor — Microsoft Foundry Local ile. İnternet yok, bulut yok, veri hiçbir yere gitmiyor.
>
> Ama işin ilginç kısmı şu: bu klasik bir RAG değil. Klasik RAG her soruya aynı işlemi uygular. Burada önce bir yönlendirici ajan soruya bakıyor ve dört stratejiden birini seçiyor: reddet, basit, derin, ya da araç kullan. Üstelik bu kararı hiç model çalıştırmadan veriyor.
>
> Bakın — alan dışı soru modele hiç gitmiyor. Benzerlik eşiğin altında kalınca sistem daha en baştan reddediyor. Saniyeler içinde, ve bir dakikadan fazla kazandırıyor. İkinci soru odaklı, o yüzden basit rota seçildi.
>
> İlk sürüm metni her 900 karakterde bir kesiyordu. Bir yönetmelikte bu, maddenin başlığını kaybettiriyor. Şuna bakın: "cezasını gerektiren eylemler şunlardır, bir…" Bu maddeler kınama cezasına mı ait, uzaklaştırmaya mı? Belli değil. Model ikisini karıştırıp yanlış cezayı söyleyebilir. Yeni parçalayıcı önce belgenin kendi yapısını çözüyor — bölüm, madde, bentler — ve her parçaya ait olduğu madde yolunu yazıyor.
>
> Üçüncü strateji araçlı mod. Burada modele bağlamı ben vermiyorum, model kendi arıyor. Soruda bir madde numarası geçtiğini görüyor ve madde_getir aracını çağırıyor: arama yapmak yerine maddeyi doğrudan numarasıyla çekiyor. Sonra tam metni okuyup cevabı yazıyor.
>
> Ve ölçüm. Burada iki kez, apaçık görünen açıklama yanlış çıktı. Birincisi: yavaşlığın modelin cevap yazmasından geldiğini sanıyordum. Ölçtüm — gecikmenin yüzde seksen dokuzu prompt'u okumaktı. Yani cevabı kısaltmak hiçbir şey kazandırmıyor; kazanç bağlamı küçültmekte.
>
> İkincisi daha ilginç. Bir noktada cevap kendini tekrarlamaya başladı: "kopya çeken öğrencinin sınav notu, kopya çeken öğrencinin sınav notu…" Sıcaklık ayarlarıyla oynadım, düzelmedi. Sebep modelde değildi, belgelerdeydi. Kılavuzun ek sayfalarında boş formlar var: "İmza, İmza, Tarih, Tarih". Bunları da indekslemişim. Yani modelin bağlamında, tekrar eden etiket çiftlerinden oluşan hazır bir "tekrar et" örneği duruyordu — ve model onu taklit ediyordu. Formları eleyip bağlamı küçültünce hem düzeldi hem hızlandı: aynı soru yüz kırk saniyede bozuk cevap yerine otuz yedi saniyede düzgün cevap veriyor. Yine de garanti değil, o yüzden asistan kendi cevabını denetliyor: bozulma tespit ederse fark edip yeniden üretiyor.
>
> Özetle: yerel çalışan, kaynak gösteren, ve ne zaman cevap vermemesi gerektiğini bilen bir asistan. Ama benim asıl öğrendiğim şu oldu — bir RAG sisteminde en pahalı hatalar modelde değil, verinin içinde duruyor. Kod, testler ve ölçüm raporları repoda. İzlediğiniz için teşekkürler.

*(~480 kelime · normal tempoda ≈ 2 dk 55 sn)*

---

## 📋 Kurgu notları

| Zaman | Kesme / efekt |
|---|---|
| 0:18 | Mimari diyagramına geçiş — dört rotayı sırayla vurgula |
| 0:35 | `0 LLM çağrısı` etiketini bindir |
| 0:52 | Reddedilen soruda rota kartına zoom, sebep satırını sarı ile çiz |
| 1:12 | Eski/yeni parçalama yan yana (split screen). Eski kırmızı, yeni yeşil |
| 1:50 | `madde_getir(madde='MADDE 54')` satırının altını çiz |
| 2:08 | Gecikme grafiği: `%89 prefill` yazısını bindir |
| 2:20 | Form şablonu ekran görüntüsü — `İmza : İmza : Tarih : Tarih :` satırlarını kırmızıya boya |
| 2:30 | `140 sn ❌ → 37 sn ✅` karşılaştırmasını büyük yaz |

**Altyazı:** mutlaka ekle (LinkedIn videolarının çoğu sessiz izleniyor).
**Kapak karesi:** rota kartı + `[MADDE 54 › a) Kınama]` etiketi görünen bir kare.

---

## 📊 Kayıt öncesi ölçüm — hangi soru kamerada gösterilebilir

Videodaki sorular tahminle değil, gerçek modele karşı prova koşusuyla seçildi
(`RAG_PROFILE=fast`, qwen3-1.7b, çalışan servise bağlı):

| Soru | Rota | Süre | Doğrulayıcı | Kamerada? |
|---|---|---|---|---|
| Yemekhanede bugün öğle yemeğinde ne var? | `reddet` | **1.7 sn** | — | ✅ videonun en güçlü canlı anı |
| Öğrenciler sınav sırasında hangi kurallara uymak zorundadır? | `basit` | 66 sn | `grounded` | ✅ 7 maddelik temiz cevap |
| Madde 54'e göre kınama cezası hangi eylemleri kapsar? | `arac` | 209 sn | `grounded` | ✅ `madde_getir` çağrısı + `MADDE 54 › a) Kınama` |
| ~~Sınavda kopya çeken öğrenciye hangi ceza verilir?~~ | `basit` | 117 sn | `ungrounded` | ❌ prompt iskeletini kusuyor |

Son satır bu korpusun bilinen sınırı: ceza listesi getirilemiyor (README'de
"bilinen sınırlar"). Onarım tetikleniyor, tek parçalık bağlamdan üretilen cevap
da düzgün çıkmıyor.

---

## 🎥 Kaydı yeniden üretmek

Ekran kaydı elle değil betikle alındı — bir cevap dakikalar sürdüğü için bir
çekim birkaç dakika ve tek hata her şeyi tekrarlatıyor:

```powershell
$env:FOUNDRY_BASE_URL = "http://127.0.0.1:55544/v1"
streamlit run app.py --server.port 8501 --server.headless true    # ayrı terminal

python tools/record_demo.py   --out kayit/take1      # 1920x1080 webm + manifest.json
python tools/assemble_demo.py --take kayit/take1     # mp4 + cue_sheet.md
```

`record_demo.py` sahne sınırlarını `manifest.json`'a damgalıyor; `assemble_demo.py`
bekleme sahnelerini 8× hızlandırıp köşeye `8x hizlandirildi` etiketi basıyor ve
seslendirmeyi hizalamak için `cue_sheet.md` üretiyor.

---

## 🔁 Yedek plan — demo çökerse

- Foundry servisi yanıt vermezse: `foundry model load qwen3-1.7b` ve uygulamayı yeniden başlat.
- Cevap çok uzarsa: soruyu **⚡ Basit** modda sor (tek çağrı, en hızlı rota).
- Cevap bozuk üretilirse: bu artık **beklenen ve ele alınan** bir durum — asistan kendisi
  fark edip yeniden üretiyor ve arayüzde `🔁 yeniden üretildi` rozeti çıkıyor.
  Bunu gizleme, tam tersine göster: hikâyenin bir parçası.
- Hiç canlı demo yapamazsan: Testler sekmesindeki kayıtlı değerlendirme sonuçları
  (`eval/results.json`) aynı hikâyeyi anlatır — gerçek cevaplar, gerçek süreler, rota dağılımı.

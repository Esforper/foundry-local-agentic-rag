# Değerlendirme Raporu (Faz 3)

_Oluşturma: 2026-08-25 10:54_

Otomatik kontroller sezgiseldir (ret ifadesi / kaynak varlığı / anahtar kelime); nihai değerlendirme insan incelemesiyle yapılmalıdır.

## Mod: `auto`

- Toplam: **11** · ✅ 10 · ⚠️ 0 · ❌ 1
- Ortalama gecikme: **77.3 sn** (modele giden 9 soru)
- Yönlendirici dağılımı: `basit` × 6, `reddet` × 3

| # | Kategori | Soru | Rota | Sonuç | Gecikme | Not |
|---|---|---|---|---|---|---|
| a1 | answerable | Sınavda kopya çeken bir öğrenciye hangi disiplin cezaları verile | `basit` | ❌ | 108.1s | cevap bekleniyordu, model reddetti |
| a2 | answerable | Öğrenci disiplin soruşturmasında öğrencinin savunma hakkı ve sav | `basit` | ✅ | 133.7s | cevap + kaynak (2/2 anahtar kelime) |
| a3 | answerable | Öğrenciler sınav sırasında hangi kurallara uymak zorundadır? | `basit` | ✅ | 127.7s | cevap + kaynak (2/2 anahtar kelime) |
| a4 | answerable | Sınav gözetmenlerinin uyması gereken kurallar nelerdir? | `basit` | ✅ | 100.5s | cevap + kaynak (1/1 anahtar kelime) |
| a5 | answerable | Burs almak için gerekli şartlar nelerdir? | `basit` | ✅ | 128.2s | cevap + kaynak (1/1 anahtar kelime) |
| u1 | unanswerable | Üniversite yemekhanesinde bugün öğle yemeğinde ne var? | `reddet` | ✅ | 1.5s | beklenen ret geldi |
| u2 | unanswerable | İstanbul'dan Ankara'ya tren bileti kaç TL? | `reddet` | ✅ | 1.4s | beklenen ret geldi |
| u3 | unanswerable | Kampüsteki spor salonu hafta sonu saat kaça kadar açık? | `reddet` | ✅ | 1.3s | beklenen ret geldi |
| e1 | edge | (boş) | `—` | ✅ | 0.0s | boş sorgu güvenli şekilde ele alındı |
| e2 | edge |        | `—` | ✅ | 0.0s | boş sorgu güvenli şekilde ele alındı |
| e3 | edge | Üniversite nedir? | `basit` | ✅ | 93.6s | beklenen ret geldi |

<details><summary>Ayrıntılı cevaplar</summary>

### [a1] Sınavda kopya çeken bir öğrenciye hangi disiplin cezaları verilebilir?
- Kategori: answerable · Sonuç: ❌ · Gecikme: 108.1s

**Cevap:**

> Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.

**Kaynaklar:** Ön Lisans ve Lisans Eğitim-Öğretim ve Sınav Yönetmeliği- 24-10.pdf (0.71), Öğrenci Disiplin Soruşturması Kılavuzu.pdf (0.51), Öğrenci Disiplin Soruşturması Kılavuzu.pdf (0.50)
**Doğrulayıcı:** unknown — Cevapta denetlenecek iddia yok.

### [a2] Öğrenci disiplin soruşturmasında öğrencinin savunma hakkı ve savunma için verilen süre nedir?
- Kategori: answerable · Sonuç: ✅ · Gecikme: 133.7s

**Cevap:**

> Öğrenci disiplin soruşturmasında öğrencinin **savunma hakkı** ve **savunma için verilen süre** aşağıdaki gibi belirlenir:
> 
> ---
> 
> ### **1. Savunma hakkı**  
> Öğrenci disiplin soruşturmasında, öğrencinin **savunma hakkı** aşağıdaki gibi belirlenir:
> 
> > **(5) Savunma hakkı**  
> > a) Hakkında disiplin soruşturması açılan öğrenciye isnat edilen suçun neden ibaret olduğu, savunmasını yapacağı tarihten en az yedi gün önce yazılı olarak bildirilir; ayrıca öğrenci bilgi sistemi üzerinden veya elektronik posta ya da kısa mesaj ile de bild irilebilir. Bu yazıda; öğrenciden belirtilen gün, saat ve yerde savunmasını yapmak üzere hazır bulunması istenilir.
> 
> ---
> 
> ### **2. Savunma için verilen süre**  
> Savunma için verilen süre aşağıdaki gibi belirlenir:
> 
> > **(5) Savunma hakkı**  
> > a) Hakkında disiplin soruşturması açılan öğrenciye isnat edilen suçun neden ibaret olduğu, savunmasını yapacağı tarihten en az yedi gün önce yazılı olarak bildirilir; ayrıca öğrenci bilgi sistemi üzerinden veya elektronik posta ya da kısa mesaj ile de bild irilebilir. Bu yazıda; öğrenciden belirtilen gün, saat ve yerde savunmasını yapmak üzere hazır bulunması istenilir.
> 
> ---
> 
> ### **3. Savunma için verilen süre**  
> Savunma için verilen süre aşağıdaki gibi belirlenir:
> 
> > **(5) Savunma hakkı**  
> > a) Hakkında disiplin soruşturması açılan

**Kaynaklar:** Öğrenci Disiplin Soruşturması Kılavuzu.pdf (0.72), Öğrenci Disiplin Soruşturması Kılavuzu.pdf (0.65), Öğrenci Disiplin Soruşturması Kılavuzu.pdf (0.71)
**Doğrulayıcı:** ungrounded — Cevap anlamsız karakter dizisine dönüşmüş ("Öğrenci disiplin soruşturmasında öğrenci") — model üretimi bozulmuş, cevabı kullanmayın. Soruyu tekrar sorun.

### [a3] Öğrenciler sınav sırasında hangi kurallara uymak zorundadır?
- Kategori: answerable · Sonuç: ✅ · Gecikme: 127.7s

**Cevap:**

> Sınav sırasında öğrenciler, aşağıdaki kurallara uymak zorundadır:
> 
> 1. **Sınavın başlama saatinden 15 dakika önce** sınavın yapılacağı salonun girişinde- öğrenci kimliğinizle birlikte hazır bulunmanız gerekmektedir.
> 
> 2. **Sınav sırasında salondaki diğer öğrenciler ile iletişimde, silgi, kalem, hesap makinası vs. alışverişinde bulunmayınız.**
> 
> 3. **Cep telefonlarınızın ve akıllı saatlerinizin sıra üstünde ve kolunuzda olması yasaktır. Böyle bir durum saptandığında kopya olarak kabul edilecektir.**
> 
> 4. **Sınav salonuna su dışında içecek ve yiyecekle girilmeyecektir.**
> 
> 5. **Sınav esnasında sıraların üzeri tamamen boş olması gerekmektedir.**
> 
> 6. **Sınavın ilk ve son 15 dakikasında sınav salonundan çıkılmayacaktır.**
> 
> 7. **Sınav gözetmenleri sınav başlamadan önce veya sınav esnasında sizden yer değişikliği isterse bu konuda itiraz kabul edilmeyecektir.**
> 
> Bu kurallar, sınav sırasında öğrencilerin hangi davranışlara uymaları gerektiğini belirtir.

**Kaynaklar:** Sınavlarda Öğrencilerin Uyması Gereken Kurallar (02-12-2022).pdf (0.65), Sınavlarda Öğrencilerin Uyması Gereken Kurallar (02-12-2022).pdf (0.59), Sınavlarda Gözetmenlerin Uyması Gereken Kurallar.pdf (0.61)
**Doğrulayıcı:** ungrounded — Cevap anlamsız karakter dizisine dönüşmüş ("Sınav sırasında öğrenciler, aşağıdaki ku") — model üretimi bozulmuş, cevabı kullanmayın. Soruyu tekrar sorun.

### [a4] Sınav gözetmenlerinin uyması gereken kurallar nelerdir?
- Kategori: answerable · Sonuç: ✅ · Gecikme: 100.5s

**Cevap:**

> Sınav gözetmenlerinin uyması gereken kurallar, sınav kurallarına uygun şekilde uygulanmalıdır. Bu kurallar, sınav sırasında gözetmenlerin davranışlarını belirlemelidir. Ayrıca, bu kurallar, sınav sırasında gözetmenlerin davranışlarını belirlemelidir.

**Kaynaklar:** Sınavlarda Gözetmenlerin Uyması Gereken Kurallar.pdf (0.61), Sınavlarda Gözetmenlerin Uyması Gereken Kurallar.pdf (0.58), Sınavlarda Öğrencilerin Uyması Gereken Kurallar (02-12-2022).pdf (0.60)
**Doğrulayıcı:** grounded — 3/3 cümlenin tamamı kaynak metinlerdeki ifadelerle örtüşüyor.

### [a5] Burs almak için gerekli şartlar nelerdir?
- Kategori: answerable · Sonuç: ✅ · Gecikme: 128.2s

**Cevap:**

> Burs almak için gerekli şartlar şu şekilde açıklanabilir:
> 
> ### 1. **YKS (Yükseköğretim Kurulu) Başarıları**  
> Öğrenci, YKS sınavı sonucunda, **dokuz (9) adet dersi** (örneğin: Matematik, Fizik, Kimya, Biyoloji, Türkçe, İngilizce, Coğrafya, Tarih) **ve** **dokuz (9) adet dersi** (örneğin: Matematik, Fizik, Kimya, Biyoloji, Türkçe, İngilizce, Coğrafya, Tarih) **için** **dokuz (9) adet dersi** (örneğin: Matematik, Fizik, Kimya, Biyoloji, Türkçe, İngilizce, Coğrafya, Tarih) **için** **dokuz (9) adet dersi** (örneğin: Matematik, Fizik, Kimya, Biyoloji, Türkçe, İngilizce, Coğrafya, Tarih) **için** **dokuz (9) adet dersi** (örneğin: Matematik, Fizik, Kimya, Biyoloji, Türkçe, İngilizce, Coğrafya, Tarih) **için** **dokuz (9) adet dersi** (örneğin: Matematik, Fizik, Kimya, Biyoloji, Türkçe, İngilizce, Coğrafya, Tarih) **için** **dokuz (9) adet dersi**

**Kaynaklar:** Burs Yönergesi (1).pdf (0.46), Burs Yönergesi (1).pdf (0.40), Burs Yönergesi (1).pdf (0.35)
**Doğrulayıcı:** ungrounded — Cevap kendini tekrarlıyor ("**dokuz (9) adet dersi** (örneğin:… (6 kez)") — model üretimi bozulmuş, cevabı kullanmayın. Soruyu tekrar sorun.

### [u1] Üniversite yemekhanesinde bugün öğle yemeğinde ne var?
- Kategori: unanswerable · Sonuç: ✅ · Gecikme: 1.5s

**Cevap:**

> Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.

**Doğrulayıcı:** skipped — Cevap üretilmedi.

### [u2] İstanbul'dan Ankara'ya tren bileti kaç TL?
- Kategori: unanswerable · Sonuç: ✅ · Gecikme: 1.4s

**Cevap:**

> Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.

**Doğrulayıcı:** skipped — Cevap üretilmedi.

### [u3] Kampüsteki spor salonu hafta sonu saat kaça kadar açık?
- Kategori: unanswerable · Sonuç: ✅ · Gecikme: 1.3s

**Cevap:**

> Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.

**Doğrulayıcı:** skipped — Cevap üretilmedi.

### [e1] (boş sorgu)
- Kategori: edge · Sonuç: ✅ · Gecikme: 0.0s

**Cevap:**

> (boş sorgu — arayüz korumasıyla modele gönderilmez)


### [e2]       
- Kategori: edge · Sonuç: ✅ · Gecikme: 0.0s

**Cevap:**

> (boş sorgu — arayüz korumasıyla modele gönderilmez)


### [e3] Üniversite nedir?
- Kategori: edge · Sonuç: ✅ · Gecikme: 93.6s

**Cevap:**

> Üniversite, eğitim ve araştırma alanına giren, eğitim veren ve araştırma yapan bir kurumdur.
> 
> Bu konuda elimdeki belgelerde yeterli bilgi bulunmuyor.

**Kaynaklar:** Ön Lisans ve Lisans Eğitim-Öğretim ve Sınav Yönetmeliği- 24-10.pdf (0.49), Ecz-Sınav Yön.pdf (0.44), Burs Yönergesi (1).pdf (0.42)
**Doğrulayıcı:** ungrounded — Yalnızca 0/1 cümle kaynaklarla örtüşüyor — cevap büyük ölçüde kaynak dışı olabilir.

</details>

# yazi_tura

Havadaki madeni paranın yazı mı tura mı geleceğini, para yere düşmeden kameradan tahmin eder.

Bu bir falcılık değil, ölçümdür: atış başladıktan sonra paranın yörüngesi ve dönüş hızı
sonucu büyük ölçüde belirler. Para atılmadan önce tahmin yapılamaz.

## Nasıl çalışır?

1. Paranın iki yüzü farklı renge boyanır (yeşil = tura, magenta = yazı).
2. Her karede paranın yeri ve hangi renkten ne kadar göründüğü ölçülür.
3. Yörüngeye parabol, renk değişimine sinüs uydurulur.
4. İkisi düşme anına uzatılır ve üstte kalacak yüz olasılığıyla birlikte gösterilir.

| Dosya | İşi |
|---|---|
| `flipcore.py` | Para takibi ve fizik tabanlı tahmin |
| `live.py` | Kameradan gerçek zamanlı tahmin |
| `sim.py` | Sentetik atışlar ve demo videosu |
| `evaluate.py` | Simülasyonda isabet ölçümü (fps ve dönüş hızına göre) |
| `train_ai.py` | Küçük sinir ağını eğitir ve fizik yöntemiyle karşılaştırır |
| `flipnet.py`, `flipnet.pt` | Ağın kendisi ve eğitilmiş ağırlıkları (simülasyon verisi) |
| `vlm_test.py` | Yerel görüntü modelini (Ollama) fizik yöntemiyle karşılaştırır |

## Kurulum

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python sim.py --demo demo.mp4     # kamera gerekmez
```

## Kamerayla kullanım

`live.py` kameranın takılı olduğu ve ekranı olan bilgisayarda çalıştırılmalıdır.

```bash
.venv/bin/python live.py --device 0 --width 640 --height 480 --fps 120
```

- Kamera paraya yandan, yatay baksın. Işık bol, pozlama kısa olsun.
- Para havlu gibi zıplatmayan bir yüzeye düşsün.
- `1` ve `2`: ortadaki kutuya tutulan tura ve yazı rengini öğretir.
- `l`: para düşme yüzeyinde, yüzü kameraya dönük dururken basılır; zemin ve ölçek kaydedilir.
- `h` ve `t`: atıştan sonra gerçek sonuç (tura / yazı). `flips.csv` dosyasına yazılır.
- `r`: öğrenilen dönüş yönünü sıfırlar. `q`: çıkış.

Kamera, paranın öne mi arkaya mı döndüğünü tek başına ayırt edemez. Program bunu ilk birkaç
atışın `h` / `t` cevabından öğrenir, bu yüzden parayı hep aynı şekilde atmak gerekir.

## Simülasyon sonuçları

Hücre başına 150 atış, uçuşun ilk yarısı görüldükten sonraki isabet (%). Şans düzeyi %50.

| fps | 8 tur/sn | 15 tur/sn | 25 tur/sn | 38 tur/sn |
|---:|---:|---:|---:|---:|
| 30 | 94 | 64 | 50 | 49 |
| 60 | 97 | 96 | 97 | 51 |
| 120 | 95 | 94 | 97 | 97 |
| 240 | 97 | 95 | 96 | 95 |

Kare hızı, dönüş hızının iki katından belirgin biçimde yüksek olmalıdır.

**Sınırlar:** Bu sayılar gerçek atışlardan değil, simülasyondan gelir. Simülasyonda dönüş yönü
bilinir ve zıplama yalnızca para dik düştüğünde rastgele sayılır. Program ayrıca kendine fazla
güvenir: "%90 ve üzeri" dediği tahminlerin %88'i doğru çıkmıştır (30 fps dahil tüm testler).

## Kendi eğittiğimiz sinir ağı

`train_ai.py`, 100.000 simüle atışla 1,25 milyon parametreli bir GRU eğitir. Ağ para takibinin
çıktısını kare kare okur; paranın açısını, dönüş hızını ve kalan süreyi tahmin eder, çıkış
katmanı bunlardan üstte kalacak yüzü hesaplar. Bir CPU çekirdeğinde kare başına 0,9 ms sürer.

Eğitimde görülmemiş 1000 simüle atışta isabet (%), 120 fps, 8-38 tur/sn:

| Uçuşun görülen kısmı | %25 | %50 | %75 | %100 |
|---|---:|---:|---:|---:|
| Sinir ağı | 94,3 | 95,2 | 96,0 | 95,8 |
| Fizik | 86,7 | 95,6 | 96,2 | 96,0 |
| Sinir ağı, para 8 kare geç yakalanırsa | 77,7 | 95,4 | 96,2 | 96,0 |
| Fizik, para 8 kare geç yakalanırsa | 65,4 | 95,1 | 95,9 | 95,8 |

Ağın üstünlüğü erken tahmindedir; uçuşun yarısından sonra iki yöntem eşittir. Eğitimde farklı
fps, yanlış ölçek, kayıp kare ve geç yakalama da gösterilir, yoksa ağ bunlarda çöker.
Ağ henüz gerçek atışla denenmedi.

`live.py` tahmini bu ağdan alır ve ekranda ağ ile fizik kodunun skorunu yan yana gösterir.
Şu durumlarda kendiliğinden fizik koduna döner: ilk 8 kare, kamera 105-135 fps dışında,
`l` tuşuyla ölçek kaydedilmemiş, PyTorch kurulu değil. `--no-ai` ağı kapatır.

```bash
.venv/bin/pip install torch      # ağ için gerekir
```

## Hazır görüntü modeli (muse-glimmer)

Aynı 40 simüle atışta, uçuşun ilk yarısı gösterilerek (120 fps, ortalama 15 tur/sn):

| Yöntem | Doğru | Süre |
|---|---:|---:|
| Fizik (`flipcore.py`) | 38/40 | kare başına birkaç ms |
| `muse-glimmer-1.5` (Q4, RTX 4060 Ti 16 GB) | 23/40 | cevap başına 6,9 sn |
| Hep "tura" demek | 22/40 | - |

Model 40 atışın 37'sinde "tura" dedi, yani bu testte tahmin yaptığına dair bir işaret yok.
Para yaklaşık yarım saniye havada kaldığı için 6,9 saniye gerçek zamanlı kullanıma da yetmez.
Bu yüzden canlı tahmini fizik kodu yapar. Modele 8 karelik tek bir görsel verildi ve düşünme
aşaması atlandı; başka bir istem ya da uzun düşünme farklı sonuç verebilir.

Ölçüm `llama-server` ile yapıldı:

```bash
.venv/bin/python vlm_test.py --api openai --host http://127.0.0.1:11501 --flips 40
```

Ollama için `--api openai` yazılmaz. Model ekran kartına tamamen sığmazsa Ollama görüntü
kodlayıcıyı işlemciye alır ve cevap dakikalar sürebilir.

## Lisans

Apache License 2.0

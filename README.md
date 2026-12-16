# makemore

makemore, her satırın tek bir eğitim örneği olarak kabul edildiği bir metin dosyasını girdi olarak alır ve buna benzer daha fazla örnek üretir. Arka planda, bigramlardan Transformer'a (tam olarak GPT'de görüldüğü gibi) kadar geniş bir model yelpazesi sunan otoregresif, karakter düzeyinde bir dil modelidir. Örneğin, ona bir isim veritabanı verebiliriz; makemore, kulağa isim gibi gelen ancak mevcut isimler arasında yer almayan harika bebek ismi fikirleri üretecektir. Ya da bir şirket isimleri veritabanı verirsek yeni şirket ismi fikirleri üretebiliriz. Veya geçerli Scrabble kelimelerini verip İngilizce benzeri kelimeler türetebiliriz.

Bu projenin amacı milyarlarca anahtar ve ayara sahip hantal bir kütüphane olmak değildir. Kolayca kurcalanabilir tek bir dosyadan oluşur ve çoğunlukla eğitim amaçlıdır. Tek gereksinim [PyTorch](https://pytorch.org)'tur.

Mevcut uygulama birkaç temel makaleyi takip etmektedir:

- Bigram (bir karakter, sayımlardan oluşan bir arama tablosu ile bir sonraki karakteri tahmin eder)
- MLP, [Bengio et al. 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) çalışmasını takip eder
- CNN, [DeepMind WaveNet 2016](https://arxiv.org/abs/1609.03499) çalışmasını takip eder (geliştirme aşamasında...)
- RNN, [Mikolov et al. 2010](https://www.fit.vutbr.cz/research/groups/speech/publi/2010/mikolov_interspeech2010_IS100722.pdf) çalışmasını takip eder
- LSTM, [Graves et al. 2014](https://arxiv.org/abs/1308.0850) çalışmasını takip eder
- GRU, [Kyunghyun Cho et al. 2014](https://arxiv.org/abs/1409.1259) çalışmasını takip eder
- Transformer, [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762) çalışmasını takip eder

### Kullanım

Örnek olarak dahil edilen `names.txt` veri seti, [ssa.gov](https://www.ssa.gov/oact/babynames/) üzerinden 2018 yılı için alınan en yaygın 32 bin ismi içerir. Şu şekilde görünür:

```
emma
olivia
ava
isabella
sophia
charlotte
...
```

Betiği bu veri setiyle çalıştıralım:

```bash
$ python makemore.py -i names.txt -o names
```

Eğitim ilerlemesi, günlükler (loglar) ve modelin tamamı `names` çalışma dizinine kaydedilecektir. Varsayılan model, 200 bin parametreli süper küçük bir Transformer'dır; daha pek çok eğitim yapılandırması mevcuttur — argparse seçeneklerine bakın ve kodu inceleyin. Eğitim özel bir donanım gerektirmez; MacBook Air'imde çalışır ve başka herhangi bir cihazda da çalışacaktır, ancak bir GPU'nuz varsa eğitim çok daha hızlı ilerler. Eğitim devam ederken betik ara ara bazı örnekler yazdıracaktır. Ancak manuel olarak örnek üretmek isterseniz `--sample-only` bayrağını kullanabilirsiniz; örneğin ayrı bir terminalde şunu çalıştırın:

```bash
$ python makemore.py -i names.txt -o names --sample-only
```

Bu komut, o ana kadarki en iyi modeli yükleyecek ve istendiğinde daha fazla örnek yazdıracaktır. Mevcut varsayılan ayarlarla eninde sonunda üretilen benzersiz bebek isimlerinden bazıları şunlardır (yaklaşık ~1.92 test log olasılığı ile; ancak biraz hiperparametre ayarı ile çok daha düşük log olasılıklarına ulaşılabilir):

```
dontell
khylum
camatena
aeriline
najlah
sherrith
ryel
irmi
taislee
mortaz
akarli
maxfelynn
biolett
zendy
laisa
halliliana
goralynn
brodynn
romima
chiyomin
loghlyn
melichae
mahmed
irot
helicha
besdy
ebokun
lucianno
```

İyi eğlenceler!

### Lisans

MIT

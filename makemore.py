"""
Bu betiğe bazı kelimeler (her satırda bir tane) verirsiniz ve o da bunlara benzer daha fazla şey üretir.
En güncel Transformer yapay zeka teknolojisini kullanır.
Bu kod kolayca kurcalanabilecek (hackable) şekilde tasarlanmıştır; ihtiyaçlarınıza göre ayarlayabilirsiniz.

minGPT'den yapılan değişiklikler:
- GPT2 ağırlıklarıyla başlatma yaptığımız from_pretrained fonksiyonunu kaldırdım
- Burada eğittiğimiz modeller küçük olduğu için dropout katmanlarını kaldırdım;
  bu aşamada ve bu ölçekte anlaşılması gerekli değil.
- Weight decay'i ve hangi parametrelerin weight decay'e tabi olup olmadığıyla ilgili
  tüm karmaşıklığı kaldırdım. Burada çalıştığımız ölçekte bunun büyük bir fark
  yaratacağına inanmıyorum.
"""

import os
import sys
import time
import math
import argparse
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
from torch.utils.tensorboard import SummaryWriter

# -----------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """
    Tüm modellerin paylaştığı hiperparametreleri (block_size, vocab_size,
    n_layer, n_embd, n_embd2, n_head) tutan yapılandırma (dataclass) sınıfı.
    """
    block_size: int = None # modelin tek seferde işleyebileceği maksimum girdi dizi uzunluğu (bağlam penceresi); veri setinden belirlenir
    vocab_size: int = None # sözlükteki benzersiz token sayısı; girdi tam sayıları [0 .. vocab_size - 1] aralığındadır ve katman boyutlarını belirler
    # aşağıdaki parametreler her modelin boyutunu biraz farklı şekillerde kontrol eder
    n_layer: int = 4 # modeldeki ardışık katman/blok sayısı; derinliği ve öğrenme kapasitesini kontrol eder
    n_embd: int = 64 # her tokenin temsil edildiği ana gömme (embedding) vektörünün boyutu
    n_embd2: int = 64 # MLP, RNN/GRU veya BoW gibi modellerdeki ikincil gizli katman/durum kanal boyutu
    n_head: int = 4 # çok başlıklı dikkat (multi-head attention) mekanizmasındaki paralel dikkat başlığı sayısı

# -----------------------------------------------------------------------------
# Transformer Dil Modeli (*tam olarak* GPT-2'de kullanıldığı gibi)

class NewGELU(nn.Module):
    """
    Şu anda Google BERT deposunda bulunan GELU aktivasyon fonksiyonunun uygulaması (OpenAI GPT ile birebir aynı).
    Referans: Gaussian Error Linear Units (GELU) makalesi: https://arxiv.org/abs/1606.08415
    """
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

class CausalSelfAttention(nn.Module):
    """
    Sonunda bir projeksiyon bulunan standart (vanilla) çok başlıklı maskelenmiş öz-dikkat (self-attention) katmanı.
    Burada torch.nn.MultiheadAttention kullanmak mümkündür ancak burada korkutucu hiçbir şey
    olmadığını göstermek için açık (explicit) bir uygulama ekliyorum.
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # tüm başlıklar (heads) için key, query, value projeksiyonları, ancak verimlilik için tek katmanda toplu (batch) halde
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd) # girdiyi Q, K, V vektörlerine (3 * n_embd) dönüştüren doğrusal projeksiyon katmanı
        # çıktı projeksiyonu
        self.c_proj = nn.Linear(config.n_embd, config.n_embd) # birleştirilmiş dikkat başlıklarını tekrar n_embd uzayına yansıtan çıkış katmanı
        # dikkatin girdi dizisinde yalnızca sol tarafa uygulanmasını sağlayan nedensel (causal) maske
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size)) # gelecekteki tokenlara bakmayı engelleyen alt üçgensel maske (eğitilebilir parametre olmadığı için buffer)
        self.n_head = config.n_head # ileri beslemede tensörleri başlıklara bölmek için saklanan başlık sayısı
        self.n_embd = config.n_embd # ileri beslemede Q/K/V ayrımı ve başlık birleştirme için saklanan gömme boyutu

    def forward(self, x):
        B, T, C = x.size() # B: yığın boyutu (batch size), T: dizi uzunluğu (time), C: gömme kanalı boyutu (n_embd)

        # batch'teki tüm başlıklar için query, key, values hesapla ve başlık boyutunu batch boyutuna doğru öne taşı
        q, k ,v  = self.c_attn(x).split(self.n_embd, dim=2) # c_attn çıktısından bölünen sorgu (q), anahtar (k) ve değer (v) tensörleri
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # nedensel öz-dikkat (causal self-attention); Öz-dikkat: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1))) # her tokenin önceki tokenlara odaklanma ağırlıklarını tutan ölçeklenmiş dikkat matrisi
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v # dikkat ağırlıklarıyla harmanlanmış değer vektörleri: (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # tüm başlık çıktılarını yan yana yeniden birleştir

        # çıktı projeksiyonu
        y = self.c_proj(y)
        return y

class Block(nn.Module):
    """
    Tek bir Transformer katmanı: LayerNorm -> CausalSelfAttention -> artık bağlantı (residual)
    ve ardından LayerNorm -> iki katmanlı MLP (NewGELU aktivasyonlu) -> artık bağlantı adımlarından oluşur.
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd) # öz-dikkat öncesi girdiyi normalize ederek eğitimi kararlı kılan ilk LayerNorm katmanı
        self.attn = CausalSelfAttention(config) # tokenlar arası bağlamsal ilişkileri hesaplayan nedensel öz-dikkat modülü
        self.ln_2 = nn.LayerNorm(config.n_embd) # MLP öncesi uygulanan ikinci LayerNorm katmanı
        self.mlp = nn.ModuleDict(dict( # her tokeni bağımsız işleyen iki katmanlı ileri beslemeli ağ (4x genişletme, GELU, geri projeksiyon)
            c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd), # özellik boyutunu 4 katına çıkaran gizli katman
            c_proj  = nn.Linear(4 * config.n_embd, config.n_embd), # genişletilmiş temsili tekrar n_embd boyutuna indiren çıkış katmanı
            act     = NewGELU(), # doğrusal olmayan aktivasyon fonksiyonu
        ))
        m = self.mlp # self.mlp sözlüğüne kısa erişim sağlamak için tanımlanan geçici referans
        self.mlpf = lambda x: m.c_proj(m.act(m.c_fc(x))) # MLP ileri besleme (forward) adımlarını tek çağrıda birleştiren yardımcı fonksiyon

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlpf(self.ln_2(x))
        return x

class Transformer(nn.Module):
    """
    Tam GPT-2 tarzı Transformer Dil Modeli.
    Token gömme (wte), konum gömme (wpe), ardışık Block katmanları (h),
    son LayerNorm (ln_f) ve çıktı projeksiyonundan (lm_head) oluşur.
    """

    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size # ileri beslemede gelen dizinin maksimum bağlam uzunluğunu aşmadığını doğrulamak için saklanır

        self.transformer = nn.ModuleDict(dict( # GPT-2 gövde bileşenlerini (gömmeler, bloklar ve son normalizasyon) gruplayan modül sözlüğü
            wte = nn.Embedding(config.vocab_size, config.n_embd), # token indekslerini n_embd boyutlu vektörlere çeviren token gömme tablosu
            wpe = nn.Embedding(config.block_size, config.n_embd), # dizi içindeki her konuma (0..block_size-1) özgü vektör atayan konum gömme tablosu
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]), # ardışık n_layer adet Transformer bloğu listesi
            ln_f = nn.LayerNorm(config.n_embd), # son blok çıkışını normalize eden katman
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False) # gizli temsilleri sözlük boyutundaki sonraki token logitlerine çeviren çıkış katmanı

        # parametre sayısını raporla (lm_head içindeki kod çözücü parametrelerini saymadığımıza dikkat edin)
        n_params = sum(p.numel() for p in self.transformer.parameters()) # model gövdesindeki toplam eğitilebilir parametre sayısı (milyon cinsinden raporlamak için)
        print("parametre sayısı: %.2fM" % (n_params/1e6,))

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):
        device = idx.device # girdi tensörünün bulunduğu donanım (CPU/GPU); yeni tensörleri aynı cihazda oluşturmak için alınır
        b, t = idx.size() # b: batch (yığın) boyutu, t: mevcut girdi dizisinin uzunluğu
        assert t <= self.block_size, f"{t} uzunluğundaki dizi işlenemiyor, blok boyutu yalnızca {self.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # konum gömmesi için 0..t-1 indekslerini tutan (1, t) tensörü

        # GPT modelinin kendisini ileri besle (forward)
        tok_emb = self.transformer.wte(idx) # (b, t, n_embd) şeklinde token gömmeleri (embeddings)
        pos_emb = self.transformer.wpe(pos) # (1, t, n_embd) şeklinde konum gömmeleri
        x = tok_emb + pos_emb # token ve konum bilgilerini birleştirerek Transformer bloklarına giren başlangıç temsili
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # her konum için bir sonraki tokenin ham (softmax öncesi) olasılık skorları

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None # hedefler verilmediğinde (ör. metin üretimi) kayıp hesaplanmadığı için varsayılan None değeri
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

# -----------------------------------------------------------------------------
# Kelime Torbası (Bag of Words - BoW) dil modeli

class CausalBoW(nn.Module):
    """
    Nedensel kelime torbası (Causal bag of words). Önceki öğelerin ortalamasını alır ve
    görünürde hiçbir sebep yokken bir transformer'da bulabileceğiniz CausalAttention modülüne
    şüpheli derecede benzer ;)
    """
    def __init__(self, config):
        super().__init__()

        # vektörleri maskelemek ve otoregresif özelliği korumak için kullanılır
        self.block_size = config.block_size # modelin işleyebileceği maksimum bağlam uzunluğunu saklar
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                            .view(1, config.block_size, config.block_size)) # yalnızca geçmiş ve mevcut tokenların ortalamaya katılmasını sağlayan alt üçgensel maske

    def forward(self, x):
        B, T, C = x.size() # B: yığın boyutu, T: dizi uzunluğu, C: gömme boyutu (n_embd)

        # önceki tüm token özelliklerinin ağırlıklı ortalamasını al
        att = torch.zeros((B, T, T), device=x.device) # tüm geçmiş tokenlara eşit ağırlık vermek için sıfırlarla başlatılan ortalama matrisi
        att = att.masked_fill(self.bias[:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ x # önceki token gömmelerinin ortalamasından oluşan (B, T, C) çıktı tensörü

        return y

class BoWBlock(nn.Module):
    """
    CausalBoW çıktısını artık bağlantıyla (residual) ekler ve
    ardından tanh aktivasyonlu bir MLP bloğundan geçirir.
    """

    def __init__(self, config):
        super().__init__()

        # Nedensel BoW modülü
        self.cbow = CausalBoW(config) # önceki token gömmelerinin nedensel ortalamasını alan modül
        # MLP birleştiricisi
        self.mlp = nn.ModuleDict(dict( # ortalama alınmış bağlam vektörünü işleyen iki katmanlı ağ
            c_fc    = nn.Linear(config.n_embd, config.n_embd2), # özellikleri ikincil gizli boyuta (n_embd2) dönüştüren katman
            c_proj  = nn.Linear(config.n_embd2, config.n_embd), # çıktıyı tekrar n_embd boyutuna döndüren katman
        ))
        m = self.mlp # self.mlp sözlüğüne kısa erişim sağlayan geçici referans
        self.mlpf = lambda x: m.c_proj(F.tanh(m.c_fc(x))) # tanh aktivasyonlu MLP ileri besleme (forward) fonksiyonu

    def forward(self, x):
        x = x + self.cbow(x)
        x = x + self.mlpf(x)
        return x

class BoW(nn.Module):
    """
    önceki block_size kadar tokeni alır, onları bir arama tablosu (lookup table) ile kodlar,
    konumlarını da arama tablosu ile kodlar, ardından tüm bu gömmelerin (embeddings)
    ortalamasını alır ve bunu bir sonraki tokeni tahmin etmek için kullanır.
    """

    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size # maksimum girdi dizi uzunluğu sınırı
        self.vocab_size = config.vocab_size # sözlükteki toplam benzersiz token sayısı
        # token gömmesi (embedding)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd) # token indekslerini n_embd boyutlu vektörlere çeviren arama tablosu
        # konum gömmesi
        self.wpe = nn.Embedding(config.block_size, config.n_embd) # her konum indeksi için vektör üreten konum gömme tablosu
        # bağlam bloğu
        self.context_block = BoWBlock(config) # geçmiş tokenları ortalayıp MLP'den geçiren bağlam modülü
        # dil modeli başlığı kod çözücü (decoder) katmanı
        self.lm_head = nn.Linear(config.n_embd, self.vocab_size) # bağlam temsilini sonraki token logitlerine çözen çıkış katmanı

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):

        device = idx.device # girdi tensörünün cihazı (CPU/GPU); konum tensörünü aynı cihazda oluşturmak için kullanılır
        b, t = idx.size() # b: yığın boyutu, t: mevcut dizi uzunluğu
        assert t <= self.block_size, f"{t} uzunluğundaki dizi işlenemiyor, blok boyutu yalnızca {self.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # 0..t-1 konum indekslerini tutan (1, t) tensörü

        # token ve konum gömme katmanlarını ileri besle
        tok_emb = self.wte(idx) # (b, t, n_embd) şeklinde token gömmeleri
        pos_emb = self.wpe(pos) # (1, t, n_embd) şeklinde konum gömmeleri
        # topla ve kod çözücü MLP'den geçir
        x = tok_emb + pos_emb # token ve konum gömmelerinin toplamından oluşan başlangıç temsili
        # kelime torbası bağlam modülünü çalıştır
        x = self.context_block(x)
        # bir sonraki token olasılığına çöz (decode)
        logits = self.lm_head(x) # her konum için sonraki tokenin ham tahmin skorları

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None # hedefler verilmediğinde kayıp hesaplanmadığı için varsayılan None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

# -----------------------------------------------------------------------------
"""
Yinelemeli Sinir Ağı (Recurrent Neural Net) dil modeli: standart (vanilla) RNN veya GRU.
Hem gizli durumu (hidden state) hem de hücre durumuna (cell state) sahip olduğu için
API'si biraz daha zahmetli olduğundan LSTM uygulamadım, ancak GRU'ya çok benzer ve
pratikte aynı derecede iyi çalışır.
"""

class RNNCell(nn.Module):
    """
    bir 'Hücre'nin (Cell) görevi şudur:
    mevcut zaman adımındaki girdi x_{t}'yi ve önceki zaman adımındaki
    gizli durum h_{t-1}'i alıp mevcut zaman adımındaki sonuç gizli durum
    h_{t}'yi döndürmek
    """
    def __init__(self, config):
        super().__init__()
        self.xh_to_h = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2) # girdi (n_embd) ile önceki gizli durumu (n_embd2) birleştirip yeni gizli duruma dönüştüren katman

    def forward(self, xt, hprev):
        xh = torch.cat([xt, hprev], dim=1) # mevcut adım girdisi xt ile önceki gizli durum hprev'in kanal boyutunda birleşimi
        ht = F.tanh(self.xh_to_h(xh)) # doğrusal dönüşüm ve tanh sonrası oluşan yeni zaman adımı gizli durumu
        return ht

class GRUCell(nn.Module):
    """
    RNN hücresiyle aynı görev, ancak GRU'yu daha ifade gücü yüksek ve
    optimize edilmesi daha kolay kılan biraz daha karmaşık bir yineleme formülü.
    """
    def __init__(self, config):
        super().__init__()
        # girdi, unutma, çıktı, kapı (gate)
        self.xh_to_z = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2) # güncelleme/anahtar kapısı (z) katmanı; eski ve yeni durumun harmanlanma oranını belirler
        self.xh_to_r = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2) # sıfırlama kapısı (r) katmanı; önceki gizli durumun ne kadarının unutulacağını kontrol eder
        self.xh_to_hbar = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2) # aday yeni gizli durumu (hbar) hesaplayan doğrusal katman

    def forward(self, xt, hprev):
        # önce gizli durumun bazı kanallarını sıfırlamak için sıfırlama kapısını (reset gate) kullan
        xh = torch.cat([xt, hprev], dim=1) # mevcut girdi xt ve önceki gizli durum hprev'in birleştirilmiş vektörü
        r = F.sigmoid(self.xh_to_r(xh)) # [0, 1] aralığında sıfırlama kapısı aktivasyonu
        hprev_reset = r * hprev # sıfırlama kapısıyla filtrelenmiş önceki gizli durum
        # aday yeni gizli durum hbar'ı hesapla
        xhr = torch.cat([xt, hprev_reset], dim=1) # mevcut girdi ile filtrelenmiş önceki durumun birleşimi
        hbar = F.tanh(self.xh_to_hbar(xhr)) # aday yeni gizli durum vektörü
        # her kanalın güncellenip güncellenmeyeceğini belirleyen anahtar kapısını (switch gate) hesapla
        z = F.sigmoid(self.xh_to_z(xh)) # [0, 1] aralığında güncelleme kapısı aktivasyonu
        # önceki gizli durumu ve yeni aday gizli durumu harmanla
        ht = (1 - z) * hprev + z * hbar # önceki durum ile aday durumun z oranında harmanlanmış güncel gizli durumu
        return ht

class RNN(nn.Module):
    """
    Yinelemeli Sinir Ağı dil modeli.
    cell_type parametresine göre RNNCell veya GRUCell kullanır;
    dizi boyunca adım adım ilerleyerek gizli durumları üretir ve
    lm_head ile sonraki karakter logitlerini çıkarır.
    """

    def __init__(self, config, cell_type):
        super().__init__()
        self.block_size = config.block_size # modelin beklediği maksimum dizi uzunluğu
        self.vocab_size = config.vocab_size # sözlükteki benzersiz token sayısı
        self.start = nn.Parameter(torch.zeros(1, config.n_embd2)) # dizi başlangıcında (t=0) önceki durum olmadığı için kullanılan öğrenilebilir başlangıç gizli durumu
        self.wte = nn.Embedding(config.vocab_size, config.n_embd) # token gömmeleri tablosu
        if cell_type == 'rnn':
            self.cell = RNNCell(config) # standart tanh tabanlı yinelemeli hücre
        elif cell_type == 'gru':
            self.cell = GRUCell(config) # kapılı (gated) GRU yinelemeli hücresi
        self.lm_head = nn.Linear(config.n_embd2, self.vocab_size) # her adımdaki gizli durumu sözlük boyutuna çeviren çıkış katmanı

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):
        device = idx.device # girdi tensörünün bulunduğu donanım (CPU/GPU)
        b, t = idx.size() # b: yığın boyutu, t: dizi uzunluğu

        # verimlilik için tüm tam sayıları baştan ve tek seferde göm (embed)
        emb = self.wte(idx) # tüm dizinin (b, t, n_embd) boyutlu token gömmeleri

        # girdiler üzerinde sırayla ilerle ve her adımda RNN durumunu güncelle
        hprev = self.start.expand((b, -1)) # öğrenilebilir başlangıç durumunun batch boyutuna genişletilmiş hali (her adımda güncellenir)
        hiddens = [] # tüm zaman adımlarında üretilen gizli durumları biriktiren liste
        for i in range(t):
            xt = emb[:, i, :] # i'inci zaman adımındaki (b, n_embd) girdi vektörü
            ht = self.cell(xt, hprev) # i'inci adımda hücreden çıkan (b, n_embd2) gizli durumu
            hprev = ht
            hiddens.append(ht)

        # çıktıları çöz (decode)
        hidden = torch.stack(hiddens, 1) # zaman adımlarındaki gizli durumların (b, t, n_embd2) şeklinde birleştirilmiş tensörü
        logits = self.lm_head(hidden) # her zaman adımı için sonraki token logitleri

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None # hedef verilmediğinde kayıp hesaplanmaz
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

# -----------------------------------------------------------------------------
# MLP dil modeli

class MLP(nn.Module):
    """
    önceki block_size kadar tokeni alır, onları bir arama tablosu (lookup table) ile kodlar,
    vektörleri birleştirir ve bir sonraki tokeni bir MLP ile tahmin eder.

    Referans:
    Bengio et al. 2003 https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf
    """

    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size # tahminde bakılacak önceki token pencere uzunluğu
        self.vocab_size = config.vocab_size # sözlükteki benzersiz token sayısı (<BLANK> tokeni hariç)
        self.wte = nn.Embedding(config.vocab_size + 1, config.n_embd) # token gömmeleri tablosu (+1, dizi başından önceki <BLANK> tokeni içindir)
        # yukarıdaki satırdaki +1, girdi dizisinin başlangıcından önceki bir token
        # kodlanırken eklenen özel <BLANK> tokeni içindir
        self.mlp = nn.Sequential( # birleştirilmiş pencere gömmelerini alıp sonraki token logitlerine dönüştüren çok katmanlı ağ
            nn.Linear(self.block_size * config.n_embd, config.n_embd2),
            nn.Tanh(),
            nn.Linear(config.n_embd2, self.vocab_size)
        )

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):

        # önceki block_size kadar tokenin gömmelerini (embeddings) topla
        embs = [] # farklı kaydırma adımlarına (geçmiş konumlara) ait gömmeleri biriktiren liste
        for k in range(self.block_size):
            tok_emb = self.wte(idx) # (b, t, n_embd) şeklinde token gömmeleri
            idx = torch.roll(idx, 1, 1)
            idx[:, 0] = self.vocab_size # özel <BLANK> tokeni
            embs.append(tok_emb)

        # tüm gömmeleri birbirine ekle (concat) ve bir MLP'den geçir
        x = torch.cat(embs, -1) # tüm geçmiş pencere gömmelerinin birleştirilmiş (b, t, n_embd * block_size) tensörü
        logits = self.mlp(x) # her konum için sonraki tokenin ham tahmin skorları

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None # hedef verilmediğinde kayıp hesaplanmaz
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

# -----------------------------------------------------------------------------
# Bigram dil modeli

class Bigram(nn.Module):
    """
    Bigram Dil Modeli 'yapay sinir ağı', basitçe önceki bir karakter verildiğinde
    bir sonraki karakter için logitlerin tutulduğu bir arama tablosudur.
    """

    def __init__(self, config):
        super().__init__()
        n = config.vocab_size # arama tablosu boyutunu belirlemek için sözlük boyutu
        self.logits = nn.Parameter(torch.zeros((n, n))) # her satırı bir önceki karaktere göre sonraki karakter logitlerini tutan (n, n) öğrenilebilir tablo

    def get_block_size(self):
        return 1 # bu model bir sonrakini tahmin etmek için yalnızca bir önceki karaktere ihtiyaç duyar

    def forward(self, idx, targets=None):

         # 'ileri besleme (forward pass)', haha
        logits = self.logits[idx] # girdi token indekslerini doğrudan arama tablosundan çekerek elde edilen sonraki token logitleri

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None # hedef verilmediğinde kayıp hesaplanmaz
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

# -----------------------------------------------------------------------------
# modeli değerlendirmek ve modelden örnek üretmek için yardımcı fonksiyonlar

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None):
    """
    Koşullandırıcı bir indeks dizisi idx (şekli (b,t) olan LongTensor) alır ve
    her seferinde tahminleri modele geri besleyerek diziyi max_new_tokens kez tamamlar.
    Bunun için model.eval() çalışma modunda olduğunuzdan emin olmak isteyeceksinizdir.
    """
    block_size = model.get_block_size() # modelin tek seferde işleyebileceği maksimum bağlam uzunluğu
    for _ in range(max_new_tokens):
        # dizi bağlamı çok uzarsa block_size boyutunda kırpmalıyız
        idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:] # modele verilecek son block_size kadar tokeni içeren koşullandırma dizisi
        # dizideki indeks için logitleri almak üzere modeli ileri besle
        logits, _ = model(idx_cond)
        # son adımdaki logitleri al ve istenen sıcaklığa (temperature) göre ölçekle
        logits = logits[:, -1, :] / temperature # yalnızca son adımın logitleri; sıcaklık ile dağılımın keskinliği ayarlanır
        # isteğe bağlı olarak logitleri yalnızca en iyi k seçenekle sınırla
        if top_k is not None:
            v, _ = torch.topk(logits, top_k) # en yüksek k logit değerini tutar; düşük olasılıklı tokenları elemek için eşik belirler
            logits[logits < v[:, [-1]]] = -float('Inf')
        # logitleri (normalize edilmiş) olasılıklara dönüştürmek için softmax uygula
        probs = F.softmax(logits, dim=-1) # her olası sonraki tokenin normalize edilmiş olasılık dağılımı
        # dağılımdan örnekleme yap veya en olası öğeyi seç
        if do_sample:
            idx_next = torch.multinomial(probs, num_samples=1) # olasılık dağılımından rastgele örneklenen bir sonraki token indeksi
        else:
            _, idx_next = torch.topk(probs, k=1, dim=-1)
        # örneklenen indeksi mevcut diziye ekle ve devam et
        idx = torch.cat((idx, idx_next), dim=1)

    return idx

def print_samples(num=10):
    """ modelden örnekler üretir ve çözümlenen (decoded) örnekleri düzgün bir şekilde yazdırır """
    X_init = torch.zeros(num, 1, dtype=torch.long).to(args.device) # üretimi <START> tokeni (indeks 0) ile başlatan başlangıç tensörü
    top_k = args.top_k if args.top_k != -1 else None # -1 girilmişse sınırsız (None), aksi halde verilen top-k değeri
    steps = train_dataset.get_output_length() - 1 # üretilecek maksimum karakter adımı (-1 çünkü zaten <START> tokeni ile başlıyoruz)
    X_samp = generate(model, X_init, steps, top_k=top_k, do_sample=True).to('cpu') # modelden üretilen ve çözümlenmek üzere CPU'ya alınan token dizileri
    train_samples, test_samples, new_samples = [], [], [] # üretilen kelimeleri eğitimde görülen, testte görülen ve tamamen yeni olarak gruplayan listeler
    for i in range(X_samp.size(0)):
        # örneklenen tam sayıların i'inci satırını python listesi olarak al
        row = X_samp[i, 1:].tolist() # i'inci örneğin baştaki <START> tokeni atılmış tam sayı listesi
        # 0 tokeni <STOP> tokenidir, bu yüzden çıktı dizisini o noktada kırpıyoruz
        crop_index = row.index(0) if 0 in row else len(row) # ilk <STOP> tokeninin (0) bulunduğu konum; kelimeyi bitiş noktasında kesmek için
        row = row[:crop_index]
        word_samp = train_dataset.decode(row) # tam sayı indekslerinden okunabilir metne çözümlenmiş (decoded) örnek kelime
        # daha önce gördüğümüz ve görmediğimiz örnekleri ayrı ayrı takip et
        if train_dataset.contains(word_samp):
            train_samples.append(word_samp)
        elif test_dataset.contains(word_samp):
            test_samples.append(word_samp)
        else:
            new_samples.append(word_samp)
    print('-'*80)
    for lst, desc in [(train_samples, 'eğitim setinde'), (test_samples, 'test setinde'), (new_samples, 'yeni')]:
        print(f"{desc} olan {len(lst)} örnek:")
        for word in lst:
            print(word)
    print('-'*80)

@torch.inference_mode()
def evaluate(model, dataset, batch_size=50, max_batches=None):
    model.eval()
    loader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=0) # değerlendirme veri setini yığınlar halinde sunan veri yükleyici
    losses = [] # değerlendirilen her yığının kayıp değerini toplayan liste
    for i, batch in enumerate(loader):
        batch = [t.to(args.device) for t in batch]
        X, Y = batch # yığından ayrılan girdi (X) ve hedef (Y) tensörleri
        logits, loss = model(X, Y) # modelin tahmin logitleri ve hesaplanan çapraz entropi kaybı
        losses.append(loss.item())
        if max_batches is not None and i >= max_batches:
            break
    mean_loss = torch.tensor(losses).mean().item() # tüm değerlendirme yığınları üzerindeki ortalama kayıp değeri
    model.train() # modeli tekrar eğitim moduna sıfırla
    return mean_loss

# -----------------------------------------------------------------------------
# kelime üreten eğitim ve test Veri Setlerini (Datasets) oluşturmak için yardımcı fonksiyonlar

class CharDataset(Dataset):
    """
    Karakter tabanlı kelimeler için PyTorch Dataset alt sınıfı.
    Kelimeleri karakter indekslerine dönüştürür (encode/decode), başlangıç ve
    bitiş için 0 indeksini kullanır ve eğitim için girdi (x) ile kayıp
    maskelemeli hedef (y, dolgu yerleri -1) tensörlerini üretir.
    """

    def __init__(self, words, chars, max_word_length):
        self.words = words # veri setindeki kelimelerin listesi
        self.chars = chars # sözlükte yer alan tüm benzersiz karakterlerin sıralı listesi
        self.max_word_length = max_word_length # veri setindeki en uzun kelimenin uzunluğu (tensör sabit boyutunu belirler)
        self.stoi = {ch:i+1 for i,ch in enumerate(chars)} # karakterden tam sayı indeksine eşleme sözlüğü (0 özel <START>/<STOP> tokeni için ayrıldığından 1'den başlar)
        self.itos = {i:s for s,i in self.stoi.items()} # tam sayı indeksinden karaktere ters eşleme (decode) sözlüğü

    def __len__(self):
        return len(self.words)

    def contains(self, word):
        return word in self.words

    def get_vocab_size(self):
        return len(self.chars) + 1 # tüm olası karakterler ve özel 0 tokeni

    def get_output_length(self):
        return self.max_word_length + 1 # <START> tokeni ve ardından kelimeler

    def encode(self, word):
        ix = torch.tensor([self.stoi[w] for w in word], dtype=torch.long) # kelimedeki her karakterin stoi sözlüğüyle tam sayı indeksine çevrilmiş tensörü
        return ix

    def decode(self, ix):
        word = ''.join(self.itos[i] for i in ix) # indeks dizisinin itos sözlüğüyle tekrar metne dönüştürülmüş hali
        return word

    def __getitem__(self, idx):
        word = self.words[idx] # idx konumundaki ham kelime
        ix = self.encode(word) # kelimenin kodlanmış karakter indeksleri tensörü
        x = torch.zeros(self.max_word_length + 1, dtype=torch.long) # başta <START> (0), ardından kelime ve sonda 0 dolgusu tutan girdi tensörü
        y = torch.zeros(self.max_word_length + 1, dtype=torch.long) # kelime karakterleri, ardından <STOP> (0) ve dolgu yerlerinde -1 maskesi tutan hedef tensörü
        x[1:1+len(ix)] = ix
        y[:len(ix)] = ix
        y[len(ix)+1:] = -1 # -1 indeksi etkin olmayan konumlardaki kaybı maskeleyecektir
        return x, y

def create_datasets(input_file):

    # girdi metin dosyasının ön işlenmesi
    with open(input_file, 'r') as f:
        data = f.read() # girdi metin dosyasının tüm ham içeriği
    words = data.splitlines() # satırlara ayrılmış, boşlukları temizlenmiş ve boş satırları elenmiş kelime listesi
    words = [w.strip() for w in words] # baştaki veya sondaki boşlukları temizle
    words = [w for w in words if w] # boş dizeleri temizle
    chars = sorted(list(set(''.join(words)))) # veri setinde geçen tüm benzersiz karakterlerin sıralı listesi
    max_word_length = max(len(w) for w in words) # veri setindeki en uzun kelimenin karakter sayısı
    print(f"veri setindeki örnek sayısı: {len(words)}")
    print(f"maksimum kelime uzunluğu: {max_word_length}")
    print(f"sözlükteki benzersiz karakter sayısı: {len(chars)}")
    print("sözlük (vocabulary):")
    print(''.join(chars))

    # girdi verisini eğitim ve test seti olarak ikiye böl
    test_set_size = min(1000, int(len(words) * 0.1)) # test setine ayrılacak örnek sayısı (toplamın %10'u veya en fazla 1000)
    rp = torch.randperm(len(words)).tolist() # veri setini rastgele karıştırmak için oluşturulan indeks permütasyonu
    train_words = [words[i] for i in rp[:-test_set_size]] # eğitim seti için ayrılan kelimeler
    test_words = [words[i] for i in rp[-test_set_size:]] # test/değerlendirme seti için ayrılan kelimeler
    print(f"veri seti {len(train_words)} eğitim örneği ve {len(test_words)} test örneği olarak bölündü")

    # dataset nesnelerine sar
    train_dataset = CharDataset(train_words, chars, max_word_length) # eğitim kelimelerini saran CharDataset örneği
    test_dataset = CharDataset(test_words, chars, max_word_length) # test kelimelerini saran CharDataset örneği

    return train_dataset, test_dataset

class InfiniteDataLoader:
    """
    bu gerçekten derme çatma (hacky) bir yöntem ve bundan gurur duymuyorum, ama PyTorch'ta
    sadece sonsuz bir dataloader oluşturmanın daha iyi bir yolu yok gibi görünüyor?
    """

    def __init__(self, dataset, **kwargs):
        train_sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=int(1e10)) # yerine koymalı çok büyük örnekleme ile sonsuz akış sağlayan örnekleyici
        self.train_loader = DataLoader(dataset, sampler=train_sampler, **kwargs) # örnekleyici üzerinden yığınlar üreten PyTorch DataLoader
        self.data_iter = iter(self.train_loader) # yığınları tek tek çekmek için tutulan yineleyici (iterator)

    def next(self):
        try:
            batch = next(self.data_iter) # veri yükleyiciden çekilen sıradaki eğitim yığını
        except StopIteration: # bu teknik olarak yalnızca 1e10 örnekten sonra gerçekleşir... (yani neredeyse hiçbir zaman)
            self.data_iter = iter(self.train_loader)
            batch = next(self.data_iter)
        return batch

# -----------------------------------------------------------------------------
if __name__ == '__main__':

    # komut satırı argümanlarını ayrıştır
    parser = argparse.ArgumentParser(description="Make More") # komut satırı seçeneklerini ve hiperparametreleri tanımlayan ayrıştırıcı
    # sistem/girdi/çıktı
    parser.add_argument('--input-file', '-i', type=str, default='names.txt', help="her satırda bir öğe bulunan girdi dosyası")
    parser.add_argument('--work-dir', '-o', type=str, default='out', help="çıktı çalışma dizini")
    parser.add_argument('--resume', action='store_true', help="bu bayrak kullanıldığında, çalışma dizinindeki mevcut modelden optimizasyona devam edilir")
    parser.add_argument('--sample-only', action='store_true', help="eğitim yapmadan yalnızca modelden örnek üret ve çık")
    parser.add_argument('--num-workers', '-n', type=int, default=4, help="hem eğitim hem test için veri yükleyici işçi (worker) sayısı")
    parser.add_argument('--max-steps', type=int, default=-1, help="çalıştırılacak maksimum optimizasyon adımı sayısı veya sonsuz için -1.")
    parser.add_argument('--device', type=str, default='cpu', help="hesaplama için kullanılacak cihaz, örnekler: cpu|cuda|cuda:2|mps")
    parser.add_argument('--seed', type=int, default=3407, help="rastgelelik tohumu (seed)")
    # örnekleme
    parser.add_argument('--top-k', type=int, default=-1, help="örnekleme için top-k, -1 top-k yok demektir")
    # model
    parser.add_argument('--type', type=str, default='transformer', help="kullanılacak model sınıfı türü, bigram|mlp|rnn|gru|bow|transformer")
    parser.add_argument('--n-layer', type=int, default=4, help="katman sayısı")
    parser.add_argument('--n-head', type=int, default=4, help="başlık (head) sayısı (transformer içinde)")
    parser.add_argument('--n-embd', type=int, default=64, help="modeldeki özellik kanalı sayısı")
    parser.add_argument('--n-embd2', type=int, default=64, help="modelin diğer yerlerindeki özellik kanalı sayısı")
    # optimizasyon
    parser.add_argument('--batch-size', '-b', type=int, default=32, help="optimizasyon sırasındaki yığın (batch) boyutu")
    parser.add_argument('--learning-rate', '-l', type=float, default=5e-4, help="öğrenme oranı (learning rate)")
    parser.add_argument('--weight-decay', '-w', type=float, default=0.01, help="ağırlık sönümlemesi (weight decay)")
    args = parser.parse_args() # ayrıştırılan tüm komut satırı parametrelerini tutan nesne
    print(vars(args))

    # sistem başlangıç ayarları
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.work_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=args.work_dir) # eğitim ve test kayıp metriklerini TensorBoard'a yazan kaydedici

    # veri setlerini başlat
    train_dataset, test_dataset = create_datasets(args.input_file) # eğitim ve test için hazırlanan veri seti nesneleri
    vocab_size = train_dataset.get_vocab_size() # veri setinden çıkarılan toplam sözlük boyutu (<START>/<STOP> dahil)
    block_size = train_dataset.get_output_length() # veri setinden çıkarılan maksimum dizi/blok uzunluğu
    print(f"veri seti tarafından belirlenen değerler: {vocab_size=}, {block_size=}")

    # modeli başlat
    config = ModelConfig(vocab_size=vocab_size, block_size=block_size, # tüm hiperparametreleri modele aktaran yapılandırma nesnesi
                       n_layer=args.n_layer, n_head=args.n_head,
                       n_embd=args.n_embd, n_embd2=args.n_embd2)
    if args.type == 'transformer':
        model = Transformer(config) # --type seçimine göre oluşturulan dil modeli örneği
    elif args.type == 'bigram':
        model = Bigram(config)
    elif args.type == 'mlp':
        model = MLP(config)
    elif args.type == 'rnn':
        model = RNN(config, cell_type='rnn')
    elif args.type == 'gru':
        model = RNN(config, cell_type='gru')
    elif args.type == 'bow':
        model = BoW(config)
    else:
        raise ValueError(f'{args.type} model türü tanınmıyor')
    model.to(args.device)
    print(f"model parametre sayısı: {sum(p.numel() for p in model.parameters())}")
    if args.resume or args.sample_only: # not: yalnızca örnek üretiyorsak (sample-only) mevcut modelden devam ettiğimizi varsayarız
        print("çalışma dizinindeki mevcut modelden devam ediliyor")
        model.load_state_dict(torch.load(os.path.join(args.work_dir, 'model.pt')))
    if args.sample_only:
        print_samples(num=50)
        sys.exit()

    # optimize ediciyi başlat
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.99), eps=1e-8) # ağırlık sönümlemeli AdamW optimize edicisi

    # veri yükleyiciyi (dataloader) başlat
    batch_loader = InfiniteDataLoader(train_dataset, batch_size=args.batch_size, pin_memory=True, num_workers=args.num_workers) # eğitim döngüsüne kesintisiz yığın sağlayan veri yükleyici

    # eğitim döngüsü
    best_loss = None # şimdiye kadar gözlemlenen en düşük test kaybı (yalnızca model iyileştiğinde kaydetmek için)
    step = 0 # tamamlanan toplam optimizasyon adımı sayacı
    while True:

        t0 = time.time() # adımın başlangıç zaman damgası (iterasyon süresini ölçmek için)

        # sonraki yığını (batch) al, cihaza gönder ve girdi ile hedef olarak ayır
        batch = batch_loader.next() # eğitim için çekilen bir sonraki veri yığını
        batch = [t.to(args.device) for t in batch]
        X, Y = batch # model girdisi (X) ve beklenen hedef tokenlar (Y)

        # modele besle
        logits, loss = model(X, Y) # ileri besleme sonucu elde edilen tahmin logitleri ve kayıp değeri

        # gradyanı hesapla, ağırlıkları güncelle
        model.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # GPU üzerindeki tüm CUDA işlemlerinin bitmesini bekle, ardından geçen iterasyon süresini hesapla
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        t1 = time.time() # adımın bitiş zaman damgası

        # günlükleme (logging)
        if step % 10 == 0:
            print(f"adım {step} | kayıp {loss.item():.4f} | adım süresi {(t1-t0)*1000:.2f}ms")

        # modeli değerlendir
        if step > 0 and step % 500 == 0:
            train_loss = evaluate(model, train_dataset, batch_size=100, max_batches=10) # eğitim setinden örneklenen ortalama kayıp
            test_loss  = evaluate(model, test_dataset,  batch_size=100, max_batches=10) # test setinden örneklenen ortalama kayıp
            writer.add_scalar("Loss/train", train_loss, step)
            writer.add_scalar("Loss/test", test_loss, step)
            writer.flush()
            print(f"adım {step} eğitim kaybı: {train_loss} test kaybı: {test_loss}")
            # iyileşme varsa modeli diske kaydet
            if best_loss is None or test_loss < best_loss:
                out_path = os.path.join(args.work_dir, "model.pt") # en iyi model ağırlıklarının kaydedileceği dosya yolu
                print(f"test kaybı {test_loss} şu ana kadarki en iyisi, model {out_path} konumuna kaydediliyor")
                torch.save(model.state_dict(), out_path)
                best_loss = test_loss

        # modelden örnek üret
        if step > 0 and step % 200 == 0:
            print_samples(num=10)

        step += 1
        # sonlandırma koşulları
        if args.max_steps >= 0 and step >= args.max_steps:
            break


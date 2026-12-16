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
    block_size: int = None # girdi tam sayı dizilerinin uzunluğu
    vocab_size: int = None # girdi tam sayıları [0 .. vocab_size - 1] aralığındadır
    # aşağıdaki parametreler her modelin boyutunu biraz farklı şekillerde kontrol eder
    n_layer: int = 4
    n_embd: int = 64
    n_embd2: int = 64
    n_head: int = 4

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
        # tüm başlıklar (heads) için key, query, value projeksiyonları, ancak toplu (batch) halde
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # çıktı projeksiyonu
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # dikkatin girdi dizisinde yalnızca sol tarafa uygulanmasını sağlayan nedensel (causal) maske
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size))
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size() # yığın boyutu (batch size), dizi uzunluğu, gömme boyutu (embedding dimensionality / n_embd)

        # batch'teki tüm başlıklar için query, key, values hesapla ve başlık boyutunu batch boyutuna doğru öne taşı
        q, k ,v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # nedensel öz-dikkat (causal self-attention); Öz-dikkat: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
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
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd),
            c_proj  = nn.Linear(4 * config.n_embd, config.n_embd),
            act     = NewGELU(),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.c_proj(m.act(m.c_fc(x))) # MLP ileri besleme (forward)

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
        self.block_size = config.block_size

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # parametre sayısını raporla (lm_head içindeki kod çözücü parametrelerini saymadığımıza dikkat edin)
        n_params = sum(p.numel() for p in self.transformer.parameters())
        print("parametre sayısı: %.2fM" % (n_params/1e6,))

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.block_size, f"{t} uzunluğundaki dizi işlenemiyor, blok boyutu yalnızca {self.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # şekil (1, t)

        # GPT modelinin kendisini ileri besle (forward)
        tok_emb = self.transformer.wte(idx) # (b, t, n_embd) şeklinde token gömmeleri (embeddings)
        pos_emb = self.transformer.wpe(pos) # (1, t, n_embd) şeklinde konum gömmeleri
        x = tok_emb + pos_emb
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None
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
        self.block_size = config.block_size
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                            .view(1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # yığın boyutu, dizi uzunluğu, n_embd

        # önceki tüm token özelliklerinin ağırlıklı ortalamasını al
        att = torch.zeros((B, T, T), device=x.device)
        att = att.masked_fill(self.bias[:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ x # (B, T, T) x (B, T, C) -> (B, T, C)

        return y

class BoWBlock(nn.Module):
    """
    CausalBoW çıktısını artık bağlantıyla (residual) ekler ve
    ardından tanh aktivasyonlu bir MLP bloğundan geçirir.
    """

    def __init__(self, config):
        super().__init__()

        # Nedensel BoW modülü
        self.cbow = CausalBoW(config)
        # MLP birleştiricisi
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.n_embd, config.n_embd2),
            c_proj  = nn.Linear(config.n_embd2, config.n_embd),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.c_proj(F.tanh(m.c_fc(x))) # MLP ileri besleme (forward)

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
        self.block_size = config.block_size
        self.vocab_size = config.vocab_size
        # token gömmesi (embedding)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        # konum gömmesi
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        # bağlam bloğu
        self.context_block = BoWBlock(config)
        # dil modeli başlığı kod çözücü (decoder) katmanı
        self.lm_head = nn.Linear(config.n_embd, self.vocab_size)

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):

        device = idx.device
        b, t = idx.size()
        assert t <= self.block_size, f"{t} uzunluğundaki dizi işlenemiyor, blok boyutu yalnızca {self.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # şekil (1, t)

        # token ve konum gömme katmanlarını ileri besle
        tok_emb = self.wte(idx) # (b, t, n_embd) şeklinde token gömmeleri
        pos_emb = self.wpe(pos) # (1, t, n_embd) şeklinde konum gömmeleri
        # topla ve kod çözücü MLP'den geçir
        x = tok_emb + pos_emb
        # kelime torbası bağlam modülünü çalıştır
        x = self.context_block(x)
        # bir sonraki token olasılığına çöz (decode)
        logits = self.lm_head(x)

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None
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
        self.xh_to_h = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2)

    def forward(self, xt, hprev):
        xh = torch.cat([xt, hprev], dim=1)
        ht = F.tanh(self.xh_to_h(xh))
        return ht

class GRUCell(nn.Module):
    """
    RNN hücresiyle aynı görev, ancak GRU'yu daha ifade gücü yüksek ve
    optimize edilmesi daha kolay kılan biraz daha karmaşık bir yineleme formülü.
    """
    def __init__(self, config):
        super().__init__()
        # girdi, unutma, çıktı, kapı (gate)
        self.xh_to_z = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2)
        self.xh_to_r = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2)
        self.xh_to_hbar = nn.Linear(config.n_embd + config.n_embd2, config.n_embd2)

    def forward(self, xt, hprev):
        # önce gizli durumun bazı kanallarını sıfırlamak için sıfırlama kapısını (reset gate) kullan
        xh = torch.cat([xt, hprev], dim=1)
        r = F.sigmoid(self.xh_to_r(xh))
        hprev_reset = r * hprev
        # aday yeni gizli durum hbar'ı hesapla
        xhr = torch.cat([xt, hprev_reset], dim=1)
        hbar = F.tanh(self.xh_to_hbar(xhr))
        # her kanalın güncellenip güncellenmeyeceğini belirleyen anahtar kapısını (switch gate) hesapla
        z = F.sigmoid(self.xh_to_z(xh))
        # önceki gizli durumu ve yeni aday gizli durumu harmanla
        ht = (1 - z) * hprev + z * hbar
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
        self.block_size = config.block_size
        self.vocab_size = config.vocab_size
        self.start = nn.Parameter(torch.zeros(1, config.n_embd2)) # başlangıç gizli durumu
        self.wte = nn.Embedding(config.vocab_size, config.n_embd) # token gömmeleri tablosu
        if cell_type == 'rnn':
            self.cell = RNNCell(config)
        elif cell_type == 'gru':
            self.cell = GRUCell(config)
        self.lm_head = nn.Linear(config.n_embd2, self.vocab_size)

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()

        # verimlilik için tüm tam sayıları baştan ve tek seferde göm (embed)
        emb = self.wte(idx) # (b, t, n_embd)

        # girdiler üzerinde sırayla ilerle ve her adımda RNN durumunu güncelle
        hprev = self.start.expand((b, -1)) # batch boyutunu genişlet
        hiddens = []
        for i in range(t):
            xt = emb[:, i, :] # (b, n_embd)
            ht = self.cell(xt, hprev) # (b, n_embd2)
            hprev = ht
            hiddens.append(ht)

        # çıktıları çöz (decode)
        hidden = torch.stack(hiddens, 1) # (b, t, n_embd2)
        logits = self.lm_head(hidden)

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None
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
        self.block_size = config.block_size
        self.vocab_size = config.vocab_size
        self.wte = nn.Embedding(config.vocab_size + 1, config.n_embd) # token gömmeleri tablosu
        # yukarıdaki satırdaki +1, girdi dizisinin başlangıcından önceki bir token
        # kodlanırken eklenen özel <BLANK> tokeni içindir
        self.mlp = nn.Sequential(
            nn.Linear(self.block_size * config.n_embd, config.n_embd2),
            nn.Tanh(),
            nn.Linear(config.n_embd2, self.vocab_size)
        )

    def get_block_size(self):
        return self.block_size

    def forward(self, idx, targets=None):

        # önceki 3 kelimenin kelime gömmelerini (word embeddings) topla
        embs = []
        for k in range(self.block_size):
            tok_emb = self.wte(idx) # (b, t, n_embd) şeklinde token gömmeleri
            idx = torch.roll(idx, 1, 1)
            idx[:, 0] = self.vocab_size # özel <BLANK> tokeni
            embs.append(tok_emb)

        # tüm gömmeleri birbirine ekle (concat) ve bir MLP'den geçir
        x = torch.cat(embs, -1) # (b, t, n_embd * block_size)
        logits = self.mlp(x)

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None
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
        n = config.vocab_size
        self.logits = nn.Parameter(torch.zeros((n, n)))

    def get_block_size(self):
        return 1 # bu model bir sonrakini tahmin etmek için yalnızca bir önceki karaktere ihtiyaç duyar

    def forward(self, idx, targets=None):

         # 'ileri besleme (forward pass)', haha
        logits = self.logits[idx]

        # eğer hedefler (targets) verilmişse kaybı (loss) da hesapla
        loss = None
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
    block_size = model.get_block_size()
    for _ in range(max_new_tokens):
        # dizi bağlamı çok uzarsa block_size boyutunda kırpmalıyız
        idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
        # dizideki indeks için logitleri almak üzere modeli ileri besle
        logits, _ = model(idx_cond)
        # son adımdaki logitleri al ve istenen sıcaklığa (temperature) göre ölçekle
        logits = logits[:, -1, :] / temperature
        # isteğe bağlı olarak logitleri yalnızca en iyi k seçenekle sınırla
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('Inf')
        # logitleri (normalize edilmiş) olasılıklara dönüştürmek için softmax uygula
        probs = F.softmax(logits, dim=-1)
        # dağılımdan örnekleme yap veya en olası öğeyi seç
        if do_sample:
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            _, idx_next = torch.topk(probs, k=1, dim=-1)
        # örneklenen indeksi mevcut diziye ekle ve devam et
        idx = torch.cat((idx, idx_next), dim=1)

    return idx

def print_samples(num=10):
    """ modelden örnekler üretir ve çözümlenen (decoded) örnekleri düzgün bir şekilde yazdırır """
    X_init = torch.zeros(num, 1, dtype=torch.long).to(args.device)
    top_k = args.top_k if args.top_k != -1 else None
    steps = train_dataset.get_output_length() - 1 # -1 çünkü zaten <START> tokeni (indeks 0) ile başlıyoruz
    X_samp = generate(model, X_init, steps, top_k=top_k, do_sample=True).to('cpu')
    train_samples, test_samples, new_samples = [], [], []
    for i in range(X_samp.size(0)):
        # örneklenen tam sayıların i'inci satırını python listesi olarak al
        row = X_samp[i, 1:].tolist() # not: baştaki <START> tokenini kırpmamız gerekiyor
        # 0 tokeni <STOP> tokenidir, bu yüzden çıktı dizisini o noktada kırpıyoruz
        crop_index = row.index(0) if 0 in row else len(row)
        row = row[:crop_index]
        word_samp = train_dataset.decode(row)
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
    loader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=0)
    losses = []
    for i, batch in enumerate(loader):
        batch = [t.to(args.device) for t in batch]
        X, Y = batch
        logits, loss = model(X, Y)
        losses.append(loss.item())
        if max_batches is not None and i >= max_batches:
            break
    mean_loss = torch.tensor(losses).mean().item()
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
        self.words = words
        self.chars = chars
        self.max_word_length = max_word_length
        self.stoi = {ch:i+1 for i,ch in enumerate(chars)}
        self.itos = {i:s for s,i in self.stoi.items()} # ters eşleme (inverse mapping)

    def __len__(self):
        return len(self.words)

    def contains(self, word):
        return word in self.words

    def get_vocab_size(self):
        return len(self.chars) + 1 # tüm olası karakterler ve özel 0 tokeni

    def get_output_length(self):
        return self.max_word_length + 1 # <START> tokeni ve ardından kelimeler

    def encode(self, word):
        ix = torch.tensor([self.stoi[w] for w in word], dtype=torch.long)
        return ix

    def decode(self, ix):
        word = ''.join(self.itos[i] for i in ix)
        return word

    def __getitem__(self, idx):
        word = self.words[idx]
        ix = self.encode(word)
        x = torch.zeros(self.max_word_length + 1, dtype=torch.long)
        y = torch.zeros(self.max_word_length + 1, dtype=torch.long)
        x[1:1+len(ix)] = ix
        y[:len(ix)] = ix
        y[len(ix)+1:] = -1 # -1 indeksi etkin olmayan konumlardaki kaybı maskeleyecektir
        return x, y

def create_datasets(input_file):

    # girdi metin dosyasının ön işlenmesi
    with open(input_file, 'r') as f:
        data = f.read()
    words = data.splitlines()
    words = [w.strip() for w in words] # baştaki veya sondaki boşlukları temizle
    words = [w for w in words if w] # boş dizeleri temizle
    chars = sorted(list(set(''.join(words)))) # tüm olası karakterler
    max_word_length = max(len(w) for w in words)
    print(f"veri setindeki örnek sayısı: {len(words)}")
    print(f"maksimum kelime uzunluğu: {max_word_length}")
    print(f"sözlükteki benzersiz karakter sayısı: {len(chars)}")
    print("sözlük (vocabulary):")
    print(''.join(chars))

    # girdi verisini eğitim ve test seti olarak ikiye böl
    test_set_size = min(1000, int(len(words) * 0.1)) # eğitim setinin %10'u veya en fazla 1000 örnek
    rp = torch.randperm(len(words)).tolist()
    train_words = [words[i] for i in rp[:-test_set_size]]
    test_words = [words[i] for i in rp[-test_set_size:]]
    print(f"veri seti {len(train_words)} eğitim örneği ve {len(test_words)} test örneği olarak bölündü")

    # dataset nesnelerine sar
    train_dataset = CharDataset(train_words, chars, max_word_length)
    test_dataset = CharDataset(test_words, chars, max_word_length)

    return train_dataset, test_dataset

class InfiniteDataLoader:
    """
    bu gerçekten derme çatma (hacky) bir yöntem ve bundan gurur duymuyorum, ama PyTorch'ta
    sadece sonsuz bir dataloader oluşturmanın daha iyi bir yolu yok gibi görünüyor?
    """

    def __init__(self, dataset, **kwargs):
        train_sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=int(1e10))
        self.train_loader = DataLoader(dataset, sampler=train_sampler, **kwargs)
        self.data_iter = iter(self.train_loader)

    def next(self):
        try:
            batch = next(self.data_iter)
        except StopIteration: # bu teknik olarak yalnızca 1e10 örnekten sonra gerçekleşir... (yani neredeyse hiçbir zaman)
            self.data_iter = iter(self.train_loader)
            batch = next(self.data_iter)
        return batch

# -----------------------------------------------------------------------------
if __name__ == '__main__':

    # komut satırı argümanlarını ayrıştır
    parser = argparse.ArgumentParser(description="Make More")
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
    args = parser.parse_args()
    print(vars(args))

    # sistem başlangıç ayarları
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.work_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=args.work_dir)

    # veri setlerini başlat
    train_dataset, test_dataset = create_datasets(args.input_file)
    vocab_size = train_dataset.get_vocab_size()
    block_size = train_dataset.get_output_length()
    print(f"veri seti tarafından belirlenen değerler: {vocab_size=}, {block_size=}")

    # modeli başlat
    config = ModelConfig(vocab_size=vocab_size, block_size=block_size,
                       n_layer=args.n_layer, n_head=args.n_head,
                       n_embd=args.n_embd, n_embd2=args.n_embd2)
    if args.type == 'transformer':
        model = Transformer(config)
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.99), eps=1e-8)

    # veri yükleyiciyi (dataloader) başlat
    batch_loader = InfiniteDataLoader(train_dataset, batch_size=args.batch_size, pin_memory=True, num_workers=args.num_workers)

    # eğitim döngüsü
    best_loss = None
    step = 0
    while True:

        t0 = time.time()

        # sonraki yığını (batch) al, cihaza gönder ve girdi ile hedef olarak ayır
        batch = batch_loader.next()
        batch = [t.to(args.device) for t in batch]
        X, Y = batch

        # modele besle
        logits, loss = model(X, Y)

        # gradyanı hesapla, ağırlıkları güncelle
        model.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # GPU üzerindeki tüm CUDA işlemlerinin bitmesini bekle, ardından geçen iterasyon süresini hesapla
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        t1 = time.time()

        # günlükleme (logging)
        if step % 10 == 0:
            print(f"adım {step} | kayıp {loss.item():.4f} | adım süresi {(t1-t0)*1000:.2f}ms")

        # modeli değerlendir
        if step > 0 and step % 500 == 0:
            train_loss = evaluate(model, train_dataset, batch_size=100, max_batches=10)
            test_loss  = evaluate(model, test_dataset,  batch_size=100, max_batches=10)
            writer.add_scalar("Loss/train", train_loss, step)
            writer.add_scalar("Loss/test", test_loss, step)
            writer.flush()
            print(f"adım {step} eğitim kaybı: {train_loss} test kaybı: {test_loss}")
            # iyileşme varsa modeli diske kaydet
            if best_loss is None or test_loss < best_loss:
                out_path = os.path.join(args.work_dir, "model.pt")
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


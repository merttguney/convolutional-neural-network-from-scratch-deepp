"""
CNN From Scratch — NumPy
Mimari: Input(3,32,32) → Conv1(8) → ReLU → Pool → Conv2(16) → ReLU → Pool → FC(64) → FC(1)
"""
import numpy as np
import os
from PIL import Image



# KATMAN 1: VERİ YÜKLEME
# Görselleri diskten okur, 32x32'ye küçültür, [0,1] normalize eder
# draft() ile JPEG'i küçük çözünürlükte decode eder (hız için)
# İlk yüklemeden sonra .npz cache'e kaydeder
# Data augmentation: yatay çevirme ile veriyi 2x'e çıkarır


def load_images(folder, label, size=32, max_count=300):
    """Klasördeki görselleri okur, 32x32'ye küçültüp (C,H,W) formatında döndürür."""
    images, labels = [], []
    files = [f for f in os.listdir(folder) if f.endswith(('.jpg', '.jpeg', '.png'))][:max_count]
    for i, fname in enumerate(files):
        try:
            img = Image.open(os.path.join(folder, fname))
            img.draft('RGB', (size, size))       # JPEG'i küçük decode et (2000px yerine ~256px)
            img = img.convert('RGB').resize((size, size))
            arr = np.array(img, dtype=np.float64) / 255.0
            images.append(arr.transpose(2, 0, 1)) # (H,W,C) → (C,H,W) channels-first
            labels.append(label)
            if (i + 1) % 100 == 0:
                print(f"    {i+1}/{len(files)}", flush=True)
        except Exception:
            continue
    return images, labels


def load_dataset(base, size=32, max_per_class=300):
    """Train/Test verilerini yükler. Varsa cache'ten okur, yoksa yükleyip cache'e kaydeder."""
    cache = os.path.join(base, f"cache_{size}_{max_per_class}.npz")
    if os.path.exists(cache):
        data = np.load(cache)
        print("  Cache'ten yuklendi.")
        return (data["X_train"], data["Y_train"]), (data["X_test"], data["Y_test"])

    splits = {}
    for split in ["Train", "Test"]:
        images, labels = [], []
        for cls, lbl in [("nevus", 0), ("melanoma", 1)]:
            folder = os.path.join(base, split, cls)
            if not os.path.isdir(folder):
                continue
            imgs, lbls = load_images(folder, lbl, size, max_per_class)
            images.extend(imgs)
            labels.extend(lbls)
            print(f"  {split}/{cls}: {len(imgs)}")

        idx = np.random.permutation(len(images))
        X = np.array(images, dtype=np.float64)[idx]
        Y = np.array(labels, dtype=np.float64)[idx].reshape(1, -1)
        splits[split] = (X, Y)

    np.savez(cache, X_train=splits["Train"][0], Y_train=splits["Train"][1],
             X_test=splits["Test"][0], Y_test=splits["Test"][1])
    print("  Cache kaydedildi.")
    return splits["Train"], splits["Test"]


def augment(X, Y):
    """Yatay çevirme ile veriyi 2x'e çıkarır — küçük veri setinde overfitting'i azaltır."""
    X_flip = X[:, :, :, ::-1]           # yatay ayna (sol↔sağ).    ??????????????  Bu kısım emre hocaya atılacak. 
    X_aug = np.concatenate([X, X_flip])
    Y_aug = np.concatenate([Y, Y], axis=1)
    idx = np.random.permutation(X_aug.shape[0])
    return X_aug[idx], Y_aug[:, idx]



# KATMAN 2: AKTİVASYON FONKSİYONLARI
# Ağa non-linearity katar — aktivasyon olmazsa tüm katmanlar
# tek bir lineer dönüşüme eşittir, karmaşık desen öğrenemez
#
# Sigmoid: çıkışı 0-1 arasına sıkıştırır, türev max=0.25
#          → derin ağlarda vanishing gradient sorunu
# ReLU:    negatif→0, pozitif→olduğu gibi, türev=1
#          → gradient korunur, derin ağlar için ideal
# Tanh:    çıkışı -1,+1 arasına sıkıştırır, türev max=1
#          → sigmoid'den iyi ama ReLU'dan kötü


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def sigmoid_deriv(z):
    s = sigmoid(z)
    return s * (1 - s)       # max 0.25 (z=0'da). Gradyanın kaybolması dediğimiz problemin sebebi.

def relu(z):
    return np.maximum(0, z)

def relu_deriv(z):
    return (z > 0).astype(np.float64)  # pozitifse 1, negatifse 0

def tanh_fn(z):
    return np.tanh(z)

def tanh_deriv(z):
    return 1 - np.tanh(z) ** 2

ACTIVATIONS = {
    "relu": (relu, relu_deriv),
    "tanh": (tanh_fn, tanh_deriv),
    "sigmoid": (sigmoid, sigmoid_deriv),
}



# KATMAN 3: im2col / col2im
# Konvolüsyonu matris çarpımına çevirir
# 4 iç içe döngü yerine tek np.dot → çok daha hızlı
#
# im2col: görüntüdeki her 3x3 bölgeyi bir satıra dizer
#         (N,C,H,W) → (N*H_out*W_out, C*k*k) matris
# col2im: im2col'un tersi, geri yayılımda kullanılır
#         aynı piksel birden fazla bölgede kullanıldığı için += ile toplanır


######## !!!! Tensor çarpımları araştırılacak. GPU'da bu işler nasıl dönüyor?

def im2col(X, k):
    """
    Görüntüdeki her kxk bölgeyi bir satıra dizer.
    Böylece konvolüsyon, tek bir matris çarpımına dönüşür (4 döngü yerine np.dot).
    Çıktı: (N*Ho*Wo, C*k*k) matris — her satır bir kxk bölge.
    """
    N, C, H, W = X.shape
    Ho, Wo = H - k + 1, W - k + 1                # Çıkış boyutu (stride=1, pad=0)
    cols = np.zeros((N * Ho * Wo, C * k * k), dtype=X.dtype)
    ci = 0
    for i in range(k):
        for j in range(k):
            # Her (i,j) pozisyonundaki pikselleri al ve sütuna yerleştir
            cols[:, ci:ci+C] = X[:, :, i:i+Ho, j:j+Wo].transpose(0, 2, 3, 1).reshape(-1, C)
            ci += C
    return cols


def col2im(cols, shape, k):
    """
    im2col'un tersi — geri yayılımda gradient'i orijinal boyuta geri toplar.
    Aynı piksel birden fazla kxk bölgede kullanıldığı için += ile toplanır.
    """
    N, C, H, W = shape
    Ho, Wo = H - k + 1, W - k + 1
    out = np.zeros(shape, dtype=cols.dtype)
    ci = 0
    for i in range(k):
        for j in range(k):
            # Sütundaki gradient'leri orijinal piksel konumlarına geri topla
            out[:, :, i:i+Ho, j:j+Wo] += cols[:, ci:ci+C].reshape(N, Ho, Wo, C).transpose(0, 3, 1, 2)
            ci += C
    return out



# KATMAN 4: AĞIRLIK BAŞLATMA (He Initialization)
# W ~ N(0, √(2/n_in))
# ReLU girdilerin yarısını sıfırlar → varyans düşer
# He init bu kaybı telafi eder, ağ baştan stabil başlar


def init_params():
    """
    He Initialization ile tüm katmanların ağırlıklarını oluşturur.
    He init: std = sqrt(2 / fan_in) → ReLU'nun yuttuğu varyansı telafi eder.
    Neden 2? ReLU girdinin yarısını (negatif kısım) sıfırlıyor, bu kayıp 2 çarpanıyla düzeltilir.
    """
    np.random.seed(42)                     # Tekrarlanabilirlik için sabit seed.     => Arkasındaki yapıya bakılabilir. Normal dağılımla ilgili
    def he(shape):
        return np.random.randn(*shape) * np.sqrt(2.0 / np.prod(shape[1:]))
    return {
        "W_c1": he((8, 3, 3, 3)),    "b_c1": np.zeros((8, 1, 1)),    # Conv1: 8 filtre, 3 kanal, 3x3
        "W_c2": he((16, 8, 3, 3)),   "b_c2": np.zeros((16, 1, 1)),   # Conv2: 16 filtre, 8 kanal, 3x3
        "W_f1": he((64, 576)),        "b_f1": np.zeros((64, 1)),      # FC1: 576→64 (özellikleri özetle)
        "W_f2": he((1, 64)),          "b_f2": np.zeros((1, 1)),       # FC2: 64→1 (ikili sınıflandırma)
    }



# KATMAN 5: CONVOLUTİON (Evrişim)
# Filtre görüntü üzerinde kayar, her pozisyonda çarpıp toplar
# "Bu bölgede kenar/doku/desen var mı?" sorusunu sorar
# Çıkış boyutu: H_out = H - K + 1 (stride=1, pad=0)
#
# Forward:  im2col ile matrise çevir → filtrelerle çarp → bias ekle
# Backward: dW = hata × girdi (filtre ne kadar değişmeli)
#           db = hataların toplamı
#           dX = hata × filtre (önceki katmana ne kadar hata gitmeli)


def conv_forward(X, W, b):
    """
    Konvolüsyon ileri geçişi:
      1. im2col ile görüntüyü matrise çevir
      2. Filtrelerle matris çarpımı yap (tüm konvolüsyon tek dot'ta)
      3. Bias ekle
    """
    N, C, H, Wi = X.shape                    # N=batch, C=kanal, H/W=boyut
    F, k = W.shape[0], W.shape[2]            # F=filtre sayısı, k=filtre boyutu (3x3)
    Ho, Wo = H - k + 1, Wi - k + 1           # Çıkış boyutu: padding yok, stride=1
    cols = im2col(X, k)                       # Görüntüyü sütun matrisine çevir
    # Filtrelerle çarp → 4D'ye dönüştür → (N, F, Ho, Wo) formatına getir → bias ekle
    out = cols.dot(W.reshape(F, -1).T).reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)
    out += b[np.newaxis]                      # Her filtreye kendi bias'ını ekle
    return out, (X, W, cols)                  # Cache: backward için sakla


def conv_backward(dout, cache):
    """
    Konvolüsyon geri geçişi — 3 gradyan hesaplanır:
      dW: Filtre gradyanı → filtre ne kadar değişmeli?
      db: Bias gradyanı  → tüm pozisyonlardaki hataların toplamı
      dX: Girdi gradyanı → bir önceki katmana gönderilecek hata
    """
    X, W, cols = cache
    N, F, k = X.shape[0], W.shape[0], W.shape[2]
    df = dout.transpose(0, 2, 3, 1).reshape(-1, F)   # Hatayı düzleştir (im2col formatına çevir)
    dW = df.T.dot(cols).reshape(W.shape) / N          # Filtre gradyanı: hata × girdi
    db = dout.sum(axis=(0, 2, 3)).reshape(F, 1, 1) / N  # Bias gradyanı: hataların toplamı
    dX = col2im(df.dot(W.reshape(F, -1)), X.shape, k)   # Girdi gradyanı: hata × filtre (col2im ile geri topla)
    return dX, dW, db



# KATMAN 6: MAX POOLING
# 2x2 bölgeden en büyük değeri seçer → boyut yarıya düşer
# Öğrenilen parametre YOK — sadece mekanik işlem
#
# Amaç: boyut küçültme, translation invariance, overfitting azaltma
# Backprop: gradient sadece max olan elemana gider, diğerleri 0 alır
#           bu yüzden forward'da max pozisyonunu mask'ta saklarız


def pool_forward(X):
    """
    2×2 Max Pooling — her 2×2 bölgeden en büyük değeri seçer.
    Boyutu yarıya düşürür: (H,W) → (H/2, W/2)
    Öğrenilen parametre yok — tamamen mekanik işlem.
    """
    N, C, H, W = X.shape
    Ho, Wo = H // 2, W // 2
    blocks = X[:, :, :Ho*2, :Wo*2].reshape(N, C, Ho, 2, Wo, 2)  # 2x2 bloklara böl
    out = blocks.max(axis=(3, 5))                                  # Her bloktan max değeri al
    mask = (blocks == out[:, :, :, np.newaxis, :, np.newaxis])     # Max konumlarını sakla (backward için)
    return out, (X.shape, mask)


def pool_backward(dout, cache):
    """
    Pooling geri geçişi:
    Gradyan sadece forward'da MAX seçilen pozisyona gider.
    Diğer 3 pozisyon 0 gradyan alır (katkıları olmadığı için).
    """
    shape, mask = cache
    N, C, Ho, Wo = dout.shape
    dx = np.zeros(shape, dtype=dout.dtype)
    # Gradyanı mask ile çarp → sadece max olan elemana ilet
    dx[:, :, :Ho*2, :Wo*2] = (dout[:, :, :, np.newaxis, :, np.newaxis] * mask).reshape(N, C, Ho*2, Wo*2)
    return dx



# KATMAN 7: FORWARD PROPAGATION (İleri Yayılım)
# Veri girişten çıkışa doğru katman katman ilerler
# Her katmanın ara değerleri cache'e kaydedilir (backprop için)
#
# Akış: Conv1 → ReLU → Pool → Conv2 → ReLU → Pool
#       → Flatten(576) → FC1(64) → ReLU → FC2(1) → Sigmoid


def forward(X, p, act="relu"):
    """
    Tüm ağın ileri geçişi — girişten çıkışa katman katman ilerler.
    Her katmanın ara değerleri cache'e kaydedilir (backward için lazım).
    """
    fn = ACTIVATIONS[act][0]              # Seçilen aktivasyon fonksiyonu (relu/tanh/sigmoid)
    c = {}                                 # Cache: backward'da kullanılacak ara değerler

    # === ÖZELLİK ÇIKARMA AŞAMASI ===

    # Conv Blok 1: (N,3,32,32) → conv → (N,8,30,30) → relu → pool → (N,8,15,15)
    Z1, c["c1"] = conv_forward(X, p["W_c1"], p["b_c1"])   # 8 filtre ile konvolüsyon
    A1 = fn(Z1)                                             # Aktivasyon (non-linearity ekle)
    P1, c["p1"] = pool_forward(A1)                          # 2x2 pooling → boyut yarıya

    # Conv Blok 2: (N,8,15,15) → conv → (N,16,13,13) → relu → pool → (N,16,6,6)
    Z2, c["c2"] = conv_forward(P1, p["W_c2"], p["b_c2"])  # 16 filtre ile daha derin özellikler
    A2 = fn(Z2)
    P2, c["p2"] = pool_forward(A2)

    # === SINIFLANDIRMA AŞAMASI ===

    flat = P2.reshape(P2.shape[0], -1).T   # 3D → 1D: (N,16,6,6) → (576, N)
    Z3 = p["W_f1"] @ flat + p["b_f1"]     # FC1: 576 → 64 (özellikleri özetle)
    A3 = fn(Z3)                             # Aktivasyon
    Z4 = p["W_f2"] @ A3 + p["b_f2"]       # FC2: 64 → 1 (tek skor)
    out = sigmoid(Z4)                       # Sigmoid: skoru 0-1 olasılığa çevir

    c.update(Z1=Z1, Z2=Z2, Z3=Z3, P1=P1, P2=P2, flat=flat, A3=A3)
    return out, c



# KATMAN 8: BACKWARD PROPAGATION (Geri Yayılım) + L2 REGULARİZASYON
# Çıkıştan girişe doğru her katmanda gradient hesaplanır
# Zincir kuralı (chain rule): her katman kendi türevini çarpıp geriye iletir
# L2 regularization: gradient'e λ·W eklenir → büyük ağırlıklar cezalandırılır
#
# FC katmanları: ANN ile aynı — dZ = hata × aktivasyon_türevi
# Flatten geri: gradient'i 1D'den 3D'ye reshape et
# Pool geri:    gradient sadece max elemana gider (mask ile)
# Conv geri:    dW = hata × girdi, dX = hata × filtre (col2im ile)


def backward(out, Y, p, c, act="relu", lam=0.001):
    """
    Tüm ağın geri yayılımı — çıkıştan girişe her katmanın gradient'ini hesaplar.
    Zincir kuralı (chain rule): her katman kendi türevini çarpıp geriye iletir.
    L2 regularization: gradient'e λ·W eklenir → büyük ağırlıkları cezalandırır.
    """
    df = ACTIVATIONS[act][1]               # Seçilen aktivasyonun türev fonksiyonu
    g = {}                                  # Gradient sözlüğü (optimizer'a verilecek)
    m = Y.shape[1]                          # Batch boyutu (ortalamalama için)

    # === FC KATMANLARI GERİ (ANN ile aynı mantık) ===

    # FC2: çıkış hatası. BCE + Sigmoid birleşiminde türev basitleşir: dZ = tahmin - gerçek
    dZ4 = out - Y                                                  # Tahmin hatası
    g["dW_f2"] = (1/m) * dZ4 @ c["A3"].T + lam * p["W_f2"]      # Ağırlık gradyanı + L2 ceza
    g["db_f2"] = (1/m) * dZ4.sum(axis=1, keepdims=True)          # Bias gradyanı

    # FC1: hatayı geriye taşı (W^T ile), aktivasyon türevi ile çarp
    dZ3 = (p["W_f2"].T @ dZ4) * df(c["Z3"])                      # Hatayı geri taşı × aktivasyon türevi
    g["dW_f1"] = (1/m) * dZ3 @ c["flat"].T + lam * p["W_f1"]    # Ağırlık gradyanı + L2 ceza
    g["db_f1"] = (1/m) * dZ3.sum(axis=1, keepdims=True)

    # === FLATTEN GERİ: 1D gradient'i 3D conv boyutuna geri çevir ===
    dP2 = (p["W_f1"].T @ dZ3).T.reshape(c["P2"].shape)

    # === CONV KATMANLARI GERİ ===

    # Conv Blok 2: pool geri → aktivasyon türevi → conv geri
    dZ2 = pool_backward(dP2, c["p2"]) * df(c["Z2"])               # Gradient sadece max'a gider × türev
    dP1, g["dW_c2"], g["db_c2"] = conv_backward(dZ2, c["c2"])
    g["dW_c2"] += lam * p["W_c2"]                                  # L2 regularization

    # Conv Blok 1: pool geri → aktivasyon türevi → conv geri
    dZ1 = pool_backward(dP1, c["p1"]) * df(c["Z1"])
    _, g["dW_c1"], g["db_c1"] = conv_backward(dZ1, c["c1"])
    g["dW_c1"] += lam * p["W_c1"]                                  # L2 regularization

    return g



# KATMAN 9: LOSS FONKSİYONU (Binary Cross Entropy)
# Modelin tahminini gerçek etiketle karşılaştırır
# y=1, tahmin=0.9 → loss düşük (doğru tahmin)
# y=1, tahmin=0.1 → loss yüksek (yanlış tahmin)


def bce_loss(Y, A):
    """
    Binary Cross Entropy — modelin tahminini gerçek etiketle karşılaştırır.
    y=1, tahmin=0.9 → loss düşük (doğru tahmin, -log(0.9) = 0.10)
    y=1, tahmin=0.1 → loss yüksek (yanlış tahmin, -log(0.1) = 2.30)
    """
    A = np.clip(A, 1e-8, 1 - 1e-8)       # log(0) hatası önle
    return -(1/Y.shape[1]) * np.sum(Y * np.log(A) + (1 - Y) * np.log(1 - A))



# KATMAN 10: OPTİMİZERLAR
# Gradient'ler hesaplandıktan sonra ağırlıkları günceller
#
# Momentum: önceki adımların yönünü hatırlar
#   v = β·v + (1-β)·gradient     → zig-zag azalır, düz yolda hızlanır
#   θ = θ - lr·v
#
# Adam: Momentum + her parametre için ayrı learning rate + bias düzeltme
#   v = β1·v + (1-β1)·gradient   → 1. moment (yön ortalaması)
#   s = β2·s + (1-β2)·gradient²  → 2. moment (salınım büyüklüğü)
#   Çok salınan parametreye küçük adım, az salınana büyük adım


def zero_state(p):
    """Optimizer'ın hafıza değişkenlerini (velocity/momentum) sıfırdan başlatır."""
    return {k: np.zeros_like(v) for k, v in p.items()}


def momentum_step(p, g, vel, lr=0.01, beta=0.9):
    """
    SGD + Momentum: önceki adımların yönünü hatırlar.
    v = β·v + (1-β)·gradient  → zig-zag azalır, düz yolda hızlanır
    θ = θ - lr·v              → parametreyi güncelle
    """
    for k in p:
        dk = "d" + k
        if dk in g:
            vel[k] = beta * vel[k] + (1 - beta) * g[dk]   # Hız güncelle (yön ortalaması)
            p[k] -= lr * vel[k]                             # Parametreyi güncelle


def adam_step(p, g, v, s, t, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
    """
    Adam optimizer: Momentum + her parametre için adaptif learning rate.
    v = 1. moment (yön ortalaması) → hangi yöne gidiyoruz?
    s = 2. moment (salınım büyüklüğü) → ne kadar salınıyor?
    Çok salınan parametreye küçük adım, az salınana büyük adım atar.
    """
    for k in p:
        dk = "d" + k
        if dk in g:
            v[k] = b1 * v[k] + (1 - b1) * g[dk]          # 1. moment: yön ortalaması
            s[k] = b2 * s[k] + (1 - b2) * g[dk]**2        # 2. moment: salınım büyüklüğü
            vc = v[k] / (1 - b1**t)                         # Bias düzeltme (ilk adımlarda sapma önle)
            sc = s[k] / (1 - b2**t)                         # Bias düzeltme
            p[k] -= lr * vc / (np.sqrt(sc) + eps)           # Adaptif güncelleme



# KATMAN 11: EĞİTİM DÖNGÜSÜ
# Mini-batch: veriyi 32'lik gruplara böl
# Her batch için: forward → loss → backward → optimizer
# Learning rate decay: her 10 epoch'ta lr yarıya düşer
# Her epoch sonunda accuracy hesapla ve yazdır


def train(X, Y, epochs=20, bs=32, lr=0.001, opt="adam", act="relu"):
    """
    Mini-batch eğitim döngüsü.
    Her batch için: forward → loss hesapla → backward → optimizer ile güncelle.
    Learning rate decay: her 10 epoch'ta lr yarıya düşer (hassas ayar için).
    """
    p = init_params()                      # Ağırlıkları He init ile başlat
    N = X.shape[0]                         # Toplam örnek sayısı
    nb = N // bs                           # Batch sayısı (1200 / 32 = 37)

    # Optimizer hafıza değişkenlerini başlat
    if opt == "adam":
        v, s = zero_state(p), zero_state(p)   # v=momentum, s=RMSProp
    else:
        vel = zero_state(p)                     # vel=momentum hızı

    t = 0
    for ep in range(epochs):
        cur_lr = lr * (0.5 ** (ep // 10))  # LR decay: ep 0-9→lr, 10-19→lr/2, 20-29→lr/4

        idx = np.random.permutation(N)     # Veriyi rastgele karıştır (her epoch)
        Xs, Ys = X[idx], Y[:, idx]
        loss = 0

        for b in range(nb):
            xb = Xs[b*bs:(b+1)*bs]         # Mini-batch al (32 örnek)
            yb = Ys[:, b*bs:(b+1)*bs]
            out, cache = forward(xb, p, act)   # İleri geçiş → tahmin
            loss += bce_loss(yb, out)           # Loss hesapla
            g = backward(out, yb, p, cache, act)  # Geri yayılım → gradyanlar
            t += 1
            if opt == "adam":
                adam_step(p, g, v, s, t, cur_lr)   # Ağırlıkları güncelle
            else:
                momentum_step(p, g, vel, cur_lr)

        loss /= nb                         # Ortalama epoch loss
        acc_out, _ = forward(X[:200], p, act)
        acc = np.mean((acc_out > 0.5).astype(int) == Y[:, :200])
        print(f"  Epoch {ep+1:>2}/{epochs} | Loss: {loss:.4f} | Acc: {acc*100:.1f}%")

    return p


def predict(X, p, act="relu"):
    """Eğitilmiş model ile tahmin yapar — 0.5 eşiğiyle sınıflandırır."""
    out, _ = forward(X, p, act)
    return (out > 0.5).astype(int), out



# KATMAN 12: DENEY — AKTİVASYON KARŞILAŞTIRMASI
# Aynı mimari, aynı veri, farklı aktivasyon fonksiyonu
# Beklenti: ReLU > Tanh > Sigmoid (vanishing gradient nedeniyle)


def experiment(X_tr, Y_tr, X_te, Y_te):
    """ReLU, Tanh, Sigmoid ile aynı ağı eğitip sonuçları karşılaştırır."""
    print("\n=== AKTIVASYON KARSILASTIRMASI ===")
    for act in ["relu", "tanh", "sigmoid"]:
        print(f"\n[{act.upper()}]")
        p = train(X_tr, Y_tr, epochs=20, act=act)
        preds, _ = predict(X_te, p, act)
        print(f"  Test Acc: {np.mean(preds == Y_te)*100:.1f}%")



# MAIN


if __name__ == "__main__":
    print("CNN — Melanoma vs Nevus\n")
    np.random.seed(42)

    print("Veri yukleniyor...")
    (X_tr, Y_tr), (X_te, Y_te) = load_dataset("data", size=32, max_per_class=300)
    print(f"  Train: {X_tr.shape[0]}, Test: {X_te.shape[0]}")

    print("  Augmentation uygulaniyor...")
    X_tr, Y_tr = augment(X_tr, Y_tr)
    print(f"  Augmented Train: {X_tr.shape[0]}\n")

    print("Egitim (Adam, ReLU):")
    params = train(X_tr, Y_tr, epochs=30)

    preds, probs = predict(X_te, params)
    print(f"\nTest Accuracy: {np.mean(preds == Y_te)*100:.1f}%\n")

    for i in range(min(10, X_te.shape[0])):
        real = "Melanoma" if Y_te[0, i] == 1 else "Nevus"
        pred = "Melanoma" if preds[0, i] == 1 else "Nevus"
        print(f"  {real:<10} -> {pred:<10} (p={probs[0, i]:.3f})")

    experiment(X_tr, Y_tr, X_te, Y_te)
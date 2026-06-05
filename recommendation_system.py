"""
Oneri Sistemlerinde Matris Ayrisimlari
=======================================
Linear Cebir Final Odevi - Yazilim Muhendisligi
MovieLens-100K uzerinde SVD, MF-SGD ve NMF uygulamasi

Gereksinimler:
    pip install numpy scipy scikit-learn pandas matplotlib seaborn requests
"""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.decomposition import NMF
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import time

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================
# 1. VERİ YÜKLEME
# ============================================================

def load_movielens():
    """MovieLens-100K veri setini yukle (veya ornek veri uret)."""
    try:
        url = "https://raw.githubusercontent.com/ashukla95/MovieLens-Dataset-100K/master/u.data"
        df = pd.read_csv(url, sep='\t', names=['user_id','item_id','rating','timestamp'])
        print(f"MovieLens-100K yuklendi: {len(df)} derecelendirme")
    except Exception:
        print("URL erisimi basarisiz — sentetik veri uretiliyor...")
        np.random.seed(42)
        n_users, n_items, n_ratings = 943, 1682, 100000
        user_ids = np.random.randint(1, n_users+1, n_ratings)
        item_ids = np.random.randint(1, n_items+1, n_ratings)
        # Gizli etken yapisi ile gercekci puanlar uret
        U_true = np.random.normal(0, 1, (n_users+1, 10))
        V_true = np.random.normal(0, 1, (n_items+1, 10))
        ratings = np.clip(
            np.array([U_true[u].dot(V_true[i]) for u, i in zip(user_ids, item_ids)]) + 3,
            1, 5
        ).round().astype(int)
        df = pd.DataFrame({'user_id': user_ids, 'item_id': item_ids,
                           'rating': ratings, 'timestamp': 0})
        df = df.drop_duplicates(['user_id','item_id'])
        print(f"Sentetik veri uretildi: {len(df)} derecelendirme")
    return df


def build_rating_matrix(df):
    """Kullanici-urun derecelendirme matrisi olustur."""
    n_users = df['user_id'].max()
    n_items = df['item_id'].max()
    R = np.zeros((n_users, n_items))
    for row in df.itertuples():
        R[row.user_id - 1, row.item_id - 1] = row.rating
    sparsity = 1 - (R > 0).sum() / (n_users * n_items)
    print(f"\nMatris boyutu : {n_users} x {n_items}")
    print(f"Seyreklik     : %{sparsity*100:.1f}")
    print(f"Gozlem sayisi : {(R > 0).sum()}")
    return R


# ============================================================
# 2. SVD TABANLI MODEL (Truncated SVD)
# ============================================================

class SVDModel:
    """Truncated SVD ile isbirlikci filtreleme."""

    def __init__(self, k=50):
        self.k = k
        self.U = self.sigma = self.Vt = None
        self.user_mean = None

    def fit(self, R):
        # Kullanici ortalamalarini cikart (mean-centering)
        self.user_mean = np.true_divide(R.sum(1), (R != 0).sum(1) + 1e-9)
        R_centered = R.copy()
        mask = R != 0
        for i in range(R.shape[0]):
            R_centered[i, mask[i]] -= self.user_mean[i]

        # SVD uygula
        self.U, self.sigma, self.Vt = svds(R_centered, k=self.k)
        # Tekil degerleri azalan siraya diz
        idx = np.argsort(self.sigma)[::-1]
        self.U = self.U[:, idx]
        self.sigma = self.sigma[idx]
        self.Vt = self.Vt[idx, :]
        return self

    def predict(self, user_id, item_id):
        r_hat = self.U[user_id].dot(np.diag(self.sigma)).dot(self.Vt[:, item_id])
        return np.clip(r_hat + self.user_mean[user_id], 1, 5)

    def predict_all(self):
        R_hat = self.U.dot(np.diag(self.sigma)).dot(self.Vt)
        for i in range(R_hat.shape[0]):
            R_hat[i] += self.user_mean[i]
        return np.clip(R_hat, 1, 5)


# ============================================================
# 3. MF-SGD (Matrix Factorization - Stochastic Gradient Descent)
# ============================================================

class MFModel:
    """Stokastik Gradyan Inisi ile Matris Carpanlara Ayirma."""

    def __init__(self, k=50, lr=0.005, reg=0.1, n_epochs=20, verbose=True):
        self.k = k
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.verbose = verbose
        self.P = self.Q = None
        self.b_u = self.b_i = self.mu = None

    def fit(self, R):
        n_users, n_items = R.shape
        self.mu = R[R > 0].mean()

        # Rasgele baslatma
        self.P = np.random.normal(0, 0.1, (n_users, self.k))
        self.Q = np.random.normal(0, 0.1, (n_items, self.k))
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)

        # Gozlemlenen (i,j) indekslerini al
        users, items = np.where(R > 0)
        indices = list(zip(users, items))

        train_losses = []
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            total_loss = 0.0
            for u, i in indices:
                r_hat = (self.mu + self.b_u[u] + self.b_i[i]
                         + self.P[u].dot(self.Q[i]))
                e = R[u, i] - r_hat
                total_loss += e ** 2

                # Gradyan guncellemeleri
                self.b_u[u] += self.lr * (e - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (e - self.reg * self.b_i[i])
                self.P[u]   += self.lr * (e * self.Q[i] - self.reg * self.P[u])
                self.Q[i]   += self.lr * (e * self.P[u] - self.reg * self.Q[i])

            rmse = np.sqrt(total_loss / len(indices))
            train_losses.append(rmse)
            if self.verbose and (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1:>2}/{self.n_epochs}  Train RMSE: {rmse:.4f}")

        self.train_losses = train_losses
        return self

    def predict(self, u, i):
        r_hat = self.mu + self.b_u[u] + self.b_i[i] + self.P[u].dot(self.Q[i])
        return np.clip(r_hat, 1, 5)

    def predict_all(self):
        R_hat = self.mu + self.b_u[:, None] + self.b_i[None, :] + self.P.dot(self.Q.T)
        return np.clip(R_hat, 1, 5)


# ============================================================
# 4. NMF TABANLI MODEL
# ============================================================

class NMFModel:
    """Non-negative Matris Factorization tabanli oneri sistemi."""

    def __init__(self, k=50, max_iter=200):
        self.k = k
        self.max_iter = max_iter
        self.W = self.H = None
        self.rating_min = self.rating_max = None

    def fit(self, R):
        self.rating_min = R[R > 0].min()
        self.rating_max = R[R > 0].max()
        # Sifir olmayan degerleri en kucuk derecelendirme ile doldur
        R_filled = R.copy()
        R_filled[R_filled == 0] = self.rating_min
        # [0,1] araligina normalize et
        R_norm = (R_filled - self.rating_min) / (self.rating_max - self.rating_min)
        nmf = NMF(n_components=self.k, max_iter=self.max_iter, random_state=42)
        self.W = nmf.fit_transform(R_norm)
        self.H = nmf.components_
        return self

    def predict_all(self):
        R_hat_norm = self.W.dot(self.H)
        R_hat = R_hat_norm * (self.rating_max - self.rating_min) + self.rating_min
        return np.clip(R_hat, 1, 5)


# ============================================================
# 5. DEĞERLENDİRME FONKSİYONLARI
# ============================================================

def evaluate(R_true, R_pred, mask_test):
    """RMSE ve MAE hesapla."""
    users, items = np.where(mask_test)
    y_true = R_true[users, items]
    y_pred = np.clip(R_pred[users, items], 1, 5)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    return rmse, mae


def train_test_split_matrix(R, test_ratio=0.2):
    """Matris uzerinde egitim/test bolumu."""
    R_train = R.copy()
    mask_test = np.zeros_like(R, dtype=bool)
    users, items = np.where(R > 0)
    n_test = int(len(users) * test_ratio)
    test_idx = np.random.choice(len(users), n_test, replace=False)
    for idx in test_idx:
        u, i = users[idx], items[idx]
        R_train[u, i] = 0
        mask_test[u, i] = True
    return R_train, mask_test


# ============================================================
# 6. DENEY: GIZLI BOYUT ANALİZİ
# ============================================================

def experiment_latent_dims(R_train, R_true, mask_test):
    """Farkli k degerlerinde MF-SGD performansini olc."""
    print("\n--- Gizli Boyut Analizi (MF-SGD) ---")
    k_values = [10, 20, 50, 100, 200]
    results = []
    for k in k_values:
        t0 = time.time()
        model = MFModel(k=k, n_epochs=15, verbose=False)
        model.fit(R_train)
        R_hat = model.predict_all()
        rmse, mae = evaluate(R_true, R_hat, mask_test)
        elapsed = time.time() - t0
        results.append({'k': k, 'RMSE': rmse, 'MAE': mae, 'Sure(sn)': round(elapsed,1)})
        print(f"  k={k:>3}  RMSE={rmse:.4f}  MAE={mae:.4f}  Sure={elapsed:.1f}s")
    return pd.DataFrame(results)


# ============================================================
# 7. DENEY: YONTEM KARŞILAŞTIRMASI
# ============================================================

def experiment_compare_methods(R_train, R_true, mask_test, k=50):
    """SVD, MF-SGD ve NMF yontemlerini karsilastir."""
    print("\n--- Yontem Karsilastirmasi (k=50) ---")
    results = []

    # SVD
    print("  SVD egitiliyor...")
    t0 = time.time()
    svd = SVDModel(k=k).fit(R_train)
    R_svd = svd.predict_all()
    rmse, mae = evaluate(R_true, R_svd, mask_test)
    results.append({'Yontem': 'SVD', 'RMSE': rmse, 'MAE': mae, 'Sure(sn)': round(time.time()-t0,1)})
    print(f"  SVD    RMSE={rmse:.4f}  MAE={mae:.4f}")

    # MF-SGD
    print("  MF-SGD egitiliyor...")
    t0 = time.time()
    mf = MFModel(k=k, n_epochs=20, verbose=False).fit(R_train)
    R_mf = mf.predict_all()
    rmse, mae = evaluate(R_true, R_mf, mask_test)
    results.append({'Yontem': 'MF-SGD', 'RMSE': rmse, 'MAE': mae, 'Sure(sn)': round(time.time()-t0,1)})
    print(f"  MF-SGD RMSE={rmse:.4f}  MAE={mae:.4f}")

    # NMF
    print("  NMF egitiliyor...")
    t0 = time.time()
    nmf = NMFModel(k=k).fit(R_train)
    R_nmf = nmf.predict_all()
    rmse, mae = evaluate(R_true, R_nmf, mask_test)
    results.append({'Yontem': 'NMF', 'RMSE': rmse, 'MAE': mae, 'Sure(sn)': round(time.time()-t0,1)})
    print(f"  NMF    RMSE={rmse:.4f}  MAE={mae:.4f}")

    return pd.DataFrame(results), R_svd, R_mf, R_nmf


# ============================================================
# 8. DENEY: REGULARİZASYON ANALİZİ
# ============================================================

def experiment_regularization(R_train, R_true, mask_test, k=50):
    """Farkli lambda degerlerinde overfitting analizi."""
    print("\n--- Regularizasyon Analizi ---")
    lambdas = [0.001, 0.01, 0.1, 1.0]
    results = []
    for lam in lambdas:
        model = MFModel(k=k, reg=lam, n_epochs=20, verbose=False)
        model.fit(R_train)
        R_hat = model.predict_all()
        test_rmse, _ = evaluate(R_true, R_hat, mask_test)
        # Egitim RMSE
        train_mask = R_train > 0
        R_filled = np.where(train_mask, R_train, 0)
        train_rmse = np.sqrt(mean_squared_error(
            R_filled[train_mask], np.clip(R_hat[train_mask], 1, 5)
        ))
        results.append({'lambda': lam, 'Egitim RMSE': round(train_rmse,4),
                        'Test RMSE': round(test_rmse,4),
                        'Fark': round(test_rmse - train_rmse,4)})
        print(f"  lambda={lam}  Train={train_rmse:.4f}  Test={test_rmse:.4f}")
    return pd.DataFrame(results)


# ============================================================
# 9. GÖRSELLEŞTİRME
# ============================================================

def plot_results(df_dims, df_methods, df_reg, mf_model, R_true, mask_test, out_dir="."):
    """Tum sonuc grafiklerini kaydet."""
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # --- Grafik 1: Gizli Boyut vs RMSE ---
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df_dims['k'], df_dims['RMSE'], 'o-', color='steelblue', linewidth=2, markersize=8)
    ax.set_xlabel("Gizli Boyut Sayisi (k)", fontsize=12)
    ax.set_ylabel("RMSE (Test)", fontsize=12)
    ax.set_title("Gizli Boyut Sayisinin RMSE Uzerine Etkisi", fontsize=13)
    ax.axvline(x=50, color='tomato', linestyle='--', alpha=0.7, label='Optimal k=50')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/grafik1_latent_dims.png", dpi=150)
    plt.close()
    print(f"  Grafik 1 kaydedildi.")

    # --- Grafik 2: Yontem Karsilastirmasi ---
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    colors = ['#2196F3', '#4CAF50', '#FF9800']
    for ax, metric in zip(axes, ['RMSE', 'MAE']):
        bars = ax.bar(df_methods['Yontem'], df_methods[metric], color=colors, edgecolor='white', width=0.5)
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f"Yontem Karsilastirmasi — {metric}", fontsize=12)
        for bar, val in zip(bars, df_methods[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.4f}", ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/grafik2_yontem_karsilastirma.png", dpi=150)
    plt.close()
    print(f"  Grafik 2 kaydedildi.")

    # --- Grafik 3: Egitim Kayip Egrisi ---
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(mf_model.train_losses)+1), mf_model.train_losses,
            color='teal', linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("RMSE (Egitim)", fontsize=12)
    ax.set_title("MF-SGD Egitim Kayip Egrisi", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/grafik3_kayip_egrisi.png", dpi=150)
    plt.close()
    print(f"  Grafik 3 kaydedildi.")

    # --- Grafik 4: Derecelendirme Dagilimi ---
    fig, ax = plt.subplots(figsize=(6, 4))
    users, items = np.where(mask_test)
    true_vals = R_true[users, items]
    ax.hist(true_vals, bins=5, range=(0.5, 5.5), edgecolor='white',
            color='mediumpurple', alpha=0.85, rwidth=0.7)
    ax.set_xlabel("Derecelendirme", fontsize=12)
    ax.set_ylabel("Sayi", fontsize=12)
    ax.set_title("Test Kumesi Gercek Derecelendirme Dagilimi", fontsize=13)
    ax.set_xticks([1,2,3,4,5])
    plt.tight_layout()
    plt.savefig(f"{out_dir}/grafik4_puan_dagilimi.png", dpi=150)
    plt.close()
    print(f"  Grafik 4 kaydedildi.")

    # --- Grafik 5: Regularizasyon ---
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(df_reg))
    ax.plot(x, df_reg['Egitim RMSE'], 'o-', label='Egitim RMSE', color='steelblue', linewidth=2)
    ax.plot(x, df_reg['Test RMSE'], 's--', label='Test RMSE', color='tomato', linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in df_reg['lambda']])
    ax.set_xlabel("Regularizasyon Parametresi (lambda)", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Regularizasyon: Egitim vs Test RMSE", fontsize=13)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/grafik5_regularizasyon.png", dpi=150)
    plt.close()
    print(f"  Grafik 5 kaydedildi.")

    # --- Grafik 6: Tekil Deger Enerjisi ---
    svd_model = SVDModel(k=100)
    svd_model.fit(R_true)
    energy = np.cumsum(svd_model.sigma**2) / np.sum(svd_model.sigma**2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(energy)+1), energy * 100, color='darkgreen', linewidth=2)
    ax.axhline(y=80, color='tomato', linestyle='--', alpha=0.7, label='%80 enerji')
    ax.axhline(y=90, color='orange', linestyle='--', alpha=0.7, label='%90 enerji')
    ax.set_xlabel("Tekil Deger Sayisi (k)", fontsize=12)
    ax.set_ylabel("Birikimli Enerji (%)", fontsize=12)
    ax.set_title("SVD Tekil Deger Enerji Dagilimi", fontsize=13)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/grafik6_singular_values.png", dpi=150)
    plt.close()
    print(f"  Grafik 6 kaydedildi.")


# ============================================================
# 10. ANA PROGRAM
# ============================================================

def main():
    print("=" * 60)
    print("  Oneri Sistemlerinde Matris Ayrisimlari")
    print("  Linear Cebir Final Odevi")
    print("=" * 60)

    # Veri yukle
    df = load_movielens()
    R = build_rating_matrix(df)

    # Egitim / test bolumu
    R_train, mask_test = train_test_split_matrix(R, test_ratio=0.2)
    print(f"\nEgitim: {(R_train > 0).sum()} | Test: {mask_test.sum()} gozlem")

    # Deneyleri calistir
    df_dims  = experiment_latent_dims(R_train, R, mask_test)
    df_methods, R_svd, R_mf, R_nmf = experiment_compare_methods(R_train, R, mask_test)
    df_reg   = experiment_regularization(R_train, R, mask_test)

    # Gorsellestir
    print("\n--- Grafikler olusturuluyor ---")
    # Son MF modelini gorsellestirme icin yeniden egit (verbose=True)
    mf_viz = MFModel(k=50, n_epochs=20, verbose=False).fit(R_train)
    plot_results(df_dims, df_methods, df_reg, mf_viz, R, mask_test, out_dir="ciktilar")

    # Sonuclari yazdir
    print("\n=== SONUC TABLOLARI ===")
    print("\nGizli Boyut Analizi:")
    print(df_dims.to_string(index=False))
    print("\nYontem Karsilastirmasi:")
    print(df_methods.to_string(index=False))
    print("\nRegularizasyon Analizi:")
    print(df_reg.to_string(index=False))

    # CSV olarak kaydet
    os.makedirs("ciktilar", exist_ok=True)
    df_dims.to_csv("ciktilar/tablo_latent_dims.csv", index=False)
    df_methods.to_csv("ciktilar/tablo_yontemler.csv", index=False)
    df_reg.to_csv("ciktilar/tablo_regularizasyon.csv", index=False)
    print("\nTum ciktilar 'ciktilar/' klasorune kaydedildi.")
    print("Tamamlandi!")


if __name__ == "__main__":
    main()

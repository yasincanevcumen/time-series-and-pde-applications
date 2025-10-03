import numpy as np
import matplotlib.pyplot as plt

# Parametreler
T = 1.0  # Toplam zaman
N = 1000  # Adım sayısı
dt = T / N  # Zaman adımı
n_paths = 5  # Yol sayısı

# Zaman grid'i
t = np.linspace(0, T, N+1)

# Brownian Motion simülasyonu
np.random.seed(42)
dW = np.random.normal(0, np.sqrt(dt), (n_paths, N))
W = np.zeros((n_paths, N+1))
W[:, 1:] = np.cumsum(dW, axis=1)

# Görselleştirme
plt.figure(figsize=(12, 6))
for i in range(n_paths):
    plt.plot(t, W[i, :], alpha=0.7, label=f'Yol {i+1}')

plt.xlabel('Zaman (t)', fontsize=12)
plt.ylabel('W(t)', fontsize=12)
plt.title('Brownian Motion (Wiener Süreci) Simülasyonu', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()

# İstatistiksel özellikler
print("Brownian Motion İstatistikleri:")
print(f"E[W(T)] = {np.mean(W[:, -1]):.4f} (Teorik: 0)")
print(f"Var[W(T)] = {np.var(W[:, -1]):.4f} (Teorik: {T})")
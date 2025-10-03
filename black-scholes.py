import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

class BlackScholes:
    """Black-Scholes opsiyon fiyatlama modeli"""
    
    def __init__(self, S, K, T, r, sigma):
        """
        Parameters:
        -----------
        S : float - Mevcut hisse fiyatı
        K : float - Kullanım fiyatı (strike price)
        T : float - Vadeye kalan süre (yıl)
        r : float - Risksiz faiz oranı
        sigma : float - Volatilite
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        
    def d1(self):
        return (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T))
    
    def d2(self):
        return self.d1() - self.sigma * np.sqrt(self.T)
    
    def call_price(self):
        """Avrupa tipi Call opsiyonu fiyatı"""
        d1_val = self.d1()
        d2_val = self.d2()
        return self.S * norm.cdf(d1_val) - self.K * np.exp(-self.r * self.T) * norm.cdf(d2_val)
    
    def put_price(self):
        """Avrupa tipi Put opsiyonu fiyatı"""
        d1_val = self.d1()
        d2_val = self.d2()
        return self.K * np.exp(-self.r * self.T) * norm.cdf(-d2_val) - self.S * norm.cdf(-d1_val)
    
    def call_delta(self):
        """Call Delta (Hisse fiyatına göre türev)"""
        return norm.cdf(self.d1())
    
    def call_gamma(self):
        """Gamma (Delta'nın türevi)"""
        return norm.pdf(self.d1()) / (self.S * self.sigma * np.sqrt(self.T))
    
    def call_vega(self):
        """Vega (Volatiliteye göre duyarlılık)"""
        return self.S * norm.pdf(self.d1()) * np.sqrt(self.T)
    
    def call_theta(self):
        """Theta (Zamana göre değişim)"""
        d1_val = self.d1()
        d2_val = self.d2()
        term1 = -self.S * norm.pdf(d1_val) * self.sigma / (2 * np.sqrt(self.T))
        term2 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(d2_val)
        return term1 - term2

# Örnek: Call opsiyonu fiyatlama
S0 = 100  # Mevcut hisse fiyatı
K = 100   # Kullanım fiyatı
T = 1.0   # 1 yıl
r = 0.05  # %5 faiz
sigma = 0.2  # %20 volatilite

bs = BlackScholes(S0, K, T, r, sigma)

print("=" * 50)
print("BLACK-SCHOLES OPSİYON FİYATLAMA")
print("=" * 50)
print(f"Hisse Fiyatı (S₀): ${S0}")
print(f"Kullanım Fiyatı (K): ${K}")
print(f"Vade (T): {T} yıl")
print(f"Risksiz Faiz (r): {r*100}%")
print(f"Volatilite (σ): {sigma*100}%")
print("\n" + "=" * 50)
print("SONUÇLAR")
print("=" * 50)
print(f"Call Opsiyonu Fiyatı: ${bs.call_price():.4f}")
print(f"Put Opsiyonu Fiyatı: ${bs.put_price():.4f}")
print("\nGreeks (Duyarlılık Analizi):")
print(f"  Delta (Δ): {bs.call_delta():.4f}")
print(f"  Gamma (Γ): {bs.call_gamma():.4f}")
print(f"  Vega (ν): {bs.call_vega():.4f}")
print(f"  Theta (Θ): {bs.call_theta():.4f}")

# Hisse fiyatına göre opsiyon değeri
S_range = np.linspace(50, 150, 100)
call_prices = [BlackScholes(S, K, T, r, sigma).call_price() for S in S_range]
put_prices = [BlackScholes(S, K, T, r, sigma).put_price() for S in S_range]
intrinsic_call = np.maximum(S_range - K, 0)
intrinsic_put = np.maximum(K - S_range, 0)

# Görselleştirme
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Call ve Put fiyatları
axes[0, 0].plot(S_range, call_prices, 'b-', linewidth=2, label='Call Fiyatı')
axes[0, 0].plot(S_range, intrinsic_call, 'b--', alpha=0.5, label='İçsel Değer')
axes[0, 0].set_xlabel('Hisse Fiyatı (S)')
axes[0, 0].set_ylabel('Opsiyon Değeri')
axes[0, 0].set_title('Call Opsiyonu')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axvline(K, color='r', linestyle='--', alpha=0.5, label='Strike')

axes[0, 1].plot(S_range, put_prices, 'r-', linewidth=2, label='Put Fiyatı')
axes[0, 1].plot(S_range, intrinsic_put, 'r--', alpha=0.5, label='İçsel Değer')
axes[0, 1].set_xlabel('Hisse Fiyatı (S)')
axes[0, 1].set_ylabel('Opsiyon Değeri')
axes[0, 1].set_title('Put Opsiyonu')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].axvline(K, color='r', linestyle='--', alpha=0.5)

# 2. Greeks
deltas = [BlackScholes(S, K, T, r, sigma).call_delta() for S in S_range]
gammas = [BlackScholes(S, K, T, r, sigma).call_gamma() for S in S_range]

axes[1, 0].plot(S_range, deltas, 'g-', linewidth=2)
axes[1, 0].set_xlabel('Hisse Fiyatı (S)')
axes[1, 0].set_ylabel('Delta')
axes[1, 0].set_title('Delta (∂V/∂S)')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].axhline(0.5, color='k', linestyle='--', alpha=0.3)
axes[1, 0].axvline(K, color='r', linestyle='--', alpha=0.5)

axes[1, 1].plot(S_range, gammas, 'purple', linewidth=2)
axes[1, 1].set_xlabel('Hisse Fiyatı (S)')
axes[1, 1].set_ylabel('Gamma')
axes[1, 1].set_title('Gamma (∂²V/∂S²)')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axvline(K, color='r', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
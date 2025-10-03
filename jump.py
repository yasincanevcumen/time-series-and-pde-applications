import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

class AdvancedStochasticModels:
    """İleri seviye stokastik modeller koleksiyonu"""
    
    @staticmethod
    def geometric_brownian_motion(S0, mu, sigma, T, dt, n_paths=1):
        """Standard GBM"""
        n_steps = int(T / dt)
        t = np.linspace(0, T, n_steps + 1)
        
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = S0
        
        for i in range(n_steps):
            Z = np.random.standard_normal(n_paths)
            paths[:, i+1] = paths[:, i] * np.exp(
                (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
            )
        
        return t, paths
    
    @staticmethod
    def jump_diffusion(S0, mu, sigma, lambda_jump, mu_jump, sigma_jump, T, dt, n_paths=1):
        """
        Merton Jump-Diffusion Model
        
        Parameters:
        -----------
        lambda_jump : float - Jump yoğunluğu (yılda ortalama jump sayısı)
        mu_jump : float - Jump büyüklüğünün ortalaması
        sigma_jump : float - Jump büyüklüğünün std sapması
        """
        n_steps = int(T / dt)
        t = np.linspace(0, T, n_steps + 1)
        
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = S0
        
        for i in range(n_steps):
            # Diffusion component
            Z = np.random.standard_normal(n_paths)
            diffusion = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
            
            # Jump component (Poisson process)
            N_jumps = np.random.poisson(lambda_jump * dt, n_paths)
            jump_total = np.zeros(n_paths)
            
            for path in range(n_paths):
                if N_jumps[path] > 0:
                    jumps = np.random.normal(mu_jump, sigma_jump, N_jumps[path])
                    jump_total[path] = np.sum(jumps)
            
            paths[:, i+1] = paths[:, i] * np.exp(diffusion + jump_total)
        
        return t, paths
    
    @staticmethod
    def heston_model(S0, v0, mu, kappa, theta, sigma_v, rho, T, dt, n_paths=1):
        """
        Heston Stochastic Volatility Model
        
        dS = μS dt + √v S dW₁
        dv = κ(θ - v) dt + σᵥ√v dW₂
        Corr(dW₁, dW₂) = ρ
        
        Parameters:
        -----------
        v0 : float - Başlangıç varyansı
        kappa : float - Mean reversion hızı
        theta : float - Uzun dönem varyansı
        sigma_v : float - Volatility of volatility
        rho : float - Korelasyon [-1, 1]
        """
        n_steps = int(T / dt)
        t = np.linspace(0, T, n_steps + 1)
        
        S_paths = np.zeros((n_paths, n_steps + 1))
        v_paths = np.zeros((n_paths, n_steps + 1))
        
        S_paths[:, 0] = S0
        v_paths[:, 0] = v0
        
        for i in range(n_steps):
            # Correlated random variables
            Z1 = np.random.standard_normal(n_paths)
            Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.standard_normal(n_paths)
            
            # Volatility process (with Feller condition check)
            v_paths[:, i+1] = np.maximum(
                v_paths[:, i] + kappa * (theta - v_paths[:, i]) * dt + 
                sigma_v * np.sqrt(np.maximum(v_paths[:, i], 0)) * np.sqrt(dt) * Z2,
                0
            )
            
            # Price process
            S_paths[:, i+1] = S_paths[:, i] * np.exp(
                (mu - 0.5 * v_paths[:, i]) * dt + 
                np.sqrt(np.maximum(v_paths[:, i], 0)) * np.sqrt(dt) * Z1
            )
        
        return t, S_paths, v_paths
    
    @staticmethod
    def fractional_brownian_motion(H, n_steps, T):
        """
        Fractional Brownian Motion (simplified using FFT)
        
        Parameters:
        -----------
        H : float - Hurst parameter (0 < H < 1)
            H = 0.5: Standard Brownian Motion
            H > 0.5: Long-term positive correlation
            H < 0.5: Mean reverting
        """
        t = np.linspace(0, T, n_steps + 1)
        dt = T / n_steps
        
        # Covariance function
        def cov_fbm(s, t):
            return 0.5 * (t**(2*H) + s**(2*H) - np.abs(t - s)**(2*H))
        
        # Build covariance matrix (simplified for demonstration)
        cov_matrix = np.zeros((n_steps + 1, n_steps + 1))
        for i in range(n_steps + 1):
            for j in range(n_steps + 1):
                cov_matrix[i, j] = cov_fbm(i * dt, j * dt)
        
        # Cholesky decomposition
        L = np.linalg.cholesky(cov_matrix + 1e-10 * np.eye(n_steps + 1))
        
        # Generate fBM
        Z = np.random.standard_normal(n_steps + 1)
        B_H = L @ Z
        
        return t, B_H


# KARŞILAŞTIRMALI SİMÜLASYON
print("=" * 80)
print("İLERİ SEVİYE STOKASTIK MODELLER KARŞILAŞTIRMASI")
print("=" * 80)

# Ortak parametreler
S0 = 100
mu = 0.10
sigma = 0.25
T = 1.0
dt = 1/252
n_paths = 5

np.random.seed(42)

# 1. Standard GBM
print("\n1. Geometric Brownian Motion")
print("-" * 40)
t_gbm, paths_gbm = AdvancedStochasticModels.geometric_brownian_motion(
    S0, mu, sigma, T, dt, n_paths
)
print(f"   μ = {mu:.2f}, σ = {sigma:.2f}")

# 2. Jump-Diffusion
print("\n2. Merton Jump-Diffusion")
print("-" * 40)
lambda_jump = 2.0    # Yılda 2 jump
mu_jump = -0.05      # Ortalama %5 düşüş
sigma_jump = 0.10    # Jump volatilitesi

t_jump, paths_jump = AdvancedStochasticModels.jump_diffusion(
    S0, mu, sigma, lambda_jump, mu_jump, sigma_jump, T, dt, n_paths
)
print(f"   λ = {lambda_jump:.1f}, μⱼ = {mu_jump:.2f}, σⱼ = {sigma_jump:.2f}")

# 3. Heston Model
print("\n3. Heston Stochastic Volatility")
print("-" * 40)
v0 = sigma**2        # Başlangıç varyansı
kappa = 3.0          # Mean reversion hızı
theta = sigma**2     # Uzun dönem varyansı
sigma_v = 0.3        # Vol of vol
rho = -0.7           # Negatif korelasyon (leverage effect)

t_heston, paths_heston, vol_heston = AdvancedStochasticModels.heston_model(
    S0, v0, mu, kappa, theta, sigma_v, rho, T, dt, n_paths
)
print(f"   κ = {kappa:.1f}, θ = {theta:.3f}, σᵥ = {sigma_v:.2f}, ρ = {rho:.2f}")

# 4. Fractional Brownian Motion
print("\n4. Fractional Brownian Motion")
print("-" * 40)
H = 0.7  # Hurst > 0.5: Uzun vadeli bağımlılık
t_fbm, B_H = AdvancedStochasticModels.fractional_brownian_motion(H, int(T/dt), T)
# fBM'i fiyat sürecine dönüştür
paths_fbm = S0 * np.exp((mu - 0.5*sigma**2)*t_fbm + sigma*B_H)
print(f"   H = {H:.2f} (Uzun vadeli pozitif korelasyon)")

# VİSUALİZASYON
fig = plt.figure(figsize=(16, 12))

# 1. GBM
ax1 = fig.add_subplot(3, 3, 1)
for i in range(n_paths):
    ax1.plot(t_gbm, paths_gbm[i, :], alpha=0.7, linewidth=1.5)
ax1.axhline(S0, color='k', linestyle='--', alpha=0.3)
ax1.set_xlabel('Zaman (yıl)')
ax1.set_ylabel('Fiyat ($)')
ax1.set_title('Geometric Brownian Motion')
ax1.grid(True, alpha=0.3)

# 2. Jump-Diffusion
ax2 = fig.add_subplot(3, 3, 2)
for i in range(n_paths):
    ax2.plot(t_jump, paths_jump[i, :], alpha=0.7, linewidth=1.5)
ax2.axhline(S0, color='k', linestyle='--', alpha=0.3)
ax2.set_xlabel('Zaman (yıl)')
ax2.set_ylabel('Fiyat ($)')
ax2.set_title('Jump-Diffusion (Merton)')
ax2.grid(True, alpha=0.3)

# 3. Heston - Fiyat
ax3 = fig.add_subplot(3, 3, 3)
for i in range(n_paths):
    ax3.plot(t_heston, paths_heston[i, :], alpha=0.7, linewidth=1.5)
ax3.axhline(S0, color='k', linestyle='--', alpha=0.3)
ax3.set_xlabel('Zaman (yıl)')
ax3.set_ylabel('Fiyat ($)')
ax3.set_title('Heston Stochastic Volatility')
ax3.grid(True, alpha=0.3)

# 4. Heston - Volatilite yolu
ax4 = fig.add_subplot(3, 3, 4)
for i in range(n_paths):
    ax4.plot(t_heston, np.sqrt(vol_heston[i, :]) * 100, alpha=0.7, linewidth=1.5)
ax4.axhline(sigma * 100, color='k', linestyle='--', alpha=0.3, label='θ')
ax4.set_xlabel('Zaman (yıl)')
ax4.set_ylabel('Volatilite (%)')
ax4.set_title('Heston: Stokastik Volatilite Yolu')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Fractional Brownian Motion
ax5 = fig.add_subplot(3, 3, 5)
ax5.plot(t_fbm, paths_fbm, alpha=0.7, linewidth=1.5)
ax5.axhline(S0, color='k', linestyle='--', alpha=0.3)
ax5.set_xlabel('Zaman (yıl)')
ax5.set_ylabel('Fiyat ($)')
ax5.set_title(f'Fractional BM (H={H})')
ax5.grid(True, alpha=0.3)

# 6. Tüm modellerin karşılaştırması (tek yol)
ax6 = fig.add_subplot(3, 3, 6)
ax6.plot(t_gbm, paths_gbm[0, :], linewidth=2, label='GBM', alpha=0.8)
ax6.plot(t_jump, paths_jump[0, :], linewidth=2, label='Jump-Diffusion', alpha=0.8)
ax6.plot(t_heston, paths_heston[0, :], linewidth=2, label='Heston', alpha=0.8)
ax6.plot(t_fbm, paths_fbm, linewidth=2, label='fBM', alpha=0.8)
ax6.axhline(S0, color='k', linestyle='--', alpha=0.3)
ax6.set_xlabel('Zaman (yıl)')
ax6.set_ylabel('Fiyat ($)')
ax6.set_title('Model Karşılaştırması (1. yol)')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 7. Return distributions
ax7 = fig.add_subplot(3, 3, 7)
returns_gbm = np.diff(np.log(paths_gbm.flatten()))
returns_jump = np.diff(np.log(paths_jump.flatten()))
returns_heston = np.diff(np.log(paths_heston.flatten()))

ax7.hist(returns_gbm, bins=50, alpha=0.5, density=True, label='GBM')
ax7.hist(returns_jump, bins=50, alpha=0.5, density=True, label='Jump-Diff')
ax7.hist(returns_heston, bins=50, alpha=0.5, density=True, label='Heston')

# Theoretical normal
x_range = np.linspace(returns_gbm.min(), returns_gbm.max(), 100)
ax7.plot(x_range, norm.pdf(x_range, mu*dt, sigma*np.sqrt(dt)), 
         'k--', linewidth=2, label='Normal')

ax7.set_xlabel('Log Getiri')
ax7.set_ylabel('Yoğunluk')
ax7.set_title('Getiri Dağılımları')
ax7.legend()
ax7.grid(True, alpha=0.3)

# 8. İstatistiksel özellikler tablosu
ax8 = fig.add_subplot(3, 3, 8)
ax8.axis('off')

# Calculate statistics
def calc_stats(paths):
    returns = np.diff(np.log(paths), axis=1).flatten()
    return {
        'mean': np.mean(returns) * 252 * 100,
        'vol': np.std(returns) * np.sqrt(252) * 100,
        'skew': ((returns - returns.mean())**3).mean() / returns.std()**3,
        'kurt': ((returns - returns.mean())**4).mean() / returns.std()**4 - 3
    }

stats_gbm = calc_stats(paths_gbm)
stats_jump = calc_stats(paths_jump)
stats_heston = calc_stats(paths_heston)

stats_text = f"""
MODEL İSTATİSTİKLERİ

                 GBM      Jump-D   Heston
─────────────────────────────────────────
Ortalama (%)    {stats_gbm['mean']:6.2f}   {stats_jump['mean']:6.2f}   {stats_heston['mean']:6.2f}
Volatilite (%)  {stats_gbm['vol']:6.2f}   {stats_jump['vol']:6.2f}   {stats_heston['vol']:6.2f}
Skewness        {stats_gbm['skew']:6.2f}   {stats_jump['skew']:6.2f}   {stats_heston['skew']:6.2f}
Kurtosis        {stats_gbm['kurt']:6.2f}   {stats_jump['kurt']:6.2f}   {stats_heston['kurt']:6.2f}

ÖZELLIKLER:

GBM:
  • Log-normal dağılım
  • Sabit volatilite
  • Skewness ≈ 0
  • Thin tails

Jump-Diffusion:
  • Fat tails (leptokurtic)
  • Negative skewness
  • Kurtosis > 0
  • Ani sıçramalar

Heston:
  • Stochastic volatility
  • Volatility clustering
  • Leverage effect
  • Fat tails
"""

ax8.text(0.05, 0.95, stats_text, fontsize=9,
         verticalalignment='top', family='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# 9. Autocorrelation comparison (fBM vs BM)
ax9 = fig.add_subplot(3, 3, 9)

# Calculate autocorrelation
def autocorr(x, lags):
    result = np.zeros(lags)
    x_centered = x - np.mean(x)
    c0 = np.sum(x_centered**2) / len(x)
    for k in range(lags):
        ck = np.sum(x_centered[:-k-1] * x_centered[k+1:]) / len(x) if k < len(x)-1 else 0
        result[k] = ck / c0
    return result

# Increments
inc_gbm = np.diff(paths_gbm[0, :])
inc_fbm = np.diff(paths_fbm)

lags = 50
acf_gbm = autocorr(inc_gbm, lags)
acf_fbm = autocorr(inc_fbm, lags)

ax9.plot(range(lags), acf_gbm, 'b-', linewidth=2, label='GBM (H=0.5)')
ax9.plot(range(lags), acf_fbm, 'r-', linewidth=2, label=f'fBM (H={H})')
ax9.axhline(0, color='k', linestyle='--', alpha=0.3)
ax9.fill_between(range(lags), -1.96/np.sqrt(len(inc_gbm)), 1.96/np.sqrt(len(inc_gbm)), 
                  alpha=0.2, color='gray', label='95% CI')
ax9.set_xlabel('Lag')
ax9.set_ylabel('Autocorrelation')
ax9.set_title('Otokorelasyon: fBM vs GBM')
ax9.legend()
ax9.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# DETAYLI MODEL AÇIKLAMALARI
print("\n" + "=" * 80)
print("MODEL ÖZELLİKLERİ ve KULLANIM ALANLARI")
print("=" * 80)

models_info = """
1. GEOMETRIC BROWNIAN MOTION (GBM)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   Matematiksel Form:
     dS = μS dt + σS dW
   
   Özellikler:
     ✓ Basit ve analitik çözümü var
     ✓ Log-normal dağılım
     ✓ İyi anlaşılmış
     ✗ Sabit volatilite (gerçekçi değil)
     ✗ Fat tails yakalayamaz
   
   Kullanım Alanları:
     • Temel opsiyon fiyatlaması
     • Eğitim amaçlı
     • Benchmark model
   
   PDE Formu (Black-Scholes):
     ∂V/∂t + rS∂V/∂S + ½σ²S²∂²V/∂S² = rV

2. JUMP-DIFFUSION (MERTON)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   Matematiksel Form:
     dS = μS dt + σS dW + S dJ
     J ~ Compound Poisson Process
   
   Özellikler:
     ✓ Fat tails modelleyebilir
     ✓ Ani piyasa hareketleri
     ✓ Negative skewness
     ✗ Volatility hala sabit
     ✗ Daha fazla parametre
   
   Kullanım Alanları:
     • Kriz dönemlerinde modelleme
     • Egzotik opsiyonlar
     • Risk yönetimi (VaR, CVaR)
   
   PDE Formu (PIDE - Integro-Differential):
     ∂V/∂t + rS∂V/∂S + ½σ²S²∂²V/∂S² + λ∫[V(Sy) - V(S)]f(y)dy = rV

3. HESTON STOCHASTIC VOLATILITY
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   Matematiksel Form:
     dS = μS dt + √v S dW₁
     dv = κ(θ - v) dt + σᵥ√v dW₂
     Corr(dW₁, dW₂) = ρ
   
   Özellikler:
     ✓ Volatility clustering
     ✓ Leverage effect (ρ < 0)
     ✓ Volatility smile
     ✓ Analitik opsiyon fiyatı (FFT)
     ✗ Kalibrasyon zor
   
   Kullanım Alanları:
     • Volatility türevleri (VIX)
     • Gerçekçi opsiyon fiyatlaması
     • Risk yönetimi
   
   PDE Formu (2D):
     ∂V/∂t + rS∂V/∂S + κ(θ-v)∂V/∂v + ½vS²∂²V/∂S² 
     + ½σᵥ²v∂²V/∂v² + ρσᵥvS∂²V/∂S∂v = rV

4. FRACTIONAL BROWNIAN MOTION (fBM)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   Matematiksel Form:
     B_H(t) ile E[B_H(t)B_H(s)] = ½(t^(2H) + s^(2H) - |t-s|^(2H))
     H: Hurst parametresi
   
   Özellikler:
     ✓ Uzun vadeli bağımlılık (H ≠ 0.5)
     ✓ Self-similarity
     ✓ Trend yakalama
     ✗ Arbitrage imkanı (dikkatli kullanım)
     ✗ Markov özelliği yok
   
   Kullanım Alanları:
     • Hydrology, finance
     • Zaman serisi tahmini
     • Trend analizi
   
   H Değerleri:
     H = 0.5: Standard Brownian Motion
     H > 0.5: Persistent (trend devam eder)
     H < 0.5: Anti-persistent (mean reverting)

KARŞILAŞTIRMA ÖZETİ:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Model              Parametre  Volatility  Fat Tails  Analitik  Karmaşıklık
──────────────────────────────────────────────────────────────────────────
GBM                2          Sabit       Hayır      Evet      Düşük
Jump-Diffusion     5+         Sabit       Evet       Kısmi     Orta
Heston             6          Stokastik   Evet       Evet(FFT) Yüksek
fBM                1 (H)      -           -          Hayır     Orta

GERÇEK UYGULAMADA SEÇIM:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Basit opsiyon fiyatlaması → GBM/Black-Scholes
• Kriz senaryoları → Jump-Diffusion
• Volatility smile kalibrasyonu → Heston
• Uzun vadeli tahmin → fBM veya Fractional
• Gerçekçi risk analizi → Heston + Jumps
"""

print(models_info)

# Pratik tavsiyeler
print("\n" + "=" * 80)
print("PRATİK TAVSİYELER ve PYTHON KÜTÜPHANELER İ")
print("=" * 80)
print("""
ÖNERILEN KÜTÜPHANELER:

1. Temel Finansal Modelleme:
   • QuantLib-Python: Kapsamlı finansal modelleme
   • yfinance: Gerçek piyasa verisi
   • pandas-datareader: Veri toplama

2. Stokastik Süreçler:
   • numpy/scipy: Temel implementasyon
   • stochastic: Hazır stokastik süreç simülatörleri
   • fbm: Fractional Brownian Motion

3. PDE Çözücüleri:
   • FiPy: Finite volume PDE solver
   • scikit-fem: Finite element methods
   • py-pde: Modern PDE toolkit

4. Machine Learning + PDE:
   • PyTorch/TensorFlow: PINN implementasyonu
   • DeepXDE: Physics-Informed Neural Networks
   • neurodiffeq: Neural ODE/PDE

5. Görselleştirme:
   • matplotlib: Standart plotting
   • plotly: İnteraktif grafikler
   • seaborn: İstatistiksel görselleştirme

ÖRNEK İŞ AKIŞI:

1. Veri Toplama:
   import yfinance as yf
   data = yf.download('AAPL', start='2020-01-01')

2. Parametre Tahmini:
   returns = np.diff(np.log(data['Close']))
   mu = returns.mean() * 252
   sigma = returns.std() * np.sqrt(252)

3. Model Seçimi:
   # Normallik testi
   from scipy.stats import jarque_bera
   stat, p_value = jarque_bera(returns)
   
   if p_value < 0.05:
       # Normal dağılmıyor -> Jump-Diffusion veya Heston
   else:
       # GBM yeterli

4. Simülasyon ve Analiz:
   paths = simulate_model(S0, mu, sigma, T, dt, n_paths)
   
5. Risk Metrikleri:
   VaR = np.percentile(returns, 5)
   CVaR = returns[returns <= VaR].mean()

6. Opsiyon Fiyatlaması:
   option_price = black_scholes(S0, K, T, r, sigma)

7. Backtest ve Validasyon:
   # Out-of-sample test
   # Kalman filtering for parameter tracking
""")

print("\n" + "=" * 80)
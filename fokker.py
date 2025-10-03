import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.stats import norm

class FokkerPlanckSolver:
    """Fokker-Planck denklemini sayısal olarak çözer"""
    
    def __init__(self, x_min, x_max, T, Nx, Nt):
        """
        Parameters:
        -----------
        x_min, x_max : float - Uzay domain'i
        T : float - Maksimum zaman
        Nx : int - Uzay grid noktası sayısı
        Nt : int - Zaman adımı sayısı
        """
        self.x_min = x_min
        self.x_max = x_max
        self.T = T
        self.Nx = Nx
        self.Nt = Nt
        
        self.dx = (x_max - x_min) / (Nx - 1)
        self.dt = T / Nt
        self.x = np.linspace(x_min, x_max, Nx)
        self.t = np.linspace(0, T, Nt + 1)
        
        # Çözüm matrisi
        self.p = np.zeros((Nx, Nt + 1))
    
    def set_initial_condition(self, p0):
        """Başlangıç koşulu: p(x, 0)"""
        self.p[:, 0] = p0(self.x)
        # Normalize et
        self.p[:, 0] /= np.trapz(self.p[:, 0], self.x)
    
    def solve_ornstein_uhlenbeck(self, theta, mu, sigma):
        """
        Ornstein-Uhlenbeck süreci için Fokker-Planck çöz
        dX = theta*(mu - X)*dt + sigma*dW
        """
        # Upwind scheme (kararlılık için)
        for n in range(self.Nt):
            p_old = self.p[:, n].copy()
            
            for i in range(1, self.Nx - 1):
                x_i = self.x[i]
                
                # Drift terimi: -d/dx[theta*(mu - x)*p]
                drift = theta * (mu - x_i)
                
                if drift > 0:
                    # Forward difference
                    drift_term = -drift * (p_old[i] - p_old[i-1]) / self.dx
                else:
                    # Backward difference
                    drift_term = -drift * (p_old[i+1] - p_old[i]) / self.dx
                
                # Difüzyon terimi: (sigma^2/2) * d^2p/dx^2
                diffusion_term = (sigma**2 / 2) * (p_old[i+1] - 2*p_old[i] + p_old[i-1]) / self.dx**2
                
                # Zaman güncellemesi
                self.p[i, n+1] = p_old[i] + self.dt * (drift_term + diffusion_term)
            
            # Sınır koşulları (Neumann: dp/dx = 0)
            self.p[0, n+1] = self.p[1, n+1]
            self.p[-1, n+1] = self.p[-2, n+1]
            
            # Normalize et (kütle korunum)
            integral = np.trapz(self.p[:, n+1], self.x)
            if integral > 0:
                self.p[:, n+1] /= integral
        
        return self.p
    
    def solve_geometric_brownian(self, mu, sigma):
        """
        Geometric Brownian Motion için
        dS = mu*S*dt + sigma*S*dW
        
        Log-transform kullanarak: X = log(S)
        dX = (mu - sigma^2/2)*dt + sigma*dW
        """
        drift_const = mu - 0.5 * sigma**2
        
        for n in range(self.Nt):
            p_old = self.p[:, n].copy()
            
            for i in range(1, self.Nx - 1):
                # Sabit drift
                if drift_const > 0:
                    drift_term = -drift_const * (p_old[i] - p_old[i-1]) / self.dx
                else:
                    drift_term = -drift_const * (p_old[i+1] - p_old[i]) / self.dx
                
                # Difüzyon
                diffusion_term = (sigma**2 / 2) * (p_old[i+1] - 2*p_old[i] + p_old[i-1]) / self.dx**2
                
                self.p[i, n+1] = p_old[i] + self.dt * (drift_term + diffusion_term)
            
            # Sınır koşulları
            self.p[0, n+1] = self.p[1, n+1]
            self.p[-1, n+1] = self.p[-2, n+1]
            
            # Normalize
            integral = np.trapz(self.p[:, n+1], self.x)
            if integral > 0:
                self.p[:, n+1] /= integral
        
        return self.p
    
    def analytical_ou_solution(self, x0, theta, mu, sigma):
        """Ornstein-Uhlenbeck için analitik çözüm"""
        p_analytical = np.zeros_like(self.p)
        
        for n, t_n in enumerate(self.t):
            if t_n == 0:
                # Delta function at x0
                idx = np.argmin(np.abs(self.x - x0))
                p_analytical[idx, n] = 1.0 / self.dx
            else:
                # Gaussian with time-dependent mean and variance
                mean_t = mu + (x0 - mu) * np.exp(-theta * t_n)
                var_t = (sigma**2 / (2 * theta)) * (1 - np.exp(-2 * theta * t_n))
                
                if var_t > 0:
                    p_analytical[:, n] = norm.pdf(self.x, mean_t, np.sqrt(var_t))
        
        return p_analytical


# Ornstein-Uhlenbeck simülasyonu
print("=" * 70)
print("FOKKER-PLANCK DENKLEMİ: ORNSTEIN-UHLENBECK SÜRECİ")
print("=" * 70)

# Parametreler
theta = 1.0   # Mean reversion hızı
mu = 0.0      # Uzun dönem ortalaması
sigma = 1.0   # Volatilite
x0 = 2.0      # Başlangıç noktası

# Solver setup
x_min, x_max = -5, 5
T = 2.0
Nx, Nt = 200, 400

solver = FokkerPlanckSolver(x_min, x_max, T, Nx, Nt)

# Başlangıç koşulu: Delta function at x0
def initial_condition(x):
    return np.exp(-100 * (x - x0)**2)

solver.set_initial_condition(initial_condition)

print(f"Parametreler:")
print(f"  θ (mean reversion): {theta}")
print(f"  μ (uzun dönem ort): {mu}")
print(f"  σ (volatilite): {sigma}")
print(f"  x₀ (başlangıç): {x0}")
print("\nSayısal çözüm hesaplanıyor...")

# Sayısal çözüm
p_numerical = solver.solve_ornstein_uhlenbeck(theta, mu, sigma)

# Analitik çözüm
p_analytical = solver.analytical_ou_solution(x0, theta, mu, sigma)

print("Tamamlandı!\n")

# Monte Carlo simülasyonu ile doğrulama
np.random.seed(42)
n_paths = 10000
dt_mc = solver.dt
X_mc = np.zeros((n_paths, Nt + 1))
X_mc[:, 0] = x0

for n in range(Nt):
    dW = np.random.normal(0, np.sqrt(dt_mc), n_paths)
    X_mc[:, n+1] = X_mc[:, n] + theta * (mu - X_mc[:, n]) * dt_mc + sigma * dW

# Görselleştirme
fig = plt.figure(figsize=(16, 12))

# 1. Fokker-Planck çözümü (3D)
ax1 = fig.add_subplot(231, projection='3d')
T_mesh, X_mesh = np.meshgrid(solver.t, solver.x)
ax1.plot_surface(T_mesh, X_mesh, p_numerical, cmap='viridis', alpha=0.8)
ax1.set_xlabel('Zaman (t)')
ax1.set_ylabel('x')
ax1.set_zlabel('p(x,t)')
ax1.set_title('Fokker-Planck Çözümü (Sayısal)')

# 2. Belirli zamanlarda PDF
ax2 = fig.add_subplot(232)
time_snapshots = [0, Nt//4, Nt//2, 3*Nt//4, Nt]
colors = plt.cm.viridis(np.linspace(0, 1, len(time_snapshots)))

for i, n in enumerate(time_snapshots):
    label = f't = {solver.t[n]:.2f}'
    ax2.plot(solver.x, p_numerical[:, n], color=colors[i], linewidth=2, label=label)
    ax2.plot(solver.x, p_analytical[:, n], '--', color=colors[i], linewidth=1, alpha=0.5)

ax2.set_xlabel('x')
ax2.set_ylabel('Olasılık Yoğunluğu p(x,t)')
ax2.set_title('PDF Evrimi (Düz: Sayısal, Kesikli: Analitik)')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Monte Carlo yolları
ax3 = fig.add_subplot(233)
for i in range(min(50, n_paths)):
    ax3.plot(solver.t, X_mc[i, :], 'b-', alpha=0.1, linewidth=0.5)
ax3.plot(solver.t, np.mean(X_mc, axis=0), 'r-', linewidth=3, label='Ortalama')
ax3.axhline(mu, color='k', linestyle='--', label=f'μ = {mu}')
ax3.set_xlabel('Zaman (t)')
ax3.set_ylabel('X(t)')
ax3.set_title(f'Monte Carlo Simülasyonu ({n_paths} yol)')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. t=T anında histogram ve PDF karşılaştırması
ax4 = fig.add_subplot(234)
ax4.hist(X_mc[:, -1], bins=50, density=True, alpha=0.6, label='Monte Carlo Histogram')
ax4.plot(solver.x, p_numerical[:, -1], 'b-', linewidth=2, label='FP Sayısal')
ax4.plot(solver.x, p_analytical[:, -1], 'r--', linewidth=2, label='FP Analitik')
ax4.set_xlabel('x')
ax4.set_ylabel('Olasılık Yoğunluğu')
ax4.set_title(f'PDF Karşılaştırması (t = {T})')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Ortalama ve varyans evrimi
ax5 = fig.add_subplot(235)
mean_numerical = np.sum(solver.x[:, np.newaxis] * p_numerical, axis=0) * solver.dx
mean_analytical = mu + (x0 - mu) * np.exp(-theta * solver.t)
mean_mc = np.mean(X_mc, axis=0)

ax5.plot(solver.t, mean_numerical, 'b-', linewidth=2, label='FP Sayısal')
ax5.plot(solver.t, mean_analytical, 'r--', linewidth=2, label='FP Analitik')
ax5.plot(solver.t, mean_mc, 'g:', linewidth=2, label='Monte Carlo')
ax5.axhline(mu, color='k', linestyle='--', alpha=0.3)
ax5.set_xlabel('Zaman (t)')
ax5.set_ylabel('E[X(t)]')
ax5.set_title('Ortalama Değerin Zaman Evrimi')
ax5.legend()
ax5.grid(True, alpha=0.3)

# 6. Hata analizi
ax6 = fig.add_subplot(236)
error = np.abs(p_numerical - p_analytical)
error_per_time = np.mean(error, axis=0)
ax6.semilogy(solver.t, error_per_time, 'b-', linewidth=2)
ax6.set_xlabel('Zaman (t)')
ax6.set_ylabel('Ortalama Mutlak Hata (log scale)')
ax6.set_title('Sayısal Çözüm Hatası')
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# İstatistiksel karşılaştırma
print("=" * 70)
print(f"t = {T} ANINDA İSTATİSTİKSEL KARŞILAŞTIRMA")
print("=" * 70)
mean_num_final = mean_numerical[-1]
mean_ana_final = mean_analytical[-1]
mean_mc_final = mean_mc[-1]

var_numerical = np.sum((solver.x[:, np.newaxis] - mean_numerical)**2 * p_numerical, axis=0)[-1] * solver.dx
var_analytical = (sigma**2 / (2 * theta)) * (1 - np.exp(-2 * theta * T))
var_mc = np.var(X_mc[:, -1])

print(f"Ortalama (E[X]):")
print(f"  Sayısal (FP):  {mean_num_final:.6f}")
print(f"  Analitik (FP): {mean_ana_final:.6f}")
print(f"  Monte Carlo:   {mean_mc_final:.6f}")
print(f"\nVaryans (Var[X]):")
print(f"  Sayısal (FP):  {var_numerical:.6f}")
print(f"  Analitik (FP): {var_analytical:.6f}")
print(f"  Monte Carlo:   {var_mc:.6f}")
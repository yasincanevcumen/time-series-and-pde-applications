""" Black-Scholes PINN Uygulaması """


import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Basit PINN implementasyonu (manuel gradient hesaplaması ile)
class BlackScholesPINN:
    """
    Physics-Informed Neural Network for Black-Scholes PDE
    
    PDE: ∂V/∂t + rS∂V/∂S + (1/2)σ²S²∂²V/∂S² - rV = 0
    """
    
    def __init__(self, layers, S_domain, t_domain, K, r, sigma):
        """
        Parameters:
        -----------
        layers : list - Nöron sayıları [input_dim, hidden1, ..., output_dim]
        S_domain : tuple - (S_min, S_max)
        t_domain : tuple - (t_min, t_max)
        K : float - Strike price
        r : float - Risk-free rate
        sigma : float - Volatility
        """
        self.layers = layers
        self.K = K
        self.r = r
        self.sigma = sigma
        self.S_min, self.S_max = S_domain
        self.t_min, self.t_max = t_domain
        
        # Initialize network parameters
        self.weights = []
        self.biases = []
        
        np.random.seed(42)
        for i in range(len(layers) - 1):
            W = np.random.randn(layers[i], layers[i+1]) * np.sqrt(2.0 / layers[i])
            b = np.zeros((1, layers[i+1]))
            self.weights.append(W)
            self.biases.append(b)
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def tanh(self, x):
        return np.tanh(x)
    
    def tanh_derivative(self, x):
        return 1 - np.tanh(x)**2
    
    def forward(self, S, t):
        """Forward pass through the network"""
        # Normalize inputs
        S_norm = 2 * (S - self.S_min) / (self.S_max - self.S_min) - 1
        t_norm = 2 * (t - self.t_min) / (self.t_max - self.t_min) - 1
        
        X = np.column_stack([S_norm, t_norm])
        
        # Store activations for backprop
        self.activations = [X]
        self.z_values = []
        
        for i in range(len(self.weights) - 1):
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            a = self.tanh(z)
            self.activations.append(a)
        
        # Output layer (linear)
        z = np.dot(self.activations[-1], self.weights[-1]) + self.biases[-1]
        self.z_values.append(z)
        V = z
        self.activations.append(V)
        
        return V.flatten()
    
    def compute_derivatives(self, S, t, h=1e-5):
        """Compute derivatives using finite differences"""
        V = self.forward(S, t)
        
        # First derivatives
        V_S = (self.forward(S + h, t) - self.forward(S - h, t)) / (2 * h)
        V_t = (self.forward(S, t + h) - self.forward(S, t - h)) / (2 * h)
        
        # Second derivative
        V_SS = (self.forward(S + h, t) - 2*V + self.forward(S - h, t)) / (h**2)
        
        return V, V_S, V_t, V_SS
    
    def pde_residual(self, S, t):
        """Compute Black-Scholes PDE residual"""
        V, V_S, V_t, V_SS = self.compute_derivatives(S, t)
        
        residual = V_t + self.r * S * V_S + 0.5 * self.sigma**2 * S**2 * V_SS - self.r * V
        
        return residual
    
    def boundary_condition(self, S, t):
        """Terminal condition: V(S, T) = max(S - K, 0)"""
        V = self.forward(S, t)
        target = np.maximum(S - self.K, 0)
        return V - target
    
    def loss_function(self, S_interior, t_interior, S_boundary, t_boundary, lambda_pde=1.0, lambda_bc=10.0):
        """Total loss function"""
        # PDE loss
        pde_res = self.pde_residual(S_interior, t_interior)
        loss_pde = np.mean(pde_res**2)
        
        # Boundary condition loss
        bc_res = self.boundary_condition(S_boundary, t_boundary)
        loss_bc = np.mean(bc_res**2)
        
        # Total loss
        total_loss = loss_pde + lambda_pde * loss_pde + lambda_bc * loss_bc
        
        return total_loss, loss_pde, loss_bc
    
    def train_step(self, S_interior, t_interior, S_boundary, t_boundary, learning_rate=0.001):
        """Single training step using gradient descent"""
        # Compute gradients numerically (simplified)
        epsilon = 1e-7
        
        for i in range(len(self.weights)):
            # Gradient for weights
            W_grad = np.zeros_like(self.weights[i])
            for j in range(self.weights[i].shape[0]):
                for k in range(self.weights[i].shape[1]):
                    self.weights[i][j, k] += epsilon
                    loss_plus, _, _ = self.loss_function(S_interior, t_interior, S_boundary, t_boundary)
                    self.weights[i][j, k] -= 2*epsilon
                    loss_minus, _, _ = self.loss_function(S_interior, t_interior, S_boundary, t_boundary)
                    self.weights[i][j, k] += epsilon
                    
                    W_grad[j, k] = (loss_plus - loss_minus) / (2 * epsilon)
            
            # Update weights
            self.weights[i] -= learning_rate * W_grad
        
        return self.loss_function(S_interior, t_interior, S_boundary, t_boundary)


# Simplified training demonstration
print("=" * 70)
print("PHYSICS-INFORMED NEURAL NETWORK: BLACK-SCHOLES")
print("=" * 70)
print("\nNot: Tam PINN implementasyonu PyTorch/TensorFlow gerektirir.")
print("Bu basitleştirilmiş örnek konsepti gösterir.\n")

# Parameters
K = 100
r = 0.05
sigma = 0.2
S_domain = (50, 150)
t_domain = (0, 1)
T = 1.0

# Basit örnek: Forward pass ve loss hesaplama
layers = [2, 20, 20, 1]  # 2 input (S, t), 2 hidden, 1 output (V)
pinn = BlackScholesPINN(layers, S_domain, t_domain, K, r, sigma)

# Training points
n_interior = 1000
n_boundary = 200

np.random.seed(42)
S_interior = np.random.uniform(S_domain[0], S_domain[1], n_interior)
t_interior = np.random.uniform(t_domain[0], t_domain[1] - 0.01, n_interior)

S_boundary = np.random.uniform(S_domain[0], S_domain[1], n_boundary)
t_boundary = np.ones(n_boundary) * T  # Terminal condition

# Initial prediction
S_test = np.linspace(50, 150, 100)
t_test = np.zeros(100)
V_initial = pinn.forward(S_test, t_test)

# Analytical solution for comparison
def bs_call_price(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

V_analytical = bs_call_price(S_test, K, T, r, sigma)

# Visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Initial prediction vs analytical
axes[0, 0].plot(S_test, V_initial, 'b-', linewidth=2, label='PINN (başlangıç)')
axes[0, 0].plot(S_test, V_analytical, 'r--', linewidth=2, label='Analitik BS')
axes[0, 0].set_xlabel('Hisse Fiyatı (S)')
axes[0, 0].set_ylabel('Opsiyon Değeri')
axes[0, 0].set_title('Başlangıç Tahmini vs Analitik Çözüm')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Training points distribution
axes[0, 1].scatter(S_interior, t_interior, c='blue', s=1, alpha=0.5, label='İç noktalar')
axes[0, 1].scatter(S_boundary, t_boundary, c='red', s=10, alpha=0.8, label='Sınır noktaları')
axes[0, 1].set_xlabel('Hisse Fiyatı (S)')
axes[0, 1].set_ylabel('Zaman (t)')
axes[0, 1].set_title('Eğitim Noktaları Dağılımı')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. PINN Architecture visualization
axes[1, 0].axis('off')
architecture_text = """
PINN MİMARİSİ:

Input Layer (2):
  • S (Hisse Fiyatı)
  • t (Zaman)
  
Hidden Layers:
  • Layer 1: 20 nöron (tanh)
  • Layer 2: 20 nöron (tanh)
  
Output Layer (1):
  • V(S,t) (Opsiyon Değeri)

Loss Fonksiyonu:
  L = L_PDE + λ₁·L_BC + λ₂·L_Data

PDE Kısıtı:
  ∂V/∂t + rS∂V/∂S + ½σ²S²∂²V/∂S² = rV

Sınır Koşulu:
  V(S,T) = max(S - K, 0)
"""
axes[1, 0].text(0.1, 0.5, architecture_text, fontsize=10, 
                verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
axes[1, 0].set_title('PINN Mimari Detayları')

# 4. PDE Residual visualization
S_grid = np.linspace(60, 140, 50)
t_grid = np.linspace(0, 0.9, 50)
S_mesh, t_mesh = np.meshgrid(S_grid, t_grid)

residuals = np.zeros_like(S_mesh)
for i in range(len(t_grid)):
    for j in range(len(S_grid)):
        residuals[i, j] = pinn.pde_residual(S_mesh[i, j], t_mesh[i, j])

im = axes[1, 1].contourf(S_mesh, t_mesh, np.abs(residuals), levels=20, cmap='RdYlBu_r')
axes[1, 1].set_xlabel('Hisse Fiyatı (S)')
axes[1, 1].set_ylabel('Zaman (t)')
axes[1, 1].set_title('PDE Rezidüsü |R(S,t)| (Başlangıç)')
plt.colorbar(im, ax=axes[1, 1])

plt.tight_layout()
plt.show()

# Loss computation
loss_total, loss_pde, loss_bc = pinn.loss_function(
    S_interior, t_interior, S_boundary, t_boundary
)

print("=" * 70)
print("BAŞLANGIÇ LOSS DEĞERLERİ")
print("=" * 70)
print(f"Total Loss:     {loss_total:.6f}")
print(f"PDE Loss:       {loss_pde:.6f}")
print(f"Boundary Loss:  {loss_bc:.6f}")
print("\n" + "=" * 70)
print("PINN EĞİTİM SÜRECİ")
print("=" * 70)
print("""
Gerçek PINN eğitimi için önerilen yapı (PyTorch ile):

import torch
import torch.nn as nn

class BlackScholesPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
    
    def forward(self, S, t):
        x = torch.cat([S, t], dim=1)
        return self.net(x)
    
    def compute_pde_loss(self, S, t):
        S.requires_grad = True
        t.requires_grad = True
        
        V = self.forward(S, t)
        
        # Automatic differentiation
        V_t = torch.autograd.grad(V, t, torch.ones_like(V), 
                                   create_graph=True)[0]
        V_S = torch.autograd.grad(V, S, torch.ones_like(V), 
                                   create_graph=True)[0]
        V_SS = torch.autograd.grad(V_S, S, torch.ones_like(V_S), 
                                    create_graph=True)[0]
        
        # PDE residual
        pde = V_t + r*S*V_S + 0.5*sigma**2*S**2*V_SS - r*V
        
        return torch.mean(pde**2)

# Eğitim döngüsü:
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10000):
    optimizer.zero_grad()
    
    loss_pde = model.compute_pde_loss(S_interior, t_interior)
    loss_bc = boundary_loss(S_boundary, t_boundary)
    
    loss = loss_pde + 10*loss_bc
    loss.backward()
    optimizer.step()
    
    if epoch % 1000 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.6f}')
""")

# Comparison table
print("\n" + "=" * 70)
print("YÖNTEM KARŞILAŞTIRMASI")
print("=" * 70)
comparison_data = [
    ["Yöntem", "Avantajlar", "Dezavantajlar"],
    ["-"*20, "-"*25, "-"*25],
    ["Analitik", "• Kesin çözüm", "• Sınırlı problemler"],
    ["", "• Hızlı", "• Karmaşık PDE'lerde yok"],
    ["", "", ""],
    ["Sonlu Farklar", "• Genel amaçlı", "• Grid boyutuna duyarlı"],
    ["", "• İyi anlaşılmış", "• Yüksek boyutta pahalı"],
    ["", "• Kararlı şemalar", ""],
    ["", "", ""],
    ["Monte Carlo", "• Yüksek boyutta iyi", "• Yavaş yakınsama"],
    ["", "• Stokastik doğal", "• Varyans azaltma gerekli"],
    ["", "", ""],
    ["PINN", "• Grid gereksiz", "• Eğitim süresi"],
    ["", "• Türev bilgisi", "• Hiperparametre ayarı"],
    ["", "• Ters problemler", "• Garantili yakınsama yok"],
]

for row in comparison_data:
    print(f"{row[0]:<20} {row[1]:<25} {row[2]:<25}")

print("\n" + "=" * 70)
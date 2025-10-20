import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ===== RETE SEMPLICE MA EFFICACE =====
import torch
import torch.nn as nn
import math

# ===== Sinusoidal Time Embedding =====
class TimeEmbedding(nn.Module):
    def __init__(self, dim, max_period=10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t):
        """
        t: shape (batch, 1)
        returns: shape (batch, dim)
        """
        half_dim = self.dim // 2
        freqs = torch.exp(-math.log(self.max_period) * torch.arange(0, half_dim, device=t.device) / half_dim)
        args = t * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


# ===== Residual Block =====
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

    def forward(self, x):
        return x + self.block(x)


# ===== Enhanced Velocity Network =====
class VelocityNetPlusPlus(nn.Module):
    def __init__(self, x_dim=1, t_emb_dim=64, hidden=256, n_blocks=8, dropout=0.1):
        super().__init__()
        self.time_embed = TimeEmbedding(t_emb_dim)
        self.input_proj = nn.Linear(x_dim + t_emb_dim, hidden)

        self.resblocks = nn.ModuleList([
            ResidualBlock(hidden, dropout=0) for _ in range(n_blocks)
        ])

        self.final = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t):
        """
        x: (batch, x_dim)
        t: (batch, 1)
        """
        t_emb = self.time_embed(t)
        h = torch.cat([x, t_emb], dim=-1)
        h = self.input_proj(h)
        for block in self.resblocks:
            h = block(h)
        return self.final(h)


# ===== TRAINING CORRETTO =====
import torch
import torch.nn as nn
import torch.optim as optim

def train_flow_matching(
    trajectories, 
    n_epochs=1500, 
    batch_size=128, 
    lr=1e-4, 
    weight_decay=1e-4,
    device=None,
    clip_grad=1.0,
    patience=1000
):
    n_paths, m = trajectories.shape
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    trajectories = trajectories.to(device)

    model = VelocityNetPlusPlus().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

   
    warmup_epochs = int(0.05 * n_epochs)

    best_loss = float('inf')
    loss_history = []
    epochs_no_improve = 0

    for epoch in range(n_epochs):
        model.train()
        idx = torch.randperm(n_paths)
        trajectories_shuffled = trajectories[idx]

        epoch_loss = 0.0
        n_batches = 0
        mean_vtrue = []
        for i in range(0, n_paths, batch_size):
            batch_trajs = trajectories_shuffled[i:i+batch_size]
            batch_sz = batch_trajs.shape[0]

            j = torch.randint(0, m - 1, (batch_sz,), device=device)
            traj_idx = torch.randint(0, n_paths, (batch_sz,), device=device)

            x_start = batch_trajs[traj_idx, j]
            x_end   = batch_trajs[traj_idx, j + 1]
            
            tau     = torch.rand(batch_sz, 1, device=device)
            x_tau   = (1 - tau) * x_start + tau * x_end
            v_true  = x_end - x_start
            t_norm  = (j.float().unsqueeze(1) + tau) / m
            mean_vtrue.append(v_true.item())
            v_pred = model(x_tau, t_norm)
            loss = torch.mean((v_pred - v_true)**2)
            
            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        loss_history.append(avg_loss)

        # Early stopping
        if True:
            best_loss = avg_loss
            epochs_no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'data_mean': trajectories.mean().item(),
                'data_std': trajectories.std().item()
            }, "flow_matching_best.pt")
            
        else:
            epochs_no_improve += 1
            if epochs_no_improve > patience:
                print(f"⏹ Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

        if (epoch + 1) % 100 == 0 or epoch < 10:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"Mean v_true: {np.mean(mean_vtrue):.6f}")
            mean_vtrue = []
            print(f"Epoch {epoch+1:4d} | Loss: {avg_loss:.6e} | Best: {best_loss:.6e} | LR: {lr_now:.3e}" )

    # Load best model
    checkpoint = torch.load("flow_matching_best.pt", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    return model, checkpoint['data_mean'], checkpoint['data_std'], loss_history

# ===== PLOT LOSS =====
def plot_loss(loss_history):
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Loss completa
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training Loss')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Loss con log scale
    plt.subplot(1, 2, 2)
    plt.semilogy(loss_history, alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss (log scale)')
    plt.title('Training Loss (Log Scale)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_loss.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nStatistiche Loss:")
    print(f"  Loss iniziale: {loss_history[0]:.6f}")
    print(f"  Loss finale: {loss_history[-1]:.6f}")
    print(f"  Loss minima: {min(loss_history):.6f}")
    print(f"  Riduzione: {(1 - loss_history[-1]/loss_history[0])*100:.1f}%")

# ===== MAIN =====
if __name__ == "__main__":
    df = pd.read_csv("american_call_dataset.csv")
    n_steps = 100
    trajectories = torch.tensor(df.iloc[68:69, :n_steps].values, dtype=torch.float32)
    
    print(f"Dataset: {trajectories.shape[0]} traiettorie, {trajectories.shape[1]} punti")
    print(f"Range: [{trajectories.min():.4f}, {trajectories.max():.4f}]")
    print(f"Mean: {trajectories.mean():.4f}, Std: {trajectories.std():.4f}")
    
    # Training con tracking loss
    model, data_mean, data_std, loss_history = train_flow_matching(
        trajectories, 
        n_epochs=10000,  # Ridotto per test
        batch_size=120,
        lr=1e-4
    )
    
    print("\n✓ Training completato!")
    
    # Plotta loss
    plot_loss(loss_history)
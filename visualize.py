import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math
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
            ResidualBlock(hidden, dropout=dropout) for _ in range(n_blocks)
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

def sample_trajectory(model, trajectories, n_steps=1):
    gen_data = []
    dt = 1.0 / n_steps
    m = trajectories.shape[1]
    x = trajectories[0, 0].item()
    
    with torch.no_grad():
        for j in range(m):
            for k in range(0, n_steps):
                tau = k / n_steps
                t = torch.tensor([[tau + j]]) / m
                v = model(torch.tensor([[x]]), t)
                x = x + v.item() * dt
                
                print(v.item())
                gen_data.append(x)
    
    return torch.tensor(gen_data).unsqueeze(0)

if __name__ == "__main__":
    # Carica dati e modello
    n_steps = 100
    df = pd.read_csv("american_call_dataset.csv")
    
    ground_truth = df.iloc[68:69, :n_steps].values
    trajectories = torch.tensor(ground_truth, dtype=torch.float32)
    
    checkpoint = torch.load("flow_matching_best.pt")
    model = VelocityNetPlusPlus()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Generate
    traj_gen = sample_trajectory(model, trajectories)
    
    # Plot
    plt.figure(figsize=(12, 6))
    
    # Originali in blu
    plt.plot(range(n_steps), trajectories.detach().squeeze(), 'bo-', alpha=0.1, linewidth=0.8)
    print(f"Lunghezza originale: {len(trajectories.detach().squeeze())}")
    
    # Generate in rosso
    plt.plot(
        np.arange(0, n_steps + 1e-9, 1)[:-1],
        traj_gen.detach().squeeze(),
        'ro-',
        alpha=0.1,
        linewidth=1.5
    )
    print(f"Lunghezza generata: {len(traj_gen.detach().squeeze())}")
    
    plt.xlabel('Step')
    plt.ylabel('Prezzo')
    plt.title('Blu: Originali | Rosso: Predette')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('trajectories.png', dpi=150)
    plt.show()
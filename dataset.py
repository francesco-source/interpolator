import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

def generate_american_call_paths(S0, K, r, T, sigma, n_paths, n_steps):
    """
    Generate American call option paths using multiplicative random walk (Geometric Brownian Motion).
    Returns:
        S: simulated paths (n_paths x n_steps+1)
        payoffs: payoffs at each step (n_paths x n_steps+1)
    """
    dt = T / n_steps
    S = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0

    for t in range(1, n_steps + 1):
        Z = np.random.randn(n_paths)
        S[:, t] = S[:, t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z)

    payoffs = np.maximum(S - K, 0)
    return S, payoffs

def main():
    parser = argparse.ArgumentParser(description="Generate American call option dataset")
    parser.add_argument("--S0", type=float, default=1.0, help="Initial stock price")
    parser.add_argument("--K", type=float, default=1.0, help="Strike price")
    parser.add_argument("--r", type=float, default=0.5, help="Risk-free interest rate")
    parser.add_argument("--T", type=float, default=1.0, help="Time to maturity (years)")
    parser.add_argument("--sigma", type=float, default=0.2, help="Volatility")
    parser.add_argument("--n_paths", type=int, default=200, help="Number of paths")
    parser.add_argument("--n_steps", type=int, default=1000, help="Number of steps per path")
    parser.add_argument("--csv_path", type=str, default="american_call_dataset.csv", help="Path to save CSV file")
    parser.add_argument("--show_plot", action="store_true", help="Show trajectories plot")

    args = parser.parse_args()

    # Generate paths and payoffs
    S, payoffs = generate_american_call_paths(
        S0=args.S0, K=args.K, r=args.r, T=args.T,
        sigma=args.sigma, n_paths=args.n_paths, n_steps=args.n_steps
    )

    # Save dataset to CSV
    df_paths = pd.DataFrame(S)
    df_payoffs = pd.DataFrame(payoffs)
    dataset = pd.concat([df_paths, df_payoffs.add_prefix("payoff_")], axis=1)
    os.makedirs(os.path.dirname(args.csv_path), exist_ok=True) if os.path.dirname(args.csv_path) else None
    dataset.to_csv(args.csv_path, index=False)
    print(f"Dataset saved to {args.csv_path}")

    if args.show_plot:
        mean_trajectory = S.mean(axis=0)
        steps = np.arange(args.n_steps + 1)

        plt.figure(figsize=(12,6))
        for i in range(args.n_paths):
            plt.plot(steps, S[i, :], color='blue', alpha=0.05)
        plt.plot(steps, mean_trajectory, color='black', lw=2, label='Mean')
        plt.title("Underlying Asset Trajectories with Mean")
        plt.xlabel("Step")
        plt.ylabel("Price S")
        plt.grid(True)
        plt.legend()
        plt.show()


if __name__ == "__main__":
    main()
"""
============================================================
  FDIA Detection — Synthetic Data Generator
  Project: EE-327 | 3rd Year Electrical Engineering
============================================================

Generates a realistic synthetic smart grid dataset that
mirrors the structure of the ruanjiaqi01/False-Data-Injection
-Attack-Dataset (30-bus power system).

Features (60 total):
  - 30 bus voltage magnitudes  (per-unit, ~1.0 pu nominal)
  - 30 bus phase angles        (degrees, ± small deviations)

Labels:
  0 = Normal operation
  1 = FDIA (False Data Injection Attack)

Attack model:
  - Random FDI : adds large noise to a subset of bus measurements
  - Ramp FDI   : gradual drift in voltage/angle readings
  - Stealthy FDI: subtle bias injection (hard to detect)

Run:
  python generate_data.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)

DATA_DIR   = "data"
N_BUSES    = 30        # 30-bus IEEE system
N_NORMAL   = 4000      # normal operation samples
N_ATTACK   = 4000      # total attack samples (split across types)
os.makedirs(DATA_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# Normal operating conditions
# ──────────────────────────────────────────────
def generate_normal(n: int) -> np.ndarray:
    """
    Simulates normal power system state measurements.
    Voltage magnitudes: 0.95 – 1.05 pu  (Gaussian around 1.0)
    Phase angles      : -15  – +15 deg  (Gaussian around 0)
    """
    # Voltage magnitudes — each bus has slightly different mean
    v_means = np.random.uniform(0.97, 1.03, N_BUSES)
    v_stds  = np.random.uniform(0.005, 0.015, N_BUSES)
    V = np.column_stack([
        np.random.normal(v_means[b], v_stds[b], n)
        for b in range(N_BUSES)
    ])
    V = np.clip(V, 0.90, 1.10)

    # Phase angles — each bus offset from reference
    a_means = np.linspace(-12, 12, N_BUSES)
    a_stds  = np.random.uniform(0.1, 0.5, N_BUSES)
    A = np.column_stack([
        np.random.normal(a_means[b], a_stds[b], n)
        for b in range(N_BUSES)
    ])
    A = np.clip(A, -30, 30)

    return np.hstack([V, A])


# ──────────────────────────────────────────────
# Attack types
# ──────────────────────────────────────────────
def generate_random_fdi(n: int) -> np.ndarray:
    """Large random noise on random subset of buses."""
    data = generate_normal(n)
    for i in range(n):
        attacked_buses = np.random.choice(N_BUSES,
                         size=np.random.randint(3, 10), replace=False)
        # Voltage attack
        data[i, attacked_buses] += np.random.uniform(0.05, 0.20,
                                                      len(attacked_buses))
        # Phase angle attack
        data[i, N_BUSES + attacked_buses] += np.random.uniform(
            2.0, 8.0, len(attacked_buses)) * np.random.choice([-1, 1])
    return data


def generate_ramp_fdi(n: int) -> np.ndarray:
    """Gradual ramp injection — cumulative drift."""
    data = generate_normal(n)
    attacked_buses = np.random.choice(N_BUSES, size=5, replace=False)
    ramp = np.linspace(0, 0.15, n)
    for b in attacked_buses:
        data[:, b]            += ramp
        data[:, N_BUSES + b]  += ramp * 5
    return data


def generate_stealthy_fdi(n: int) -> np.ndarray:
    """
    Subtle constant bias — stays within plausible limits
    to mimic stealthy attacks described in the research paper.
    """
    data = generate_normal(n)
    for i in range(n):
        attacked_buses = np.random.choice(N_BUSES, size=4, replace=False)
        # Small but consistent bias
        data[i, attacked_buses]           += np.random.uniform(0.02, 0.06,
                                             len(attacked_buses))
        data[i, N_BUSES + attacked_buses] += np.random.uniform(0.5, 1.5,
                                             len(attacked_buses))
    return data


# ──────────────────────────────────────────────
# Build combined dataset
# ──────────────────────────────────────────────
def build_dataset():
    print("[INFO] Generating normal operation data...")
    X_normal = generate_normal(N_NORMAL)

    n_each = N_ATTACK // 3
    print("[INFO] Generating Random FDI attack data...")
    X_rand   = generate_random_fdi(n_each)
    print("[INFO] Generating Ramp FDI attack data...")
    X_ramp   = generate_ramp_fdi(n_each)
    print("[INFO] Generating Stealthy FDI attack data...")
    X_stlth  = generate_stealthy_fdi(N_ATTACK - 2*n_each)

    X_attack = np.vstack([X_rand, X_ramp, X_stlth])

    y_normal = np.zeros(len(X_normal), dtype=int)
    y_attack = np.ones(len(X_attack),  dtype=int)

    X = np.vstack([X_normal, X_attack])
    y = np.hstack([y_normal, y_attack])

    # Build column names
    v_cols = [f"V_bus_{i+1}"   for i in range(N_BUSES)]
    a_cols = [f"Ang_bus_{i+1}" for i in range(N_BUSES)]
    cols   = v_cols + a_cols + ["label"]

    df = pd.DataFrame(np.column_stack([X, y]), columns=cols)
    df["label"] = df["label"].astype(int)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    out_path = os.path.join(DATA_DIR, "fdia_dataset.csv")
    df.to_csv(out_path, index=False)
    print(f"\n[INFO] Dataset saved → {out_path}")
    print(f"       Total samples : {len(df)}")
    print(f"       Normal samples: {(df['label']==0).sum()}")
    print(f"       Attack samples: {(df['label']==1).sum()}")
    print(f"       Features      : {df.shape[1]-1}")
    return df


# ──────────────────────────────────────────────
# Visualise dataset distributions
# ──────────────────────────────────────────────
def visualise(df: pd.DataFrame):
    os.makedirs("results", exist_ok=True)
    normal = df[df["label"] == 0]
    attack = df[df["label"] == 1]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Smart Grid Dataset — Feature Distributions",
                 fontsize=13, fontweight="bold")

    # Plot 1: Voltage distribution for bus 1
    axes[0].hist(normal["V_bus_1"], bins=50, alpha=0.7,
                 color="#3498db", label="Normal")
    axes[0].hist(attack["V_bus_1"], bins=50, alpha=0.7,
                 color="#e74c3c", label="FDIA Attack")
    axes[0].set_title("Bus 1 — Voltage Magnitude (pu)")
    axes[0].set_xlabel("Voltage (pu)")
    axes[0].legend()

    # Plot 2: Phase angle distribution for bus 1
    axes[1].hist(normal["Ang_bus_1"], bins=50, alpha=0.7,
                 color="#3498db", label="Normal")
    axes[1].hist(attack["Ang_bus_1"], bins=50, alpha=0.7,
                 color="#e74c3c", label="FDIA Attack")
    axes[1].set_title("Bus 1 — Phase Angle (deg)")
    axes[1].set_xlabel("Phase Angle (°)")
    axes[1].legend()

    # Plot 3: Class distribution pie
    counts = [len(normal), len(attack)]
    axes[2].pie(counts, labels=["Normal", "FDIA Attack"],
                colors=["#3498db", "#e74c3c"],
                autopct="%1.1f%%", startangle=140,
                textprops={"fontsize": 12})
    axes[2].set_title("Class Distribution")

    plt.tight_layout()
    out = os.path.join("results", "dataset_distribution.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[INFO] Dataset plot saved → {out}")


if __name__ == "__main__":
    print("=" * 55)
    print("  FDIA Dataset Generator")
    print("=" * 55)
    df = build_dataset()
    visualise(df)
    print("\n[INFO] Done! Now run:  python train.py\n")

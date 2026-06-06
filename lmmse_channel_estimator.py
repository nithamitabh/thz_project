"""LMMSE channel estimation utilities for generated DeepMIMO datasets.

This module loads noisy pilot observations and true channels from the generated
artifacts, estimates covariance matrices from data, performs LMMSE estimation,
and reports MSE/NMSE metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class LMMSEConfig:
    data_dir: Path = Path("generated")
    snr_db: float = 10.0
    max_users: int | None = None
    save_plots: bool = True
    plot_user_index: int = 0


def _snr_tag(snr_db: float) -> str:
    return str(float(snr_db)).replace(".", "p")


def load_dataset_for_snr(data_dir: Path, snr_db: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Y (noisy), H_true (label), and pilot matrix for one SNR.

    Returns:
        y_noisy: shape (num_users, num_antennas, pilot_length)
        h_true: shape (num_users, num_antennas, num_subcarriers)
        pilots: shape (num_subcarriers, pilot_length)
    """
    tag = _snr_tag(snr_db)
    y_path = data_dir / f"X_noisy_complex_snr_{tag}dB.npy"
    h_path = data_dir / f"Y_true_complex_snr_{tag}dB.npy"
    p_path = data_dir / "orthogonal_pilots.npy"

    if not y_path.exists() or not h_path.exists() or not p_path.exists():
        raise FileNotFoundError(
            "Required files are missing. Expected: "
            f"{y_path.name}, {h_path.name}, {p_path.name}"
        )

    y_noisy = np.load(y_path)
    h_true = np.load(h_path)
    pilots = np.load(p_path)
    return y_noisy, h_true, pilots


def estimate_noise_variance(y_noisy: np.ndarray, h_true: np.ndarray, pilots: np.ndarray) -> float:
    """Estimate noise variance from Y - H*P when true H is available.

    This is useful for benchmarking and sanity checks.
    """
    signal = np.matmul(h_true, pilots)
    noise = y_noisy - signal
    return float(np.mean(np.abs(noise) ** 2))


def estimate_covariances_from_data(
    h_true: np.ndarray,
    y_noisy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate R_hy and R_yy from data samples.

    Samples are collected across user and antenna dimensions.
    For each sample:
      h in C^(K), y in C^(L)

    Returns:
      R_hy in C^(K x L)
      R_yy in C^(L x L)
    """
    if h_true.shape[0] != y_noisy.shape[0] or h_true.shape[1] != y_noisy.shape[1]:
        raise ValueError("h_true and y_noisy must match on user and antenna dimensions")

    h_samples = h_true.reshape(-1, h_true.shape[-1])
    y_samples = y_noisy.reshape(-1, y_noisy.shape[-1])

    h_mean = np.mean(h_samples, axis=0, keepdims=True)
    y_mean = np.mean(y_samples, axis=0, keepdims=True)
    h_centered = h_samples - h_mean
    y_centered = y_samples - y_mean

    n = h_centered.shape[0]
    r_hy = (h_centered.conj().T @ y_centered) / n
    r_yy = (y_centered.conj().T @ y_centered) / n
    return r_hy.astype(np.complex64), r_yy.astype(np.complex64)


def lmmse_estimate(
    y_noisy: np.ndarray,
    r_hy: np.ndarray,
    r_yy: np.ndarray,
    noise_variance: float,
    diagonal_loading: float = 1e-8,
) -> np.ndarray:
    """Perform LMMSE estimation using H_hat = R_hy * R_yy^{-1} * Y.

    Args:
        y_noisy: (U, M, L)
        r_hy: (K, L)
        r_yy: (L, L)
        noise_variance: scalar variance of AWGN

    Returns:
        h_hat: (U, M, K)
    """
    l_dim = r_yy.shape[0]
    reg = (noise_variance + diagonal_loading) * np.eye(l_dim, dtype=np.complex64)
    inv_term = np.linalg.inv(r_yy + reg)
    w = r_hy @ inv_term  # (K, L)

    y_samples = y_noisy.reshape(-1, y_noisy.shape[-1])  # (S, L)
    h_hat_samples = y_samples @ w.T  # (S, K)
    h_hat = h_hat_samples.reshape(y_noisy.shape[0], y_noisy.shape[1], r_hy.shape[0])
    return h_hat.astype(np.complex64)


def evaluate_estimation(h_true: np.ndarray, h_hat: np.ndarray) -> Dict[str, float]:
    """Compute MSE and NMSE for channel estimation."""
    if h_true.shape != h_hat.shape:
        raise ValueError("h_true and h_hat must have identical shape")

    err = h_true - h_hat
    mse = float(np.mean(np.abs(err) ** 2))
    nmse = float(mse / max(np.mean(np.abs(h_true) ** 2), 1e-12))

    return {
        "mse": mse,
        "nmse": nmse,
        "nmse_db": float(10.0 * np.log10(max(nmse, 1e-20))),
    }


def compare_true_vs_estimated(
    h_true: np.ndarray,
    h_hat: np.ndarray,
    user_index: int,
    output_dir: Path,
) -> Tuple[Path, int, float]:
    """Save side-by-side magnitude heatmaps for true vs estimated channels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    idx = int(np.clip(user_index, 0, h_true.shape[0] - 1))

    user_power = np.mean(np.abs(h_true) ** 2, axis=(1, 2))
    if user_power[idx] < 1e-10:
        idx = int(np.argmax(user_power))

    true_mag = np.abs(h_true[idx])
    est_mag = np.abs(h_hat[idx])
    vmax = float(np.percentile(np.concatenate([true_mag.ravel(), est_mag.ravel()]), 99.0))
    if vmax <= 0.0:
        vmax = 1.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)

    im0 = axes[0].imshow(true_mag, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=vmax)
    axes[0].set_title("|H_true|")
    axes[0].set_xlabel("Subcarrier Index")
    axes[0].set_ylabel("Antenna Index")

    im1 = axes[1].imshow(est_mag, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=vmax)
    axes[1].set_title("|H_hat (LMMSE)|")
    axes[1].set_xlabel("Subcarrier Index")

    fig.colorbar(im1, ax=axes.ravel().tolist(), label="Magnitude")

    out_path = output_dir / "lmmse_true_vs_estimated_heatmap.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path, idx, float(user_power[idx])


def run_lmmse_test(cfg: LMMSEConfig) -> Dict[str, float]:
    """Simple test script that runs full LMMSE pipeline and prints metrics."""
    y_noisy, h_true, pilots = load_dataset_for_snr(cfg.data_dir, cfg.snr_db)

    if cfg.max_users is not None:
        n_users = min(cfg.max_users, y_noisy.shape[0])
        y_noisy = y_noisy[:n_users]
        h_true = h_true[:n_users]

    noise_variance = estimate_noise_variance(y_noisy, h_true, pilots)
    r_hy, r_yy = estimate_covariances_from_data(h_true, y_noisy)

    h_hat = lmmse_estimate(
        y_noisy=y_noisy,
        r_hy=r_hy,
        r_yy=r_yy,
        noise_variance=noise_variance,
    )

    metrics = evaluate_estimation(h_true, h_hat)

    print("LMMSE Evaluation")
    print(f"Users: {h_true.shape[0]}, Antennas: {h_true.shape[1]}, Subcarriers: {h_true.shape[2]}")
    print(f"Pilot length: {y_noisy.shape[2]}")
    print(f"Estimated noise variance: {noise_variance:.6e}")
    print(f"MSE:  {metrics['mse']:.6e}")
    print(f"NMSE: {metrics['nmse']:.6e}")
    print(f"NMSE (dB): {metrics['nmse_db']:.3f} dB")

    if cfg.save_plots:
        plot_path, used_user_idx, used_user_power = compare_true_vs_estimated(
            h_true=h_true,
            h_hat=h_hat,
            user_index=cfg.plot_user_index,
            output_dir=cfg.data_dir,
        )
        print(f"Comparison plot saved at: {plot_path.resolve()}")
        print(f"Comparison user index: {used_user_idx}, user power: {used_user_power:.6e}")

    return metrics


if __name__ == "__main__":
    run_lmmse_test(LMMSEConfig())

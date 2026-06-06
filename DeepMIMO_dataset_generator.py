"""DeepMIMO dataset generator with RIS-assisted channels and pilot simulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple
import json

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import DeepMIMOv3 as dm


@dataclass(frozen=True)
class GeneratorConfig:
    dataset_root: Path = Path("Datasets")
    scenario: str = "asu_campus_3p5"
    output_dir: Path = Path("generated")

    # THz emulation
    carrier_freq_hz: float = 300e9
    num_paths: int = 3

    # MIMO: 8x8 BS, single-antenna UE
    bs_shape: Tuple[int, int] = (8, 8)
    ue_shape: Tuple[int, int] = (1, 1)

    num_subcarriers: int = 64
    ofdm_bandwidth_hz: float = 100e6
    max_users: int = 8192

    # RIS setup
    ris_num_elements: int = 64
    ris_phase_mode: str = "random"  # "random" or "equal"
    ris_equal_phase_rad: float = 0.0
    ris_chunk_size: int = 512

    # Pilot/noise setup
    pilot_length: int = 16
    tx_power: float = 1.0
    snr_db_list: Tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0)
    random_seed: int = 7

    # Visualization
    heatmap_user_index: int = 0
    heatmap_enabled: bool = True

    # Federated learning setup
    federated_num_clients: int = 8
    federated_split_mode: str = "non_iid"  # "iid" or "non_iid"
    federated_snr_db_range: Tuple[float, float] = (0.0, 20.0)
    federated_channel_scaling: bool = True
    federated_channel_scaling_range: Tuple[float, float] = (0.7, 1.3)
    federated_reference_snr_db: float = 10.0


class ChannelDatasetBuilder:
    def __init__(self, cfg: GeneratorConfig) -> None:
        self.cfg = cfg

    def _scenario_dir(self) -> Path:
        return self.cfg.dataset_root / self.cfg.scenario

    def _validate_layout(self) -> None:
        scenario_dir = self._scenario_dir()
        if not scenario_dir.exists():
            raise FileNotFoundError(f"Scenario not found: {scenario_dir.resolve()}")

    def _build_deepmimo_params(self) -> Dict[str, Any]:
        p = dm.default_params()
        p["dataset_folder"] = str(self.cfg.dataset_root)
        p["scenario"] = self.cfg.scenario
        p["active_BS"] = np.array([1])
        p["num_paths"] = int(self.cfg.num_paths)
        p["enable_BS2BS"] = 0
        p["OFDM_channels"] = 1

        p["bs_antenna"]["shape"] = np.array([self.cfg.bs_shape[0], self.cfg.bs_shape[1]], dtype=int)
        p["ue_antenna"]["shape"] = np.array([self.cfg.ue_shape[0], self.cfg.ue_shape[1]], dtype=int)

        p["OFDM"]["subcarriers"] = int(self.cfg.num_subcarriers)
        p["OFDM"]["selected_subcarriers"] = np.arange(self.cfg.num_subcarriers, dtype=int)
        p["OFDM"]["bandwidth"] = self.cfg.ofdm_bandwidth_hz / 1e9
        return p

    @staticmethod
    def _extract_api_channel(dataset: Any) -> np.ndarray:
        channels = dataset[0]["user"]["channel"]
        if channels.ndim != 4:
            raise ValueError(f"Expected rank-4 channel tensor, got rank {channels.ndim}")
        if channels.shape[1] != 1:
            raise ValueError(f"Expected ue_ant=1 for single-antenna user, got shape {channels.shape}")
        return channels[:, 0, :, :].astype(np.complex64, copy=False)

    @staticmethod
    def normalize_channel_power(h: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        power = np.mean(np.abs(h) ** 2, axis=(1, 2), keepdims=True)
        return h / np.sqrt(np.maximum(power, eps))

    @staticmethod
    def complex_to_stacked_real_imag(x: np.ndarray) -> np.ndarray:
        return np.stack([x.real, x.imag], axis=1).astype(np.float32, copy=False)

    def _load_sharded_matrix(self, stem: str) -> np.ndarray:
        files = sorted(self._scenario_dir().glob(f"{stem}_t001_tx000_r*.mat"))
        if not files:
            raise FileNotFoundError(f"No files found for pattern: {stem}_t001_tx000_r*.mat")

        arrays: List[np.ndarray] = []
        for path in files:
            mat = sio.loadmat(path)
            if stem not in mat:
                raise KeyError(f"Variable '{stem}' not found in {path}")
            arrays.append(mat[stem])
        return np.concatenate(arrays, axis=0)

    def _load_bandwidth_from_json(self) -> float:
        params_json = self._scenario_dir() / "params.json"
        if not params_json.exists():
            return self.cfg.ofdm_bandwidth_hz

        with params_json.open("r", encoding="utf-8") as f:
            data = json.load(f)

        bw = data.get("rt_params", {}).get("raw_params", {}).get("waveform", {}).get("bandwidth")
        return float(bw) if bw is not None else self.cfg.ofdm_bandwidth_hz

    def _upa_response(self, aod_az_deg: np.ndarray, aod_el_deg: np.ndarray) -> np.ndarray:
        ny, nz = self.cfg.bs_shape
        y_idx = np.tile(np.arange(ny), nz).astype(np.float32)
        z_idx = np.repeat(np.arange(nz), ny).astype(np.float32)

        phi = np.deg2rad(aod_az_deg)
        theta = np.deg2rad(90.0 - aod_el_deg)

        kd = np.pi
        phase = 1j * kd * (
            y_idx[:, None] * (np.sin(theta) * np.sin(phi))[None, :]
            + z_idx[:, None] * np.cos(theta)[None, :]
        )
        return np.exp(phase).astype(np.complex64)

    def _generate_from_json_shards(self) -> np.ndarray:
        aod_az = self._load_sharded_matrix("aod_az")
        aod_el = self._load_sharded_matrix("aod_el")
        delay = self._load_sharded_matrix("delay")
        power_dbm = self._load_sharded_matrix("power")
        phase_deg = self._load_sharded_matrix("phase")

        num_users = min(power_dbm.shape[0], self.cfg.max_users)
        aod_az = aod_az[:num_users]
        aod_el = aod_el[:num_users]
        delay = delay[:num_users]
        power_dbm = power_dbm[:num_users]
        phase_deg = phase_deg[:num_users]

        m = self.cfg.bs_shape[0] * self.cfg.bs_shape[1]
        k = self.cfg.num_subcarriers

        bw = self._load_bandwidth_from_json()
        subcarrier_spacing = bw / k
        subcarrier_freq = (np.arange(k) - k // 2) * subcarrier_spacing

        h = np.zeros((num_users, m, k), dtype=np.complex64)

        for u in range(num_users):
            valid = np.isfinite(power_dbm[u]) & np.isfinite(delay[u]) & (delay[u] > 0.0) & (power_dbm[u] > -300.0)
            idx = np.where(valid)[0]
            if idx.size == 0:
                continue

            strongest = idx[np.argsort(power_dbm[u, idx])[::-1][: self.cfg.num_paths]]
            p_lin = np.power(10.0, power_dbm[u, strongest] / 10.0)
            alpha = np.sqrt(p_lin) * np.exp(1j * np.deg2rad(phase_deg[u, strongest]))

            a_bs = self._upa_response(aod_az[u, strongest], aod_el[u, strongest])
            delay_phase = np.exp(-1j * 2.0 * np.pi * delay[u, strongest][:, None] * subcarrier_freq[None, :])
            h[u] = a_bs @ (alpha[:, None] * delay_phase)

        return h

    def _build_ris_projection(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        k = self.cfg.num_subcarriers
        n = self.cfg.ris_num_elements
        n_eff = min(k, n)

        real = rng.standard_normal((k, n_eff), dtype=np.float32)
        imag = rng.standard_normal((k, n_eff), dtype=np.float32)
        rand = (real + 1j * imag).astype(np.complex64)
        q, _ = np.linalg.qr(rand)

        b = np.zeros((k, n), dtype=np.complex64)
        b[:, :n_eff] = q[:, :n_eff].astype(np.complex64)
        b_h = b.conj().T
        return b, b_h

    def generate_ris_phase_matrix(self, num_users: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        n = self.cfg.ris_num_elements
        mode = self.cfg.ris_phase_mode.lower().strip()

        if mode == "random":
            theta = rng.uniform(0.0, 2.0 * np.pi, size=(num_users, n)).astype(np.float32)
        elif mode == "equal":
            theta = np.full((num_users, n), fill_value=float(self.cfg.ris_equal_phase_rad), dtype=np.float32)
        else:
            raise ValueError("ris_phase_mode must be either 'random' or 'equal'")

        phi = np.exp(1j * theta).astype(np.complex64)
        return theta, phi

    @staticmethod
    def split_channel_into_ar_ru(h_batch: np.ndarray, b: np.ndarray, b_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # H_AR: (batch, M, N), H_RU: (batch, N, K)
        h_ar = np.matmul(h_batch, b).astype(np.complex64, copy=False)
        h_ru = np.broadcast_to(b_h[None, :, :], (h_batch.shape[0], b_h.shape[0], b_h.shape[1])).copy()
        return h_ar, h_ru

    @staticmethod
    def compute_effective_channel(h_ar: np.ndarray, h_ru: np.ndarray, phi: np.ndarray) -> np.ndarray:
        # Phi is represented by its diagonal entries, shape (batch, N).
        # H_eff = H_AR * diag(phi) * H_RU
        return np.matmul(h_ar * phi[:, None, :], h_ru).astype(np.complex64, copy=False)

    def apply_ris_assistance(self, h: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        rng = np.random.default_rng(self.cfg.random_seed)
        num_users = h.shape[0]
        b, b_h = self._build_ris_projection(rng)
        theta, phi = self.generate_ris_phase_matrix(num_users=num_users, rng=rng)

        h_eff = np.zeros_like(h, dtype=np.complex64)
        chunk = max(1, int(self.cfg.ris_chunk_size))

        for start in range(0, num_users, chunk):
            end = min(start + chunk, num_users)
            h_chunk = h[start:end]
            h_ar, h_ru = self.split_channel_into_ar_ru(h_chunk, b, b_h)
            h_eff[start:end] = self.compute_effective_channel(h_ar, h_ru, phi[start:end])

        info = {
            "theta": theta,
            "phi": phi,
            "projection": b,
            "projection_h": b_h,
        }
        return h_eff, info

    def generate_true_channel(self) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        self._validate_layout()

        backend = "deepmimo_api"
        try:
            params = self._build_deepmimo_params()
            dataset = dm.generate_data(params)
            h_raw = self._extract_api_channel(dataset)
        except Exception as ex:
            backend = "json_shard_fallback"
            print(f"DeepMIMO API path unavailable for this scenario ({ex}).")
            print("Falling back to JSON-shard channel construction.")
            h_raw = self._generate_from_json_shards()

        h_base = self.normalize_channel_power(h_raw)
        h_eff, ris = self.apply_ris_assistance(h_base)
        h_true = self.normalize_channel_power(h_eff)

        meta = {
            "backend": backend,
            "scenario": self.cfg.scenario,
            "carrier_freq_hz": self.cfg.carrier_freq_hz,
            "num_paths": self.cfg.num_paths,
            "bs_shape": self.cfg.bs_shape,
            "ue_shape": self.cfg.ue_shape,
            "num_subcarriers": self.cfg.num_subcarriers,
            "ris_num_elements": self.cfg.ris_num_elements,
            "ris_phase_mode": self.cfg.ris_phase_mode,
            "h_shape": tuple(h_true.shape),
        }
        return h_true, meta, ris

    def plot_channel_magnitude_heatmap(self, h: np.ndarray) -> Tuple[Path, int, float]:
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        requested_idx = int(np.clip(self.cfg.heatmap_user_index, 0, h.shape[0] - 1))
        user_power = np.mean(np.abs(h) ** 2, axis=(1, 2))

        # If requested user is near-zero, switch to the strongest user for visibility.
        if user_power[requested_idx] < 1e-10:
            user_idx = int(np.argmax(user_power))
        else:
            user_idx = requested_idx

        mag = np.abs(h[user_idx])
        vmax = float(np.percentile(mag, 99.0))
        if vmax <= 0.0:
            vmax = 1.0

        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(mag, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(f"|H_eff| Heatmap (User {user_idx})")
        ax.set_xlabel("Subcarrier Index")
        ax.set_ylabel("Antenna Index")
        fig.colorbar(im, ax=ax, label="Magnitude")
        fig.tight_layout()

        out_path = self.cfg.output_dir / "H_eff_magnitude_heatmap.png"
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path, user_idx, float(user_power[user_idx])

    def generate_orthogonal_pilots(self, length: int | None = None) -> np.ndarray:
        l_p = int(self.cfg.pilot_length if length is None else length)
        k = self.cfg.num_subcarriers
        if l_p <= 0 or l_p > k:
            raise ValueError(f"pilot_length must be in [1, {k}], got {l_p}")

        n = np.arange(k, dtype=np.float32)[:, None]
        m = np.arange(l_p, dtype=np.float32)[None, :]
        pilots = np.exp(-1j * 2.0 * np.pi * n * m / k) / np.sqrt(k)
        return pilots.astype(np.complex64)

    @staticmethod
    def _complex_awgn(shape: Tuple[int, ...], noise_var: float, rng: np.random.Generator) -> np.ndarray:
        sigma = np.sqrt(noise_var / 2.0)
        nr = rng.standard_normal(shape, dtype=np.float32)
        ni = rng.standard_normal(shape, dtype=np.float32)
        return (sigma * nr + 1j * sigma * ni).astype(np.complex64)

    def simulate_received_signal(
        self,
        h_true: np.ndarray,
        pilots: np.ndarray,
        snr_db: float,
        tx_power: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(self.cfg.random_seed)

        p_tx = float(self.cfg.tx_power if tx_power is None else tx_power)
        signal = np.sqrt(p_tx) * np.matmul(h_true, pilots)

        signal_power = np.mean(np.abs(signal) ** 2)
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_var = signal_power / snr_linear
        noise = self._complex_awgn(signal.shape, noise_var, rng)
        y_noisy = signal + noise
        return y_noisy.astype(np.complex64)

    def build_xy_pairs(
        self,
        h_true: np.ndarray,
        pilots: np.ndarray,
        snr_db: float,
        rng: np.random.Generator | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_noisy = self.simulate_received_signal(h_true=h_true, pilots=pilots, snr_db=snr_db, rng=rng)
        y_true = h_true.astype(np.complex64, copy=False)

        x_features = self.complex_to_stacked_real_imag(x_noisy)
        y_labels = self.complex_to_stacked_real_imag(y_true)
        return x_noisy, y_true, x_features, y_labels

    @staticmethod
    def batch_generator(
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        rng: np.random.Generator | None = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if x.shape[0] != y.shape[0]:
            raise ValueError("X and Y must have the same number of samples")

        if rng is None:
            rng = np.random.default_rng(0)

        idx = np.arange(x.shape[0])
        if shuffle:
            rng.shuffle(idx)

        for start in range(0, x.shape[0], batch_size):
            sel = idx[start:start + batch_size]
            yield x[sel], y[sel]

    def save_all(
        self,
        h_true: np.ndarray,
        meta: Dict[str, Any],
        ris: Dict[str, Any],
    ) -> Tuple[Dict[float, Dict[str, Tuple[int, ...]]], Path | None, int | None, float | None]:
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        np.save(self.cfg.output_dir / "H_true_complex.npy", h_true)
        np.save(self.cfg.output_dir / "H_true_features.npy", self.complex_to_stacked_real_imag(h_true))
        np.save(self.cfg.output_dir / "RIS_theta.npy", ris["theta"])
        np.save(self.cfg.output_dir / "RIS_phi_diag.npy", ris["phi"])

        pilots = self.generate_orthogonal_pilots(self.cfg.pilot_length)
        np.save(self.cfg.output_dir / "orthogonal_pilots.npy", pilots)

        rng = np.random.default_rng(self.cfg.random_seed)
        summary: Dict[float, Dict[str, Tuple[int, ...]]] = {}

        for snr_db in self.cfg.snr_db_list:
            x_noisy, y_true, x_features, y_labels = self.build_xy_pairs(
                h_true=h_true,
                pilots=pilots,
                snr_db=float(snr_db),
                rng=rng,
            )

            snr_tag = str(snr_db).replace(".", "p")
            np.save(self.cfg.output_dir / f"X_noisy_complex_snr_{snr_tag}dB.npy", x_noisy)
            np.save(self.cfg.output_dir / f"Y_true_complex_snr_{snr_tag}dB.npy", y_true)
            np.save(self.cfg.output_dir / f"X_features_snr_{snr_tag}dB.npy", x_features)
            np.save(self.cfg.output_dir / f"Y_labels_snr_{snr_tag}dB.npy", y_labels)

            summary[float(snr_db)] = {
                "X_features": tuple(x_features.shape),
                "Y_labels": tuple(y_labels.shape),
                "X_complex": tuple(x_noisy.shape),
                "Y_complex": tuple(y_true.shape),
            }

        meta_out = dict(meta)
        meta_out.update(
            {
                "pilot_length": self.cfg.pilot_length,
                "tx_power": self.cfg.tx_power,
                "snr_db_list": self.cfg.snr_db_list,
            }
        )
        np.save(self.cfg.output_dir / "dataset_metadata.npy", meta_out)

        heatmap_path: Path | None = None
        heatmap_user_idx: int | None = None
        heatmap_user_power: float | None = None
        if self.cfg.heatmap_enabled:
            heatmap_path, heatmap_user_idx, heatmap_user_power = self.plot_channel_magnitude_heatmap(h_true)

        return summary, heatmap_path, heatmap_user_idx, heatmap_user_power


def _add_noise_for_target_snr(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal_power = float(np.mean(np.abs(x) ** 2))
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_var = signal_power / max(snr_linear, 1e-12)

    if np.iscomplexobj(x):
        sigma = np.sqrt(noise_var / 2.0)
        noise = sigma * (
            rng.standard_normal(x.shape).astype(np.float32)
            + 1j * rng.standard_normal(x.shape).astype(np.float32)
        )
        return (x + noise).astype(x.dtype, copy=False)

    sigma = np.sqrt(noise_var)
    noise = sigma * rng.standard_normal(x.shape).astype(np.float32)
    return (x + noise).astype(x.dtype, copy=False)


def create_federated_dataset(
    X: np.ndarray,
    Y: np.ndarray,
    num_clients: int,
    split_mode: str = "non_iid",
    snr_db_range: Tuple[float, float] = (0.0, 20.0),
    channel_scaling: bool = False,
    channel_scaling_range: Tuple[float, float] = (0.8, 1.2),
    random_seed: int = 0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Create federated dataset dictionary: {"client_i": (Xi, Yi), ...}."""
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of samples")
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if split_mode not in {"iid", "non_iid"}:
        raise ValueError("split_mode must be either 'iid' or 'non_iid'")

    rng = np.random.default_rng(random_seed)
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    if split_mode == "iid":
        split_indices = np.array_split(indices, num_clients)
    else:
        # Non-IID subset sizes: uneven partitions using Dirichlet sampling.
        props = rng.dirichlet(alpha=np.full(num_clients, 0.5, dtype=np.float64))
        if n_samples >= num_clients:
            counts = np.ones(num_clients, dtype=int)
            remaining = n_samples - num_clients
            if remaining > 0:
                extra = np.floor(props * remaining).astype(int)
                extra[0] += remaining - int(np.sum(extra))
                counts += extra
        else:
            # If samples are fewer than clients, some empty clients are unavoidable.
            counts = np.zeros(num_clients, dtype=int)
            counts[:n_samples] = 1

        split_indices = []
        start = 0
        for c in counts:
            end = start + int(c)
            split_indices.append(indices[start:end])
            start = end

    clients: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    snr_lo, snr_hi = snr_db_range
    scl_lo, scl_hi = channel_scaling_range

    for i, idx in enumerate(split_indices, start=1):
        x_i = X[idx].copy()
        y_i = Y[idx].copy()

        if split_mode == "non_iid" and x_i.shape[0] > 0:
            client_snr = float(rng.uniform(snr_lo, snr_hi))
            x_i = _add_noise_for_target_snr(x_i, snr_db=client_snr, rng=rng)

            if channel_scaling:
                scale = float(rng.uniform(scl_lo, scl_hi))
                x_i = (x_i * scale).astype(x_i.dtype, copy=False)
                y_i = (y_i * scale).astype(y_i.dtype, copy=False)

        clients[f"client_{i}"] = (x_i, y_i)

    return clients


def save_federated_dataset(client_data: Dict[str, Tuple[np.ndarray, np.ndarray]], output_dir: Path) -> None:
    """Save each client dataset separately as .npz files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for client_id, (x_i, y_i) in client_data.items():
        np.savez_compressed(output_dir / f"{client_id}.npz", X=x_i, Y=y_i)


def main() -> None:
    cfg = GeneratorConfig()
    builder = ChannelDatasetBuilder(cfg)

    h_true, meta, ris = builder.generate_true_channel()
    summary, heatmap_path, heatmap_user_idx, heatmap_user_power = builder.save_all(h_true, meta, ris)

    # Build federated dataset from a selected SNR feature-label pair.
    snr_tag = str(cfg.federated_reference_snr_db).replace(".", "p")
    x_ref_path = cfg.output_dir / f"X_features_snr_{snr_tag}dB.npy"
    y_ref_path = cfg.output_dir / f"Y_labels_snr_{snr_tag}dB.npy"
    if not x_ref_path.exists() or not y_ref_path.exists():
        raise FileNotFoundError(
            "Reference SNR feature files not found for federated split: "
            f"{x_ref_path.name}, {y_ref_path.name}"
        )

    x_ref = np.load(x_ref_path)
    y_ref = np.load(y_ref_path)
    federated_data = create_federated_dataset(
        X=x_ref,
        Y=y_ref,
        num_clients=cfg.federated_num_clients,
        split_mode=cfg.federated_split_mode,
        snr_db_range=cfg.federated_snr_db_range,
        channel_scaling=cfg.federated_channel_scaling,
        channel_scaling_range=cfg.federated_channel_scaling_range,
        random_seed=cfg.random_seed,
    )
    federated_dir = cfg.output_dir / "federated"
    save_federated_dataset(federated_data, federated_dir)

    federated_shapes = {
        cid: (data[0].shape, data[1].shape) for cid, data in federated_data.items()
    }

    print("Generation completed.")
    print(f"Backend: {meta['backend']}")
    print(f"True channel H_eff shape (users, antennas, subcarriers): {h_true.shape}")
    print(f"RIS elements: {cfg.ris_num_elements}")
    print(f"RIS phase mode: {cfg.ris_phase_mode}")
    print(f"Pilot length: {cfg.pilot_length}")
    print(f"SNR list (dB): {cfg.snr_db_list}")
    for snr_db, shapes in summary.items():
        print(f"SNR {snr_db} dB -> X {shapes['X_features']} | Y {shapes['Y_labels']}")
    if heatmap_path is not None:
        print(f"Heatmap saved at: {heatmap_path.resolve()}")
        print(f"Heatmap user index: {heatmap_user_idx}, power: {heatmap_user_power:.4e}")
    print(f"Federated split mode: {cfg.federated_split_mode}")
    print(f"Federated clients: {cfg.federated_num_clients}")
    print(f"Federated source SNR (dB): {cfg.federated_reference_snr_db}")
    for cid, (x_shape, y_shape) in federated_shapes.items():
        print(f"{cid}: X {x_shape}, Y {y_shape}")
    print(f"Federated datasets saved in: {federated_dir.resolve()}")
    print(f"Saved outputs in: {cfg.output_dir.resolve()}")


if __name__ == "__main__":
    main()

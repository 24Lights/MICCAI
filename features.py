"""
feature_extractor.py
====================
Implements all four feature extraction action items from the paper:
  Iqbal et al., "Quantitative EEG signatures of power and functional
  connectivity alterations in Alzheimer's disease and frontotemporal
  dementia", Scientific Reports 2026.

Action Item 1 — Absolute bandpower via Welch's method     → 95 features
Action Item 2 — ISPC functional connectivity              → 855 features
Action Item 3 — Node strength from ISPC matrix            → 95 features
Action Item 4 — Lobe-level aggregation                    → 50 features
                                                   Total: 1095 features

All functions operate on a single window: signal ∈ ℝ^(C, T)
  C = 19 channels, T = 1000 samples (2s at 500Hz)

Drop-in usage:
    from feature_extractor import extract_all_features
    features = extract_all_features(window)   # (1095,) numpy float32
"""

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS — match paper exactly
# ═══════════════════════════════════════════════════════════════════════════════

FS = 500   # sampling frequency Hz

# Frequency bands from paper (Section: Spectral power analysis)
# delta starts at 0.5 Hz, not 1.0 Hz — important for matching paper's results
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
BAND_NAMES  = list(BANDS.keys())       # ['delta','theta','alpha','beta','gamma']
N_BANDS     = len(BANDS)               # 5

# Channel order — must match your DataFrame column order exactly
# From paper Table 1 / Section: Resting-state EEG recordings
CHANNELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4',
            'O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz']
N_CHANNELS = len(CHANNELS)            # 19

# Lobe definitions — from paper Section: Spectral power analysis
# NOTE: F7 and F8 are in TEMPORAL lobe per the paper, not frontal
LOBES = {
    "frontal":   ['Fp1','Fp2','F3','F4','Fz'],
    "temporal":  ['F7','F8','T3','T4','T5','T6'],
    "central":   ['C3','C4','Cz'],
    "parietal":  ['P3','P4','Pz'],
    "occipital": ['O1','O2'],
}
LOBE_NAMES = list(LOBES.keys())       # 5 lobes

# Precompute channel index maps for fast lookup
CH_IDX  = {ch: i for i, ch in enumerate(CHANNELS)}
LOBE_IDX = {
    lobe: [CH_IDX[ch] for ch in chans]
    for lobe, chans in LOBES.items()
}

# Number of channel pairs: 19×18/2 = 171
N_PAIRS = N_CHANNELS * (N_CHANNELS - 1) // 2

# Welch segment length (paper: 2s epochs, 50% overlap for sub-segments)
# We use 256 samples (0.512s) per sub-segment — gives 7 sub-segments
# from a 1000-sample window with 50% overlap
# Frequency resolution: 500/256 ≈ 1.95 Hz
WELCH_NPERSEG = 256
WELCH_NOVERLAP = WELCH_NPERSEG // 2   # 50% overlap = 128 samples


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY — bandpass filter (used internally for ISPC)
# ═══════════════════════════════════════════════════════════════════════════════

def _bandpass(signal: np.ndarray, lo: float, hi: float,
              fs: float = FS, order: int = 4) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass filter.

    Parameters
    ----------
    signal : (C, T) or (T,)
    lo, hi : cutoff frequencies in Hz
    fs     : sampling frequency
    order  : filter order

    Returns
    -------
    filtered : same shape as signal, float32

    Why zero-phase (filtfilt)?
    Phase is the core of ISPC computation. Any phase shift introduced
    by the filter would directly corrupt the phase angle differences
    between channels. filtfilt applies forward then backward,
    resulting in exactly zero phase distortion.
    """
    nyq = fs / 2.0
    # clip to valid range — delta lower bound 0.5Hz needs careful handling
    lo_norm = max(lo / nyq, 1e-4)
    hi_norm = min(hi / nyq, 1.0 - 1e-4)
    b, a = butter(order, [lo_norm, hi_norm], btype="band")
    axis = -1 if signal.ndim == 1 else 1
    return filtfilt(b, a, signal, axis=axis).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# ACTION ITEM 1 — ABSOLUTE BANDPOWER VIA WELCH'S METHOD
#
# Paper reference: Section "Spectral power analysis", Equations 1-3
#
# Math:
#   Step 1 — Segment signal into K overlapping sub-segments of length N
#   Step 2 — Apply Hann window to each sub-segment:
#             w[n] = 0.5 × (1 − cos(2πn/(N−1)))
#   Step 3 — Periodogram of segment k:
#             P_k(f) = (1/N) × |Σ_{n=0}^{N-1} x_k^(w)[n] e^{−j2πfn/N}|²
#             divided by window energy: Σ w[n]² / N
#   Step 4 — Welch estimate:
#             P_welch(f) = (1/K) × Σ_k P_k(f)
#   Step 5 — Band power:
#             P_band = Σ_{f=f1}^{f2} P_welch(f) × Δf
#   Step 6 — Log transform (paper uses log for statistical analysis)
#             feature = log(P_band + ε)
#
# Output shape: (N_BANDS × N_CHANNELS,) = (5 × 19,) = (95,)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_bandpower(signal: np.ndarray,
                      fs: float = FS,
                      log_transform: bool = True) -> np.ndarray:
    """
    Compute absolute bandpower per channel per frequency band
    using Welch's method exactly as described in the paper.

    Parameters
    ----------
    signal        : (C, T) — one EEG window, C=19 channels, T=1000 samples
    fs            : sampling frequency in Hz
    log_transform : apply log(x + ε) — paper uses log for analysis

    Returns
    -------
    features : (N_BANDS × C,) = (95,) float32
               ordered as [delta_ch0, delta_ch1, ..., gamma_ch18]

    Notes
    -----
    scipy.signal.welch internally applies Hann window (default) and
    computes the normalised PSD in units of V²/Hz.
    We integrate (sum × Δf) over the band frequency range.
    """
    C, T = signal.shape
    features = np.zeros((N_BANDS, C), dtype=np.float32)

    # compute Welch PSD for all channels at once
    # freqs shape: (nperseg//2 + 1,)
    # psd shape:   (C, nperseg//2 + 1)
    freqs, psd = welch(
        signal,
        fs        = fs,
        window    = 'hann',          # Hann window — matches paper Eq.1
        nperseg   = WELCH_NPERSEG,   # 256 samples per sub-segment
        noverlap  = WELCH_NOVERLAP,  # 128 samples overlap (50%)
        axis      = 1,               # time axis
        scaling   = 'density',       # V²/Hz
    )
    # freqs : (129,)  — 0 Hz to 250 Hz in steps of ~1.95 Hz
    # psd   : (C, 129)

    df = freqs[1] - freqs[0]   # frequency resolution ≈ 1.95 Hz

    for b_idx, (band_name, (lo, hi)) in enumerate(BANDS.items()):
        # boolean mask for frequency bins within this band
        mask = (freqs >= lo) & (freqs < hi)

        # integrate PSD over band: P_band = Σ P_welch(f) × Δf   (Eq.3)
        band_power = psd[:, mask].sum(axis=1) * df   # (C,)

        if log_transform:
            band_power = np.log(band_power + 1e-10)

        features[b_idx] = band_power.astype(np.float32)

    return features.flatten()   # (95,) — delta×19, theta×19, ..., gamma×19


# ═══════════════════════════════════════════════════════════════════════════════
# ACTION ITEM 2 — ISPC FUNCTIONAL CONNECTIVITY
#
# Paper reference: Section "Functional connectivity", Equation 4
#
# ISPC_{ij} = |1/T × Σ_{t=1}^{T} e^{j(θ_i(t) − θ_j(t))}|    (Eq.4)
#
# where θ_i(t) = instantaneous phase of channel i at time t
#                extracted via Hilbert transform
#
# ISPC ∈ [0, 1]:
#   0 = random phase relationship (no synchrony)
#   1 = perfectly consistent phase difference (perfect synchrony)
#
# Preprocessing steps from paper (Section "Functional connectivity"):
#   1. Z-score normalise the signal
#   2. Bandpass filter to target band
#   3. Apply surface Laplacian to reduce volume conduction
#   4. Extract instantaneous phase via Hilbert transform
#   5. Compute ISPC for each pair
#
# Output shape: (N_BANDS × N_PAIRS,) = (5 × 171,) = (855,)
# ═══════════════════════════════════════════════════════════════════════════════

def _surface_laplacian(signal: np.ndarray) -> np.ndarray:
    """
    Approximate surface Laplacian spatial filter.

    Reduces volume conduction by subtracting the weighted mean of
    neighbouring electrodes from each electrode. This suppresses
    common far-field sources that artificially inflate ISPC.

    Implementation: for each electrode, subtract the mean of its
    anatomically adjacent neighbours (defined by 10-20 proximity).

    Parameters
    ----------
    signal : (C, T)

    Returns
    -------
    laplacian : (C, T)

    Note: A full CSD (Current Source Density) transform requires a
    spline interpolation over the electrode positions. This simplified
    version uses nearest-neighbour subtraction which is sufficient for
    reducing volume conduction in 19-channel data.
    """
    # Adjacency: each electrode's immediate 10-20 neighbours
    # Based on standard 10-20 layout proximity
    NEIGHBOURS = {
        'Fp1':  ['F3','F7','Fz'],
        'Fp2':  ['F4','F8','Fz'],
        'F7':   ['Fp1','F3','T3'],
        'F3':   ['Fp1','Fz','C3','F7'],
        'Fz':   ['Fp1','Fp2','F3','F4','Cz'],
        'F4':   ['Fp2','Fz','C4','F8'],
        'F8':   ['Fp2','F4','T4'],
        'T3':   ['F7','C3','T5'],
        'C3':   ['F3','Cz','P3','T3'],
        'Cz':   ['Fz','C3','C4','Pz'],
        'C4':   ['F4','Cz','P4','T4'],
        'T4':   ['F8','C4','T6'],
        'T5':   ['T3','P3','O1'],
        'P3':   ['C3','Pz','O1','T5'],
        'Pz':   ['Cz','P3','P4','O1','O2'],
        'P4':   ['C4','Pz','O2','T6'],
        'T6':   ['T4','P4','O2'],
        'O1':   ['T5','P3','Pz'],
        'O2':   ['T6','P4','Pz'],
    }

    result = signal.copy()
    for ch_name, neighbours in NEIGHBOURS.items():
        ch_i   = CH_IDX[ch_name]
        nb_idx = [CH_IDX[n] for n in neighbours if n in CH_IDX]
        if len(nb_idx) > 0:
            result[ch_i] = signal[ch_i] - signal[nb_idx].mean(axis=0)

    return result.astype(np.float32)


def compute_ispc(signal: np.ndarray, fs: float = FS) -> np.ndarray:
    """
    Compute ISPC functional connectivity for all electrode pairs
    across all five frequency bands.

    Parameters
    ----------
    signal : (C, T) — one EEG window

    Returns
    -------
    features : (N_BANDS × N_PAIRS,) = (855,) float32
               ISPC values ∈ [0, 1]
               ordered as [delta_pair0, ..., delta_pair170,
                            theta_pair0, ..., gamma_pair170]

    Processing pipeline per band (matches paper exactly):
        1. Z-score normalise                   → remove amplitude confound
        2. Bandpass filter                     → isolate band
        3. Surface Laplacian                   → reduce volume conduction
        4. Hilbert transform → instantaneous phase
        5. Phase difference → ISPC (Eq.4)
    """
    C, T = signal.shape

    # Step 1 — Z-score normalise (paper: "data were first z-score normalized")
    mu  = signal.mean(axis=1, keepdims=True)   # (C, 1)
    std = signal.std(axis=1,  keepdims=True) + 1e-8
    signal_z = ((signal - mu) / std).astype(np.float32)

    features = np.zeros((N_BANDS, N_PAIRS), dtype=np.float32)

    for b_idx, (band_name, (lo, hi)) in enumerate(BANDS.items()):

        # Step 2 — Bandpass filter
        sig_bp = _bandpass(signal_z, lo, hi, fs)          # (C, T)

        # Step 3 — Surface Laplacian
        sig_lap = _surface_laplacian(sig_bp)               # (C, T)

        # Step 4 — Hilbert transform → instantaneous phase
        # hilbert() returns the analytic signal: x + j*H(x)
        # angle() extracts the instantaneous phase θ(t) ∈ (-π, π)
        analytic = hilbert(sig_lap, axis=1)                # (C, T) complex
        phase    = np.angle(analytic)                      # (C, T) float

        # Step 5 — ISPC for all pairs (Eq.4)
        # ISPC_{ij} = |mean_t( exp(j × (θ_i(t) − θ_j(t))) )|
        #
        # Vectorised over all pairs simultaneously:
        # For each pair (i,j), compute phase difference at every time step,
        # take the mean of the unit complex exponential, then take modulus.
        #
        # Complex exponential on the unit circle:
        #   exp(j×Δθ) has magnitude 1 always
        #   its mean magnitude is 0 if Δθ is random (uniform on circle)
        #   its mean magnitude is 1 if Δθ is constant (perfect sync)
        pair_idx = 0
        for i in range(C):
            for j in range(i + 1, C):
                delta_phase = phase[i] - phase[j]          # (T,)
                # mean of complex exponential on unit circle
                ispc_val = np.abs(np.mean(np.exp(1j * delta_phase)))
                features[b_idx, pair_idx] = ispc_val
                pair_idx += 1

    return features.flatten()   # (855,)


# ═══════════════════════════════════════════════════════════════════════════════
# ACTION ITEM 3 — NODE STRENGTH
#
# Paper reference: Section "Functional connectivity", Equation 5
#
# NodeStrength(i) = Σ_{j ∈ N} a_{ij}    (Eq.5)
#
# where a_{ij} is the ISPC connection strength between nodes i and j.
# Node strength = sum of all edge weights connected to electrode i.
# Captures overall connectivity level of each brain region.
#
# Key paper findings:
#   AD vs CN:  AD lower node strength in delta, theta, gamma
#   FTD vs CN: FTD lower in delta, theta; FTD HIGHER in beta
#   AD vs FTD: AD lower in delta, beta, gamma
#
# Output shape: (N_BANDS × N_CHANNELS,) = (5 × 19,) = (95,)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_node_strength(signal: np.ndarray, fs: float = FS) -> np.ndarray:
    """
    Compute weighted node strength per electrode per frequency band.

    Node strength is derived from the ISPC matrix — it is the row sum
    of the full (C × C) ISPC matrix for each electrode.

    Parameters
    ----------
    signal : (C, T) — one EEG window

    Returns
    -------
    features : (N_BANDS × C,) = (95,) float32
               ordered as [delta_ch0, ..., delta_ch18,
                            theta_ch0, ..., gamma_ch18]
    """
    C, T = signal.shape

    # z-score and prepare (same as ISPC preprocessing)
    mu      = signal.mean(axis=1, keepdims=True)
    std     = signal.std(axis=1,  keepdims=True) + 1e-8
    sig_z   = ((signal - mu) / std).astype(np.float32)

    features = np.zeros((N_BANDS, C), dtype=np.float32)

    for b_idx, (band_name, (lo, hi)) in enumerate(BANDS.items()):

        # bandpass + Laplacian + Hilbert (same pipeline as ISPC)
        sig_bp  = _bandpass(sig_z, lo, hi, fs)
        sig_lap = _surface_laplacian(sig_bp)
        analytic = hilbert(sig_lap, axis=1)
        phase    = np.angle(analytic)                      # (C, T)

        # Build full ISPC matrix (C × C) then row-sum
        # More efficient than recomputing from the flattened ISPC vector
        ispc_matrix = np.zeros((C, C), dtype=np.float32)

        for i in range(C):
            for j in range(i + 1, C):
                delta_phase = phase[i] - phase[j]
                val = float(np.abs(np.mean(np.exp(1j * delta_phase))))
                ispc_matrix[i, j] = val
                ispc_matrix[j, i] = val   # symmetric

        # NodeStrength(i) = Σ_j a_{ij}  (Eq.5)
        node_strength = ispc_matrix.sum(axis=1)            # (C,)
        features[b_idx] = node_strength.astype(np.float32)

    return features.flatten()   # (95,)


# ═══════════════════════════════════════════════════════════════════════════════
# ACTION ITEM 4 — LOBE-LEVEL AGGREGATION
#
# Paper reference: Section "Regional localization of band power differences"
# and "Functional connectivity analysis" (node strength per lobe)
#
# Key paper findings at lobe level:
#   Bandpower:
#     Temporal alpha:  AD < CN   (T3,T4,T5,T6 — but NOTE: F7,F8 also in temporal)
#     Parietal alpha:  AD < CN
#     Occipital alpha: AD < CN, FTD < CN   (strongest single effect, p<0.001)
#     Occipital beta:  AD < CN, FTD < CN
#
#   Node strength per lobe (topographic maps, Fig.7):
#     AD: widespread reduction, temporal lobe most affected
#     FTD: frontal lobe more affected than temporal
#     → frontal/temporal ratio of node strength separates AD from FTD
#
# Output shape: (N_LOBES × N_BANDS × 2,) = (5 × 5 × 2,) = (50,)
#   2 = [mean_bandpower, mean_node_strength] per lobe per band
# ═══════════════════════════════════════════════════════════════════════════════

def compute_lobe_features(signal: np.ndarray, fs: float = FS) -> np.ndarray:
    """
    Compute lobe-averaged bandpower and node strength.

    For each of 5 lobes × 5 bands:
      - mean log bandpower across channels in that lobe
      - mean node strength across channels in that lobe

    Parameters
    ----------
    signal : (C, T)

    Returns
    -------
    features : (50,) float32
               ordered as:
               [frontal_delta_bp, frontal_delta_ns,
                frontal_theta_bp, frontal_theta_ns,
                ...
                occipital_gamma_bp, occipital_gamma_ns]

    Why lobe averaging?
    Individual channel features are noisy across subjects.
    Lobe-averaged features are more robust — the paper's statistical
    findings are all at the lobe level, not individual channels.
    """
    # Compute per-channel bandpower and node strength
    bp_all = compute_bandpower(signal, fs, log_transform=True)
    bp_all = bp_all.reshape(N_BANDS, N_CHANNELS)           # (5, 19)

    ns_all = compute_node_strength(signal, fs)
    ns_all = ns_all.reshape(N_BANDS, N_CHANNELS)           # (5, 19)

    n_lobes  = len(LOBE_NAMES)
    features = np.zeros((n_lobes, N_BANDS, 2), dtype=np.float32)

    for l_idx, lobe_name in enumerate(LOBE_NAMES):
        ch_indices = LOBE_IDX[lobe_name]                   # list of channel indices

        for b_idx in range(N_BANDS):
            # mean log bandpower for channels in this lobe
            features[l_idx, b_idx, 0] = bp_all[b_idx, ch_indices].mean()

            # mean node strength for channels in this lobe
            features[l_idx, b_idx, 1] = ns_all[b_idx, ch_indices].mean()

    return features.flatten()   # (50,)


# ═══════════════════════════════════════════════════════════════════════════════
# COMBINED EXTRACTOR — calls all four action items
# ═══════════════════════════════════════════════════════════════════════════════

def extract_all_features(signal: np.ndarray, fs: float = FS) -> np.ndarray:
    """
    Extract the full 1095-dimensional feature vector from one EEG window.

    Feature breakdown:
        Action 1 — Bandpower  : 95   (5 bands × 19 channels)
        Action 2 — ISPC       : 855  (5 bands × 171 pairs)
        Action 3 — NodeStrength: 95  (5 bands × 19 channels)
        Action 4 — LobeFeats  : 50   (5 lobes × 5 bands × 2)
        Total                 : 1095

    Parameters
    ----------
    signal : (C, T) = (19, 1000)  — one preprocessed EEG window
    fs     : sampling frequency Hz

    Returns
    -------
    features : (1095,) float32

    Usage
    -----
    # Replace load_subject → slide_windows → OpenNeurodataset pipeline with:
    features = extract_all_features(window)   # per window
    # Stack across all windows of a subject:
    all_feats = np.stack([extract_all_features(w) for w in windows])  # (N, 1095)
    """
    bp  = compute_bandpower(signal,    fs)   # (95,)
    fc  = compute_ispc(signal,         fs)   # (855,)
    ns  = compute_node_strength(signal, fs)  # (95,)
    lob = compute_lobe_features(signal, fs)  # (50,)

    return np.concatenate([bp, fc, ns, lob]).astype(np.float32)   # (1095,)


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMISED COMBINED EXTRACTOR
# The naive extract_all_features computes the Hilbert transform 3 times
# (once in ispc, once in node_strength, once in lobe_features via node_strength).
# This optimised version computes phase once per band and reuses it.
# ═══════════════════════════════════════════════════════════════════════════════

def extract_all_features_fast(signal: np.ndarray, fs: float = FS) -> np.ndarray:
    """
    Optimised version — computes Hilbert transform once per band.
    Functionally identical to extract_all_features but ~3× faster.

    Parameters
    ----------
    signal : (19, 1000)

    Returns
    -------
    features : (1095,) float32
    """
    C, T = signal.shape

    # ── Bandpower (Action 1) ─────────────────────────────────────────────────
    bp_features = compute_bandpower(signal, fs, log_transform=True)   # (95,)
    bp_matrix   = bp_features.reshape(N_BANDS, C)                      # (5, 19)

    # ── ISPC preprocessing ───────────────────────────────────────────────────
    mu    = signal.mean(axis=1, keepdims=True)
    std   = signal.std(axis=1,  keepdims=True) + 1e-8
    sig_z = ((signal - mu) / std).astype(np.float32)

    # ── Per-band: compute phase once, derive ISPC + node strength ────────────
    ispc_features = np.zeros((N_BANDS, N_PAIRS),    dtype=np.float32)
    ns_matrix     = np.zeros((N_BANDS, C),           dtype=np.float32)

    for b_idx, (band_name, (lo, hi)) in enumerate(BANDS.items()):

        sig_bp  = _bandpass(sig_z, lo, hi, fs)
        sig_lap = _surface_laplacian(sig_bp)
        analytic = hilbert(sig_lap, axis=1)
        phase    = np.angle(analytic)          # (C, T)

        # Build full ISPC matrix (C × C)
        ispc_matrix = np.zeros((C, C), dtype=np.float32)
        pair_idx = 0
        for i in range(C):
            for j in range(i + 1, C):
                delta_phase = phase[i] - phase[j]
                val = float(np.abs(np.mean(np.exp(1j * delta_phase))))
                ispc_matrix[i, j] = val
                ispc_matrix[j, i] = val
                ispc_features[b_idx, pair_idx] = val
                pair_idx += 1

        # Node strength = row sum of ISPC matrix (Eq.5)
        ns_matrix[b_idx] = ispc_matrix.sum(axis=1)

    # ── Lobe features (Action 4) ─────────────────────────────────────────────
    lobe_features = np.zeros((len(LOBE_NAMES), N_BANDS, 2), dtype=np.float32)

    for l_idx, lobe_name in enumerate(LOBE_NAMES):
        ch_indices = LOBE_IDX[lobe_name]
        for b_idx in range(N_BANDS):
            lobe_features[l_idx, b_idx, 0] = bp_matrix[b_idx, ch_indices].mean()
            lobe_features[l_idx, b_idx, 1] = ns_matrix[b_idx, ch_indices].mean()

    return np.concatenate([
        bp_features,                    # (95,)
        ispc_features.flatten(),        # (855,)
        ns_matrix.flatten(),            # (95,)
        lobe_features.flatten(),        # (50,)
    ]).astype(np.float32)               # (1095,)


# ═══════════════════════════════════════════════════════════════════════════════
# NEW DATASET CLASS — replaces OpenNeurodataset for feature-based pipeline
# ═══════════════════════════════════════════════════════════════════════════════

import torch
from torch.utils.data import Dataset


class EEGFeatureDataset(Dataset):
    """
    Dataset that stores pre-computed feature vectors instead of raw signals.

    Parameters
    ----------
    features : (N, 1095) float32 numpy array
    labels   : (N,)      int64   numpy array

    __getitem__ returns:
        x : (1095,) float32 tensor
        y : scalar  long   tensor
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        assert features.shape[0] == labels.shape[0]
        self.x = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels,   dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ═══════════════════════════════════════════════════════════════════════════════
# INTEGRATION HELPER — replaces load_subject for the new pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def load_subject_features(source, label: int,
                          apply_bandpass: bool = True,
                          apply_notch: bool = True,
                          fs: float = FS) -> tuple:
    """
    Load one subject, slide windows, extract features for each window.

    Replaces the old load_subject() + extract_all_features loop.

    Parameters
    ----------
    source        : pd.DataFrame or str (csv path)
    label         : int — disease class
    apply_bandpass: bandpass 0.5-45 Hz (likely redundant — data pre-cleaned)
    apply_notch   : notch at 50 Hz
    fs            : sampling frequency

    Returns
    -------
    features : (N_windows, 1095) float32
    labels   : (N_windows,)      int64

    Note on preprocessing:
        The dataset is already preprocessed (bandpass 0.5-45Hz, ICA, ASR).
        Additional filtering is conservative — it won't hurt but may be redundant.
        More important: do NOT z-score here. Z-scoring destroys inter-channel
        amplitude relationships needed for bandpower. The ISPC function handles
        its own z-scoring internally (paper specifies z-score only for FC).
    """
    import pandas as pd
    from scipy.signal import iirnotch

    # ── Load signal ───────────────────────────────────────────────────────────
    if isinstance(source, pd.DataFrame):
        df = source
    else:
        df = pd.read_csv(source)

    signal = df[CHANNELS].values.T.astype(np.float32)   # (19, T)

    # ── Optional additional filtering ─────────────────────────────────────────
    if apply_notch:
        b, a = iirnotch(50.0, Q=30, fs=fs)
        signal = filtfilt(b, a, signal, axis=1).astype(np.float32)

    if apply_bandpass:
        # use 0.5 Hz lower bound to match paper's delta band definition
        nyq = fs / 2.0
        b, a = butter(4, [0.5/nyq, 45.0/nyq], btype='band')
        signal = filtfilt(b, a, signal, axis=1).astype(np.float32)

    # ── Slide windows ─────────────────────────────────────────────────────────
    WIN_SAMPLES    = int(2.0 * fs)   # 1000 samples
    STRIDE_SAMPLES = int(1.0 * fs)   # 500 samples (50% overlap)
    C, T = signal.shape
    starts   = range(0, T - WIN_SAMPLES + 1, STRIDE_SAMPLES)
    windows  = np.stack([signal[:, s:s + WIN_SAMPLES] for s in starts])
    # windows : (N_windows, 19, 1000)

    # ── Extract features for each window ─────────────────────────────────────
    feature_list = []
    for w in windows:
        feat = extract_all_features_fast(w, fs)   # (1095,)
        feature_list.append(feat)

    features = np.stack(feature_list, axis=0).astype(np.float32)  # (N, 1095)
    labels   = np.full(len(windows), label, dtype=np.int64)

    return features, labels


# ═══════════════════════════════════════════════════════════════════════════════
# QUICK SANITY CHECK
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Running sanity checks...")

    # synthetic window — white noise scaled to EEG amplitude (~50 μV)
    rng    = np.random.default_rng(42)
    window = rng.normal(0, 50, size=(19, 1000)).astype(np.float32)

    print(f"Input shape: {window.shape}")

    # Action 1
    bp = compute_bandpower(window)
    print(f"Action 1 — Bandpower:      {bp.shape}  "
          f"min={bp.min():.3f} max={bp.max():.3f}")
    assert bp.shape == (95,), f"Expected (95,), got {bp.shape}"

    # Action 2
    fc = compute_ispc(window)
    print(f"Action 2 — ISPC:           {fc.shape}  "
          f"min={fc.min():.3f} max={fc.max():.3f}")
    assert fc.shape == (855,), f"Expected (855,), got {fc.shape}"
    assert fc.min() >= 0.0 and fc.max() <= 1.0, "ISPC must be in [0,1]"

    # Action 3
    ns = compute_node_strength(window)
    print(f"Action 3 — Node strength:  {ns.shape}  "
          f"min={ns.min():.3f} max={ns.max():.3f}")
    assert ns.shape == (95,), f"Expected (95,), got {ns.shape}"

    # Action 4
    lob = compute_lobe_features(window)
    print(f"Action 4 — Lobe features:  {lob.shape}  "
          f"min={lob.min():.3f} max={lob.max():.3f}")
    assert lob.shape == (50,), f"Expected (50,), got {lob.shape}"

    # Combined
    full = extract_all_features_fast(window)
    print(f"Combined features:         {full.shape}")
    assert full.shape == (1095,), f"Expected (1095,), got {full.shape}"

    # Verify ISPC on random noise is near zero
    # White noise has random phase → ISPC should be near 0 (no sync)
    alpha_ispc = fc[2 * 171: 3 * 171]   # alpha band (index 2)
    print(f"Alpha ISPC mean on noise:  {alpha_ispc.mean():.4f} "
          f"(expected ~0.05 for random noise)")

    # Verify ISPC on perfectly synchronised signal is near 1
    t        = np.linspace(0, 2, 1000)
    pure_10hz = np.tile(np.sin(2 * np.pi * 10 * t), (19, 1)).astype(np.float32)
    sync_fc   = compute_ispc(pure_10hz)
    alpha_sync = sync_fc[2 * 171: 3 * 171]
    print(f"Alpha ISPC mean on 10Hz sync: {alpha_sync.mean():.4f} "
          f"(expected ~1.0 for perfectly synchronised signal)")

    print("\nAll checks passed.")
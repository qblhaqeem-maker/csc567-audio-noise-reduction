import numpy as np
from scipy import signal


def compute_single_sided_fft(data: np.ndarray, fs: int):
    """Computes single-sided FFT magnitude spectrum."""
    n = len(data)
    fft_vals = np.fft.rfft(data)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(fft_vals) / n
    if n > 1:
        mag[1:-1] *= 2.0
    return freqs, mag


def measure_noise_reduction(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    mag_after: np.ndarray,
    target_hz: float,
):
    """Calculates M_before, M_after, and % reduction at the closest FFT bin."""
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    actual_hz = float(freqs[idx])
    m_before = float(mag_before[idx])
    m_after = float(mag_after[idx])
    reduction_pct = (
        ((m_before - m_after) / m_before * 100.0) if m_before > 0 else 0.0
    )
    return actual_hz, m_before, m_after, reduction_pct


def design_and_apply_filter(
    data: np.ndarray,
    fs: int,
    family: str,
    btype: str,
    order: int,
    cutoff,
    rp: float = 1.0,
    rs: float = 40.0,
) -> np.ndarray:
    """Designs a digital filter in SOS format and applies zero-phase filtering."""
    nyquist = 0.5 * fs
    order = int(order)

    if order < 1 or order > 20:
        raise ValueError("Filter order must be between 1 and 20.")

    # Validate cutoff frequencies
    if btype in ["lowpass", "highpass"]:
        if cutoff <= 0 or cutoff >= nyquist:
            raise ValueError(
                f"Cutoff must be between 0 Hz and Nyquist ({nyquist:.1f} Hz)."
            )
    elif btype in ["bandpass", "bandstop"]:
        low, high = cutoff
        if low <= 0 or high >= nyquist or low >= high:
            raise ValueError(
                f"Ensure 0 < Low Cutoff ({low}) < High Cutoff ({high}) < {nyquist:.1f} Hz."
            )

    # Design filter using Second-Order Sections (sos)
    if family == "Butterworth":
        sos = signal.butter(order, cutoff, btype=btype, fs=fs, output="sos")
    elif family == "Chebyshev Type I":
        if rp <= 0:
            raise ValueError("Passband ripple (rp) must be > 0 dB.")
        sos = signal.cheby1(order, rp, cutoff, btype=btype, fs=fs, output="sos")
    elif family == "Chebyshev Type II":
        if rs <= 0:
            raise ValueError("Stopband attenuation (rs) must be > 0 dB.")
        sos = signal.cheby2(order, rs, cutoff, btype=btype, fs=fs, output="sos")
    elif family == "Elliptic":
        if rp <= 0 or rs <= 0:
            raise ValueError("Both rp and rs must be > 0 dB for Elliptic filters.")
        sos = signal.ellip(
            order, rp, rs, cutoff, btype=btype, fs=fs, output="sos"
        )
    else:
        raise ValueError(f"Unknown filter family: {family}")

    # Apply filter in the time domain using zero-phase filtering
    return signal.sosfiltfilt(sos, data)
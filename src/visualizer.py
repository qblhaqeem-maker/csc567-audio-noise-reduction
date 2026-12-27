import os
import matplotlib.pyplot as plt
import numpy as np


def _style_axis(ax, title: str, xlabel: str, ylabel: str, xlim=None):
    """Applies a clean, modern look to a Matplotlib axis."""
    ax.set_facecolor("#f8fafc")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5, color="#334155")
    ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(colors="#475569", labelsize=8.5)


def _add_target_marker(ax, target_freq: float, xlim_top: float):
    """Draws a vertical dashed line at the target noise frequency if visible."""
    if target_freq is not None and 0 < target_freq <= xlim_top:
        ax.axvline(
            x=target_freq,
            color="#f59e0b",
            linestyle=":",
            linewidth=1.3,
            label=f"Target ({target_freq:g} Hz)",
        )


def create_original_figure(
    fs: int,
    orig_data: np.ndarray,
    freqs: np.ndarray,
    mag_before: np.ndarray,
    max_freq_plot: float = 500.0,
    target_freq: float = None,
    save_path: str = "plots/original_waveform_fft.png",
):
    """Saves the Original Waveform & FFT plot for Report Section 2.2 & 2.3."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    duration = len(orig_data) / fs
    t = np.linspace(0, duration, len(orig_data))
    xlim_top = min(0.5 * fs, float(max_freq_plot))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), dpi=120, facecolor="white")
    plt.subplots_adjust(hspace=0.42)

    axes[0].plot(t, orig_data, color="#4f46e5", lw=0.6, alpha=0.9)
    _style_axis(axes[0], "Original Time-Domain Waveform", "Time (s)", "Amplitude")

    axes[1].plot(freqs, mag_before, color="#4f46e5", lw=0.9, label="Original FFT")
    axes[1].fill_between(freqs, mag_before, color="#4f46e5", alpha=0.12)
    _add_target_marker(axes[1], target_freq, xlim_top)
    _style_axis(
        axes[1],
        f"Original Single-Sided FFT Spectrum (0–{xlim_top:g} Hz)",
        "Frequency (Hz)",
        "Magnitude",
        xlim=(0, xlim_top),
    )
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_comparison_figure(
    fs: int,
    orig_data: np.ndarray,
    filt_data: np.ndarray,
    freqs: np.ndarray,
    mag_before: np.ndarray,
    mag_after: np.ndarray,
    family: str,
    order: int,
    max_freq_plot: float = 500.0,
    target_freq: float = None,
    save_path: str = None,
):
    """Generates and saves a 2x2 grid comparing Before/After Waveforms and FFT Spectra."""
    duration = len(orig_data) / fs
    t = np.linspace(0, duration, len(orig_data))
    xlim_top = min(0.5 * fs, float(max_freq_plot))

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), dpi=120, facecolor="white")
    plt.subplots_adjust(hspace=0.45, wspace=0.25)

    axes[0, 0].plot(t, orig_data, color="#4f46e5", lw=0.55, alpha=0.88)
    _style_axis(axes[0, 0], "Original Time-Domain Waveform", "Time (s)", "Amplitude")

    axes[0, 1].plot(t, filt_data, color="#0d9488", lw=0.55, alpha=0.88)
    _style_axis(
        axes[0, 1],
        f"Filtered Waveform ({family}, Order {order})",
        "Time (s)",
        "Amplitude",
    )

    axes[1, 0].plot(freqs, mag_before, color="#4f46e5", lw=0.95, label="Original")
    axes[1, 0].fill_between(freqs, mag_before, color="#4f46e5", alpha=0.10)
    _add_target_marker(axes[1, 0], target_freq, xlim_top)
    _style_axis(
        axes[1, 0],
        f"Original FFT Spectrum (0–{xlim_top:g} Hz)",
        "Frequency (Hz)",
        "Magnitude",
        xlim=(0, xlim_top),
    )
    axes[1, 0].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    axes[1, 1].plot(freqs, mag_after, color="#e11d48", lw=0.95, label="Filtered")
    axes[1, 1].fill_between(freqs, mag_after, color="#e11d48", alpha=0.10)
    _add_target_marker(axes[1, 1], target_freq, xlim_top)
    _style_axis(
        axes[1, 1],
        f"Filtered FFT Spectrum ({family}, 0–{xlim_top:g} Hz)",
        "Frequency (Hz)",
        "Magnitude",
        xlim=(0, xlim_top),
    )
    axes[1, 1].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def create_four_families_figure(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    family_mags: dict,
    max_freq_plot: float = 500.0,
    target_freq: float = None,
    save_path: str = "plots/4_2_all_4_families_fft.png",
):
    """Generates and saves a 2x2 FFT comparison plot for all 4 filter families."""
    xlim_top = min(float(freqs[-1]), float(max_freq_plot))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), dpi=120, facecolor="white")
    plt.subplots_adjust(hspace=0.45, wspace=0.25)
    colors = ["#0d9488", "#ea580c", "#7c3aed", "#e11d48"]

    for ax, (family, mag_after), color in zip(
        axes.flat, family_mags.items(), colors
    ):
        ax.plot(
            freqs,
            mag_before,
            color="#94a3b8",
            lw=0.8,
            alpha=0.7,
            label="Original",
        )
        ax.plot(freqs, mag_after, color=color, lw=1.0, label=family)
        _add_target_marker(ax, target_freq, xlim_top)
        _style_axis(
            ax,
            f"{family} FFT Spectrum (0–{xlim_top:g} Hz)",
            "Frequency (Hz)",
            "Magnitude",
            xlim=(0, xlim_top),
        )
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def create_order_experiment_figure(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    order_mags: dict,
    family: str,
    max_freq_plot: float = 500.0,
    target_freq: float = None,
    save_path: str = None,
):
    """Generates and saves a 1x3 FFT plot comparing Orders 2, 4, and 6."""
    xlim_top = min(float(freqs[-1]), float(max_freq_plot))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=120, facecolor="white")
    plt.subplots_adjust(wspace=0.28)
    colors = ["#2563eb", "#ea580c", "#e11d48"]

    for ax, (order, mag_after), color in zip(axes, order_mags.items(), colors):
        ax.plot(
            freqs,
            mag_before,
            color="#94a3b8",
            lw=0.8,
            alpha=0.7,
            label="Original",
        )
        ax.plot(freqs, mag_after, color=color, lw=1.0, label=f"Order {order}")
        _add_target_marker(ax, target_freq, xlim_top)
        _style_axis(
            ax,
            f"{family} — Order {order} (0–{xlim_top:g} Hz)",
            "Frequency (Hz)",
            "Magnitude",
            xlim=(0, xlim_top),
        )
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
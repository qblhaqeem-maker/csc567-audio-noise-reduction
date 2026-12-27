import os
import numpy as np
from scipy.io import wavfile


def load_and_preprocess_wav(filepath: str):
    """Loads a WAV file, converts to float64 [-1, 1], and converts stereo to mono."""
    if not filepath or not os.path.exists(filepath):
        raise ValueError("Please upload or select a valid audio file.")
    if not filepath.lower().endswith(".wav"):
        raise ValueError("Invalid file format. Only .wav files are supported.")

    fs, data = wavfile.read(filepath)
    orig_dtype = data.dtype

    # Convert integer PCM to float64 [-1.0, 1.0]
    if np.issubdtype(orig_dtype, np.integer):
        max_val = np.iinfo(orig_dtype).max
        data_float = data.astype(np.float64) / max_val
    else:
        data_float = data.astype(np.float64)

    # Convert stereo to mono if needed
    if data_float.ndim > 1:
        channels_info = f"Stereo ({data_float.shape[1]} ch) -> Converted to Mono"
        mono_data = np.mean(data_float, axis=1)
    else:
        channels_info = "Mono (1 ch)"
        mono_data = data_float

    duration = len(mono_data) / fs
    metadata = {
        "filename": os.path.basename(filepath),
        "fs": fs,
        "duration": duration,
        "channels": channels_info,
        "samples": len(mono_data),
    }
    return fs, mono_data, metadata


def save_wav(filepath: str, fs: int, data: np.ndarray) -> str:
    """Normalizes (if clipping) and saves float64 audio array as 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    max_amp = np.max(np.abs(data))
    if max_amp > 1.0:
        data = data / max_amp
    pcm_int16 = np.int16(data * 32767)
    wavfile.write(filepath, fs, pcm_int16)
    return filepath
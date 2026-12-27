import os
import subprocess
import numpy as np
from scipy.io import wavfile

# Optional: set this to a real 30s voice .wav path later if you record your own voice
# Example: INPUT_VOICE_WAV = "assets/input/my_recording.wav"
INPUT_VOICE_WAV = None

DURATION_SEC = 30.0
HUM_FREQ_HZ = 50.0  # Standard 50 Hz electrical hum
HUM_AMPLITUDE = 0.28  # Loud enough to hear clearly and stand out on the FFT

OUT_DIR = os.path.join("assets", "input")
TEMP_VOICE = os.path.join(OUT_DIR, "_temp_clean_voice.wav")
FINAL_WAV = os.path.join(OUT_DIR, "speech_30s_50hz_hum.wav")

SPEECH_TEXT = (
    "Welcome to our digital signal processing audio noise reduction test recording. "
    "This thirty second voice sample simulates a real speech recording affected by "
    "continuous fifty hertz electrical hum from nearby power equipment. "
    "By applying Butterworth, Chebyshev Type One, Chebyshev Type Two, and Elliptic "
    "band stop filters in the time domain, we can compare noise attenuation, "
    "frequency spectra, and overall speech clarity before and after filtering."
)


def generate_windows_tts_wav(text: str, out_path: str) -> bool:
    """Uses Windows built-in SAPI speech engine to create a clean spoken WAV."""
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = -1; "
        f"$s.SetOutputToWaveFile('{os.path.abspath(out_path)}'); "
        f"$s.Speak('{text}'); "
        "$s.Dispose();"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and os.path.exists(out_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Load user's own voice WAV, or generate a spoken voice WAV via Windows TTS
    if INPUT_VOICE_WAV and os.path.exists(INPUT_VOICE_WAV):
        fs, raw = wavfile.read(INPUT_VOICE_WAV)
        source_used = INPUT_VOICE_WAV
    elif generate_windows_tts_wav(SPEECH_TEXT, TEMP_VOICE):
        fs, raw = wavfile.read(TEMP_VOICE)
        source_used = "Windows SAPI Text-to-Speech"
    else:
        # Fallback synthetic harmonic speech-like signal if TTS is unavailable
        fs = 16000
        t_fb = np.linspace(0, DURATION_SEC, int(fs * DURATION_SEC), endpoint=False)
        env = 0.5 * (1 + np.sin(2 * np.pi * 1.5 * t_fb))
        raw = env * (
            0.4 * np.sin(2 * np.pi * 180 * t_fb)
            + 0.25 * np.sin(2 * np.pi * 360 * t_fb)
            + 0.15 * np.sin(2 * np.pi * 540 * t_fb)
        )
        source_used = "Synthetic harmonic fallback"

    # 2. Convert to mono float64 in [-1.0, 1.0]
    if np.issubdtype(raw.dtype, np.integer):
        clean = raw.astype(np.float64) / np.iinfo(raw.dtype).max
    else:
        clean = raw.astype(np.float64)

    if clean.ndim > 1:
        clean = np.mean(clean, axis=1)

    # 3. Trim or pad to EXACTLY 30.0 seconds (gives exact 50.00 Hz FFT bin)
    target_samples = int(fs * DURATION_SEC)
    if len(clean) >= target_samples:
        clean = clean[:target_samples]
    else:
        clean = np.pad(clean, (0, target_samples - len(clean)), mode="constant")

    # Normalize voice level to 0.70 peak
    peak = np.max(np.abs(clean))
    if peak > 0:
        clean = (clean / peak) * 0.70

    # 4. Add continuous 50 Hz electrical hum across all 30 seconds
    t = np.linspace(0, DURATION_SEC, target_samples, endpoint=False)
    hum = HUM_AMPLITUDE * np.sin(2.0 * np.pi * HUM_FREQ_HZ * t)
    noisy = clean + hum

    # Prevent clipping before saving as 16-bit PCM WAV
    max_val = np.max(np.abs(noisy))
    if max_val > 0.95:
        noisy = (noisy / max_val) * 0.95

    wavfile.write(FINAL_WAV, fs, np.int16(noisy * 32767))

    # Clean up temporary clean voice file
    if os.path.exists(TEMP_VOICE):
        os.remove(TEMP_VOICE)

    print(f"Created: {FINAL_WAV}")
    print(f"Source:  {source_used}")
    print(f"Specs:   {DURATION_SEC:.2f} s | {fs} Hz | Mono | 16-bit PCM WAV")


if __name__ == "__main__":
    main()
import librosa
import numpy as np

def estimate_key_and_mode(y, sr):
    """Estimate key and major/minor mode using chroma + Krumhansl-Schmuckler profiles."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # Krumhansl-Schmuckler key profiles
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    keys = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
    best_score = -np.inf
    best_key = 'C'
    best_mode = 'major'

    for i in range(12):
        rotated_major = np.roll(major_profile, i)
        rotated_minor = np.roll(minor_profile, i)
        score_major = np.corrcoef(chroma_mean, rotated_major)[0, 1]
        score_minor = np.corrcoef(chroma_mean, rotated_minor)[0, 1]
        if score_major > best_score:
            best_score = score_major
            best_key = keys[i]
            best_mode = 'major'
        if score_minor > best_score:
            best_score = score_minor
            best_key = keys[i]
            best_mode = 'minor'

    return best_key, best_mode

def print_section(title, lines):
    print(f"\n  [ {title} ]")
    for label, value in lines:
        print(f"    {label:<28} {value}")

def analyze_song(filepath):
    name = os.path.basename(filepath)
    print(f"\n{'#'*60}")
    print(f"  SONG: {name}")
    print(f"{'#'*60}")

    print("\n  Loading full audio file...")
    y, sr = librosa.load(filepath)
    duration_sec = librosa.get_duration(y=y, sr=sr)
    print(f"  Duration: {duration_sec/60:.1f} min ({duration_sec:.0f}s)")

    # --- TEMPO / RHYTHM ---
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.squeeze(tempo))

    # --- ENERGY ---
    rms = librosa.feature.rms(y=y)
    energy_mean = float(np.mean(rms))
    energy_std = float(np.std(rms))

    # --- BRIGHTNESS ---
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    brightness = float(np.mean(centroid))

    # --- HARMONIC vs PERCUSSIVE ---
    y_harm, y_perc = librosa.effects.hpss(y)
    harmonic_energy = float(np.mean(np.abs(y_harm)))
    percussive_energy = float(np.mean(np.abs(y_perc)))
    ratio = harmonic_energy / (percussive_energy + 1e-6)

    # --- SPECTRAL ROLLOFF ---
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    rolloff_mean = float(np.mean(rolloff))

    # --- ONSET STRENGTH ---
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_mean = float(np.mean(onset_env))
    onset_max = float(np.max(onset_env))

    # --- KEY + MODE ---
    key, mode = estimate_key_and_mode(y, sr)

    # --- ZERO CROSSING RATE ---
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = float(np.mean(zcr))

    # --- PRINT SECTIONS ---
    print_section("RHYTHM", [
        ("Tempo:", f"{tempo:.1f} BPM"),
    ])

    print_section("ENERGY", [
        ("RMS avg:", f"{energy_mean:.4f}"),
        ("RMS std (dynamic range):", f"{energy_std:.4f}"),
    ])

    print_section("TONE / BRIGHTNESS", [
        ("Spectral centroid:", f"{brightness:.1f} Hz"),
        ("Spectral rolloff:", f"{rolloff_mean:.1f} Hz  (lower = more bass-heavy)"),
        ("Zero Crossing Rate:", f"{zcr_mean:.4f}  (higher = harsher/noisier)"),
    ])

    print_section("HARMONIC vs PERCUSSIVE", [
        ("Harmonic energy:", f"{harmonic_energy:.4f}"),
        ("Percussive energy:", f"{percussive_energy:.4f}"),
        ("H/P ratio:", f"{ratio:.2f}  (lower = more percussive/aggressive)"),
    ])

    print_section("AGGRESSION / HITS", [
        ("Onset strength avg:", f"{onset_mean:.4f}"),
        ("Onset strength max:", f"{onset_max:.4f}"),
    ])

    print_section("KEY", [
        ("Estimated key:", f"{key} {mode}"),
    ])

    print(f"\n{'#'*60}\n")


# --- RUN ON YOUR SONGS ---
import os

music_folder = "music"
for filename in os.listdir(music_folder):
    if filename.endswith((".mp3", ".wav", ".flac", ".m4a")):
        analyze_song(os.path.join(music_folder, filename))

# Sonic Fingerprint — librosa Proof of Concept
> Test this before building anything. Validate the data is meaningful.

---

## Goal
Run librosa on 2-3 songs you know well (e.g. a Svdden Death track, a YVM3 track, something melodic)
and paste the output into Claude to see if the tonal interpretation is actually useful.

---

## Setup

```bash
pip install librosa numpy
```

> **Note:** Full-song analysis is slower than a 60s clip. A 5-minute track typically takes 10–30 seconds to process depending on your machine. That's expected.

---

## Test Script

Save this as `test_analysis.py` and drop it in the same folder as your audio files.

```python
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

def analyze_song(filepath):
    print(f"\n{'='*50}")
    print(f"Analyzing: {filepath}")
    print(f"{'='*50}")

    # Load full song (no duration limit)
    print("Loading full audio file...")
    y, sr = librosa.load(filepath)
    duration_sec = librosa.get_duration(y=y, sr=sr)
    print(f"Duration:             {duration_sec/60:.1f} min ({duration_sec:.0f}s)")

    # --- TEMPO / RHYTHM ---
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    print(f"Tempo:                {float(tempo):.1f} BPM")

    # --- ENERGY ---
    rms = librosa.feature.rms(y=y)
    energy_mean = float(np.mean(rms))
    energy_std = float(np.std(rms))
    print(f"Energy (RMS avg):     {energy_mean:.4f}")
    print(f"Energy (RMS std):     {energy_std:.4f}  (higher = more dynamic range)")

    # --- BRIGHTNESS ---
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    brightness = float(np.mean(centroid))
    print(f"Brightness:           {brightness:.1f} Hz")

    # --- HARMONIC vs PERCUSSIVE ---
    y_harm, y_perc = librosa.effects.hpss(y)
    harmonic_energy = float(np.mean(np.abs(y_harm)))
    percussive_energy = float(np.mean(np.abs(y_perc)))
    ratio = harmonic_energy / (percussive_energy + 1e-6)
    print(f"Harmonic energy:      {harmonic_energy:.4f}")
    print(f"Percussive energy:    {percussive_energy:.4f}")
    print(f"Harmonic/Perc ratio:  {ratio:.2f}  (lower = more percussive/aggressive)")

    # --- SPECTRAL ROLLOFF (sub-bass heaviness) ---
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    rolloff_mean = float(np.mean(rolloff))
    print(f"Spectral rolloff:     {rolloff_mean:.1f} Hz  (lower = more bass-heavy)")

    # --- ONSET STRENGTH (how punchy/aggressive the hits are) ---
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_mean = float(np.mean(onset_env))
    onset_max = float(np.max(onset_env))
    print(f"Onset strength avg:   {onset_mean:.4f}  (higher = more aggressive transients)")
    print(f"Onset strength max:   {onset_max:.4f}")

    # --- KEY + MODE (major/minor) ---
    key, mode = estimate_key_and_mode(y, sr)
    print(f"Estimated Key:        {key} {mode}")

    # --- ZERO CROSSING RATE (noisiness/harshness) ---
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = float(np.mean(zcr))
    print(f"Zero Crossing Rate:   {zcr_mean:.4f}  (higher = harsher/noisier texture)")

    print(f"{'='*50}\n")


# --- RUN ON YOUR SONGS ---
# Put your audio files in the same folder and update the filenames below

analyze_song("song1.mp3")   # e.g. a Svdden Death track
analyze_song("song2.mp3")   # e.g. a YVM3 track
# analyze_song("song3.mp3") # add more as needed
```

---

## How to Run

```bash
python test_analysis.py
```

---

## What Each Number Means

| Feature | Low value means | High value means |
|---|---|---|
| Tempo (BPM) | Slow / half-time feel | Fast / high energy |
| Energy RMS avg | Quiet / reserved | Loud / intense |
| Energy RMS std | Flat / consistent loudness | Dynamic / lots of contrast between sections |
| Brightness (Hz) | Dark / heavy / bass-dominant | Bright / harsh / trebly |
| Harmonic/Perc ratio | Percussive / drum-heavy | Melodic / tonal |
| Spectral rolloff (Hz) | Bass-heavy / sub-dominant | Treble-heavy |
| Onset strength | Soft transitions | Punchy / aggressive hits |
| Zero Crossing Rate | Clean / tonal texture | Noisy / distorted / harsh |
| Key + mode | — | e.g. "D minor" vs "D major" changes mood interpretation entirely |

---

## After Running

Paste the full output into Claude with this prompt:

```
Here are the librosa audio analysis results for two songs:

[paste output here]

Based on these numbers:
1. Describe each song tonally in plain language (like how you'd describe it to someone who hasn't heard it)
2. What genre or subgenre does each actually fit based on the data?
3. What keywords would you use to describe the sonic character of each?
4. Suggest 3-5 artists or songs that would sound genuinely similar to each based on these features
```

---

## What We're Validating

- [ ] Does librosa actually produce meaningfully different numbers between different subgenres?
- [ ] Does Claude's interpretation of those numbers match what your ears tell you?
- [ ] Are the recommendations actually good, or generic?

If yes to all three → the concept works, time to build the app.
If no → figure out which features need adjusting before building anything.

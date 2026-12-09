import json, urllib.request, tempfile, os, subprocess
import librosa

with open("data/tracks.json", "r", encoding="utf-8") as f:
    tracks = json.load(f)

for i, track in enumerate(tracks, 1):
    url = track.get("preview_url")
    if not url:
        continue
    m4a_path = wav_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tmp_m4a:
            m4a_path = tmp_m4a.name
            urllib.request.urlretrieve(url, m4a_path)

        wav_path = m4a_path.replace(".m4a", ".wav")
        # Use macOS native afconvert to decode Apple's .m4a into standard .wav
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", m4a_path, wav_path], check=True)

        y, sr = librosa.load(wav_path, duration=25)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = round(float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo))

        track["bpm"] = bpm
        track["tempo_energy"] = (
            "slow_ambient" if bpm < 102 else
            "midtempo_groove" if bpm < 120 else
            "upbeat_dance" if bpm < 132 else "high_energy_club"
        )
        print(f"[{i}/{len(tracks)}] {track['artist']} - {track['title']}: {bpm} BPM -> {track['tempo_energy']}")
    except Exception as e:
        print(f"[{i}/{len(tracks)}] Skipped {track['title']}: {e}")
    finally:
        for p in (m4a_path, wav_path):
            if p and os.path.exists(p):
                os.remove(p)

with open("data/tracks.json", "w", encoding="utf-8") as f:
    json.dump(tracks, f, indent=2)

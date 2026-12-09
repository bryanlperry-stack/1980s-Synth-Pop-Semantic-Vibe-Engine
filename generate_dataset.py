import os
import json
import time
import urllib.request
import urllib.parse
from typing import Literal, List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Load your API key
with open(".env", "r") as f:
    for line in f:
        if line.startswith("GEMINI_API_KEY="):
            os.environ["GEMINI_API_KEY"] = line.strip().split("=", 1)[1]

# 2. Controlled Vocabulary (Strictly 80s Synth-Pop & Electronic)
Subgenre = Literal[
    "minimal_synth", "italo_disco", "new_romantic",
    "sophisti_pop", "darkwave", "hi_nrg", "electropop"
]
SynthTimbre = Literal[
    "warm_analog_pad", "glassy_dx7_fm", "rubbery_moog_bass",
    "arpeggiated_sequence", "orchestra_hit", "brass_stabs", "icy_string_machine"
]
DrumAndMix = Literal[
    "gated_reverb_snare", "crisp_linndrum", "minimal_808",
    "motorik_pulse", "drenched_chorus", "dry_claustrophobic", "stadium_reverb"
]
Mood = Literal[
    "nocturnal", "melancholic", "euphoric", "cold_detached",
    "neon_drenched", "cinematic", "anxious", "romantic"
]

class SonicTags(BaseModel):
    subgenre: Subgenre
    synth_timbres: List[SynthTimbre] = Field(min_length=1, max_length=3)
    drums_and_mix: List[DrumAndMix] = Field(min_length=1, max_length=3)
    mood_and_vibe: List[Mood] = Field(min_length=1, max_length=3)

# Curated real 80s synth-leaning artists (including synth-heavy sophisti-pop like The Blue Nile & Scritti Politti)
seed_artists = [
    "Depeche Mode", "New Order", "Yazoo", "Pet Shop Boys", "OMD",
    "Tears for Fears", "Human League", "Soft Cell", "Heaven 17", "Erasure",
    "The Blue Nile", "Scritti Politti", "China Crisis", "Talk Talk",
    "Ultravox", "Visage", "Japan", "Duran Duran", "Blancmange",
    "Clan of Xymox", "Fad Gadget", "John Foxx", "Bronski Beat", "Dead or Alive",
    "Gazebo", "Kano", "Valerie Dore", "Camouflage", "Propaganda", "Alphaville"
]

def fetch_real_80s_tracks(artist_name: str, limit: int = 3):
    query = urllib.parse.quote(artist_name)
    params = urllib.parse.urlencode({"term": artist_name, "entity": "song", "limit": 25})
    domain = "itunes." + "apple.com"
    url = f"https://{domain}/search?{params}"
    req = urllib.request.urlopen(url, timeout=10)
    data = json.loads(req.read().decode("utf-8"))
    
    verified = []
    seen_titles = set()
    for item in data.get("results", []):
        release_date = item.get("releaseDate", "")
        year = int(release_date[:4]) if len(release_date) >= 4 else 0
        title = item.get("trackName", "")
        # Filter strictly to 1980-1989 and skip remixes/live versions
        if 1980 <= year <= 1989 and "live" not in title.lower() and "remix" not in title.lower():
            clean_title = title.split("(")[0].strip()
            if clean_title.lower() not in seen_titles and item.get("artistName", "").lower() == artist_name.lower():
                seen_titles.add(clean_title.lower())
                verified.append({
                    "title": clean_title,
                    "artist": item["artistName"],
                    "year": year,
                    "preview_url": item.get("previewUrl", "")
                })
        if len(verified) >= limit:
            break
    return verified

client = genai.Client()
all_tracks = []
track_counter = 1

print("Fetching 100% real 1980-1989 tracks from iTunes API and tagging with Gemini...\n")

for artist in seed_artists:
    real_songs = fetch_real_80s_tracks(artist, limit=2)
    for song in real_songs:
        prompt = (
            f"Classify the real 1980s song '{song['title']}' by {song['artist']} ({song['year']}) "
            f"into our 80s synth-pop sonic texture schema based on its actual studio synthesizers, drums, and mood."
        )
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SonicTags,
                        temperature=0.2,
                    ),
                )
                tags = SonicTags.model_validate_json(response.text)
                track_entry = {
                    "id": f"track_{track_counter:03d}",
                    "title": song["title"],
                    "artist": song["artist"],
                    "year": song["year"],
                    "preview_url": song["preview_url"],
                    **tags.model_dump()
                }
                all_tracks.append(track_entry)
                print(f"[{track_counter:02d}] Verified & Tagged: {song['artist']} - {song['title']} ({song['year']}) -> {tags.subgenre}")
                track_counter += 1
                time.sleep(0.8)
                break
            except Exception:
                time.sleep(3)

with open("data/tracks.json", "w", encoding="utf-8") as f:
    json.dump(all_tracks, f, indent=2)

print(f"\nDone! Saved {len(all_tracks)} 100% REAL verified 80s tracks to data/tracks.json.")

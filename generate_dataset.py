import os
import json
import time
import urllib.request
import urllib.parse
from typing import Literal, List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Load API Key
if os.path.exists(".env"):
    with open(".env", "r") as f:
        for line in f:
            if line.startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = line.strip().split("=", 1)[1]

# 2. Controlled Vocabulary Schema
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
    "neon_drenched", "cinematic", "anxious", "romantic", "contemplative"
]
TempoEnergy = Literal[
    "slow_ambient", "midtempo_groove", "upbeat_dance", "high_energy_club"
]

class SonicTags(BaseModel):
    subgenre: Subgenre
    tempo_energy: TempoEnergy
    synth_timbres: List[SynthTimbre] = Field(min_length=1, max_length=3)
    drums_and_mix: List[DrumAndMix] = Field(min_length=1, max_length=3)
    mood_and_vibe: List[Mood] = Field(min_length=1, max_length=3)

# 3. Expanded 65-Artist Roster Across All 7 Subgenres
seed_artists = [
    # Classic Electropop & Synth-Pop
    "Depeche Mode", "New Order", "Yazoo", "Pet Shop Boys", "OMD",
    "Tears for Fears", "The Human League", "Soft Cell", "Heaven 17", "Erasure",
    "Eurythmics", "Gary Numan", "Howard Jones", "Thomas Dolby", "Thompson Twins",
    "A Flock of Seagulls", "Naked Eyes", "Information Society", "Book of Love", "Red Flag",
    "Camouflage", "Propaganda", "Alphaville", "A-ha", "Berlin",

    # New Romantic & Glossy UK Synth
    "Ultravox", "Visage", "Japan", "Duran Duran", "Blancmange",
    "Spandau Ballet", "ABC", "Kajagoogoo", "Simple Minds", "Orchestral Manoeuvres in the Dark",

    # Sophisti-Pop (Synth-Leaning & Atmospheric)
    "The Blue Nile", "Scritti Politti", "China Crisis", "Talk Talk", "Prefab Sprout",
    "Swing Out Sister", "Everything But the Girl", "The Style Council", "Aztec Camera",

    # Italo-Disco & European Electronic
    "Gazebo", "Kano", "Valerie Dore", "Scotch", "Koto",
    "Ken Laszlo", "Den Harrow", "Fancy", "Modern Talking", "Sandra",

    # Minimal Synth, Coldwave & Darkwave
    "Clan of Xymox", "Fad Gadget", "John Foxx", "Chris & Cosey", "Martin Dupont",
    "Oppenheimer Analysis", "Anne Clark", "The Sisters of Mercy",

    # Hi-NRG & Club Synth
    "Bronski Beat", "Dead or Alive", "Sylvester", "Patrick Cowley", "Divine"
]

def fetch_real_80s_tracks(artist_name: str, limit: int = 6):
    params = urllib.parse.urlencode({"term": artist_name, "entity": "song", "limit": 35})
    domain = "itunes." + "apple.com"
    url = f"https://{domain}/search?{params}"
    try:
        req = urllib.request.urlopen(url, timeout=10)
        data = json.loads(req.read().decode("utf-8"))
    except Exception as e:
        print(f"   [Warning] Could not fetch iTunes data for {artist_name}: {e}")
        return []
    
    verified = []
    seen_titles = set()
    for item in data.get("results", []):
        release_date = item.get("releaseDate", "")
        year = int(release_date[:4]) if len(release_date) >= 4 else 0
        title = item.get("trackName", "")
        # Filter strictly to 1980-1989 studio releases
        if 1980 <= year <= 1989 and not any(w in title.lower() for w in ["live", "remix", "instrumental", "karaoke", "edit"]):
            clean_title = title.split("(")[0].split("[")[0].strip()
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

print(f"Building expanded 350+ track catalog across {len(seed_artists)} artists...\n")

for idx, artist in enumerate(seed_artists, 1):
    print(f"--- Artist {idx}/{len(seed_artists)}: {artist} ---")
    real_songs = fetch_real_80s_tracks(artist, limit=6)
    
    for song in real_songs:
        prompt = (
            f"Classify the real 1980s song '{song['title']}' by {song['artist']} ({song['year']}) "
            f"into our 80s synth-pop schema. Be strict about tempo_energy: upbeat dance tracks like 'Rio' "
            f"are 'upbeat_dance', while atmospheric ballads like 'Tinseltown in the Rain' or 'Vienna' are 'slow_ambient'."
        )
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SonicTags,
                        temperature=0.1,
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
                print(f"   [{track_counter:03d}] {song['title']} ({song['year']}) -> {tags.subgenre} | {tags.tempo_energy}")
                track_counter += 1
                time.sleep(0.6)
                break
            except Exception:
                time.sleep(2.5)

    # Incremental save after each artist so progress is never lost
    with open("data/tracks.json", "w", encoding="utf-8") as f:
        json.dump(all_tracks, f, indent=2)

print(f"\nComplete! Saved {len(all_tracks)} verified 1980s tracks to data/tracks.json.")

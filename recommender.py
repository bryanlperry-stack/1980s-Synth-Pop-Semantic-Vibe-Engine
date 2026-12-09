import os
import json
import time
from typing import Literal, List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Load your API key from the .env file
with open(".env", "r") as f:
    for line in f:
        if line.startswith("GEMINI_API_KEY="):
            os.environ["GEMINI_API_KEY"] = line.strip().split("=", 1)[1]

# 2. Define your strict 1980s Controlled Vocabulary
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

class VibeQuery(BaseModel):
    subgenres: List[Subgenre] = Field(min_length=1, max_length=2)
    synth_timbres: List[SynthTimbre] = Field(min_length=1, max_length=3)
    drums_and_mix: List[DrumAndMix] = Field(min_length=1, max_length=3)
    mood_and_vibe: List[Mood] = Field(min_length=1, max_length=3)
    reasoning: str

def get_vibe_with_retry(client, prompt_text: str, current_vibe=None):
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VibeQuery,
                    temperature=0.2,
                ),
            )
            return VibeQuery.model_validate_json(response.text)
        except Exception:
            if attempt < 2:
                print("Server briefly busy, retrying in 2 seconds...")
                time.sleep(2)
    # Fallback: keep using the previous vibe if Google's server is completely slammed
    print("Using cached vibe profile while server recovers...")
    return current_vibe

# 3. Load your verified 80s tracks
with open("data/tracks.json", "r", encoding="utf-8") as file:
    tracks = json.load(file)

# 4. True Rolling Radio Loop
played_ids = set()
liked_tracks = []
skipped_tracks = []
client = genai.Client()

print(f"\nLoaded {len(tracks)} verified 1980s tracks into your rolling queue!")
current_prompt = input("\nDescribe your starting 80s synth-pop vibe: ")
needs_ai_refresh = True
vibe = None

while True:
    if needs_ai_refresh or vibe is None:
        feedback_context = ""
        if liked_tracks:
            feedback_context += f" User liked: {', '.join(liked_tracks[-3:])}."
        if skipped_tracks:
            feedback_context += f" User skipped (avoid similar vibe): {', '.join(skipped_tracks[-3:])}."

        full_prompt = (
            f"Translate this music vibe into 1980s synth-pop sonic tags: '{current_prompt}'. "
            f"If the user asks for a blend of two styles (like sophisti-pop and synth-pop), include both in subgenres.{feedback_context}"
        )
        vibe = get_vibe_with_retry(client, full_prompt, vibe)
        if vibe is None:
            print("Could not reach Gemini right now. Please try again in a moment.")
            break
        print(f"\nAI Sonic Translation: {vibe.subgenres} | {vibe.synth_timbres} | {vibe.mood_and_vibe}")

    # 5. Score unplayed tracks against blended subgenres & sonic textures
    scored_tracks = []
    for track in tracks:
        if track["id"] in played_ids:
            continue
        score = 0
        if track["subgenre"] in vibe.subgenres:
            score += 3
        score += len(set(track["synth_timbres"]) & set(vibe.synth_timbres)) * 2
        score += len(set(track["drums_and_mix"]) & set(vibe.drums_and_mix)) * 2
        score += len(set(track["mood_and_vibe"]) & set(vibe.mood_and_vibe)) * 1
        scored_tracks.append((score, track))

    if not scored_tracks:
        print("You've played every track in the database! Resetting history...")
        played_ids.clear()
        continue

    scored_tracks.sort(key=lambda x: x[0], reverse=True)
    top_track = scored_tracks[0][1]
    played_ids.add(top_track["id"])

    print(f"Now Playing: {top_track['artist']} - {top_track['title']} ({top_track['year']}) [{top_track['subgenre']}]")
    if top_track.get("preview_url"):
        print(f"30s Audio Preview: {top_track['preview_url']}")
    
    action = input("Controls -> [like] | [skip] | [next] | [vibe] to change mood | [quit]: ").strip().lower()
    
    if action == "quit":
        print("Shutting down queue. Great session!")
        break
    elif action == "like":
        liked_tracks.append(f"{top_track['artist']} - {top_track['title']}")
        needs_ai_refresh = True
        print(f"-> Saved to likes! Refining '{current_prompt}'...")
    elif action == "skip":
        skipped_tracks.append(f"{top_track['artist']} - {top_track['title']}")
        needs_ai_refresh = True
        print("-> Skipped! Steering the next track away from that sound...")
    elif action == "vibe":
        current_prompt = input("\nEnter your new 80s synth-pop vibe: ")
        needs_ai_refresh = True
    else:
        # 'next' skips the API call completely and plays the next ranked match instantly!
        needs_ai_refresh = False

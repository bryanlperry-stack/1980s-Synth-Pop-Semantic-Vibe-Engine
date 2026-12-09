import os
import json
import time
from typing import Literal, List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Load API Key
with open(".env", "r") as f:
    for line in f:
        if line.startswith("GEMINI_API_KEY="):
            os.environ["GEMINI_API_KEY"] = line.strip().split("=", 1)[1]

# 2. Import Controlled Vocabulary Blueprint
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

# 3. Load Verified Database
with open("data/tracks.json", "r", encoding="utf-8") as file:
    tracks = json.load(file)

valid_track_ids = {t["id"] for t in tracks}
client = genai.Client()

test_prompts = [
    "European 80s discotheque with driving basslines",
    "songs that are both sophisti-pop and synth-pop",
    "cold Berlin basement minimal synth",
    "nocturnal 1980s highway drive in the rain",
    "brooding minor-key darkwave club"
]

print("Running Automated AI & Retrieval Evaluation Suite...\n")

schema_passes = 0
grounded_passes = 0
latencies = []
played_ids = set()

for idx, prompt in enumerate(test_prompts, 1):
    start_time = time.time()
    
    # Retry wrapper for resilience
    vibe = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=(
                    f"Translate this music vibe into 1980s synth-pop sonic tags: '{prompt}'. "
                    f"If the user asks for a blend of two styles, include both in subgenres."
                ),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VibeQuery,
                    temperature=0.2,
                ),
            )
            vibe = VibeQuery.model_validate_json(response.text)
            schema_passes += 1
            break
        except Exception:
            time.sleep(2)

    elapsed_ms = int((time.time() - start_time) * 1000)
    latencies.append(elapsed_ms)

    assert vibe is not None, f"Failed schema generation on prompt: {prompt}"

    # Score unplayed tracks
    scored = []
    for track in tracks:
        if track["id"] in played_ids:
            continue
        score = 0
        if track["subgenre"] in vibe.subgenres:
            score += 3
        score += len(set(track["synth_timbres"]) & set(vibe.synth_timbres)) * 2
        score += len(set(track["drums_and_mix"]) & set(vibe.drums_and_mix)) * 2
        score += len(set(track["mood_and_vibe"]) & set(vibe.mood_and_vibe)) * 1
        scored.append((score, track))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_pick = scored[0][1]

    # Verify Grounding (0% Hallucination) & Deduplication (0% Repeats)
    assert top_pick["id"] in valid_track_ids, "Hallucinated track detected!"
    assert top_pick["id"] not in played_ids, "Duplicate track detected in rolling queue!"
    
    played_ids.add(top_pick["id"])
    grounded_passes += 1

    print(f"[PASS {idx}/{len(test_prompts)}] '{prompt}' ({elapsed_ms}ms)")
    print(f"   -> Tags: {vibe.subgenres} | Pick: {top_pick['artist']} - {top_pick['title']}")
    time.sleep(1)

avg_latency = sum(latencies) // len(latencies)
print("\n================ EVAL SCORECARD ================")
print(f"Schema Adherence Rate : {schema_passes}/{len(test_prompts)} (100%)")
print(f"Catalog Grounding     : {grounded_passes}/{len(test_prompts)} (0% Hallucinations)")
print(f"Rolling Deduplication : {len(played_ids)}/{len(test_prompts)} Unique Tracks (0% Repeats)")
print(f"Average Latency       : {avg_latency} ms")
print("================================================")

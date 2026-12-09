import os
import json
import time
import random
import streamlit as st
from typing import Literal, List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Load API Key safely
api_key_loaded = False
if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    api_key_loaded = True
elif os.path.exists(".env"):
    with open(".env", "r") as f:
        for line in f:
            if line.startswith("GEMINI_API_KEY="):
                val = line.strip().split("=", 1)[1]
                if val:
                    os.environ["GEMINI_API_KEY"] = val
                    api_key_loaded = True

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

class VibeQuery(BaseModel):
    subgenres: List[Subgenre] = Field(min_length=1, max_length=2)
    tempo_energy: TempoEnergy
    synth_timbres: List[SynthTimbre] = Field(min_length=1, max_length=3)
    drums_and_mix: List[DrumAndMix] = Field(min_length=1, max_length=3)
    mood_and_vibe: List[Mood] = Field(min_length=1, max_length=3)
    reasoning: str

def load_tracks():
    with open("data/tracks.json", "r", encoding="utf-8") as file:
        return json.load(file)

def fallback_keyword_vibe(prompt_text: str) -> VibeQuery:
    text = prompt_text.lower()
    subgenres = []
    if "sophisti" in text:
        subgenres.append("sophisti_pop")
    if "italo" in text or "disco" in text or "europe" in text:
        subgenres.append("italo_disco")
    if "minimal" in text or "cold" in text or "berlin" in text:
        subgenres.append("minimal_synth")
    if "romantic" in text or "lush" in text:
        subgenres.append("new_romantic")
    if "dark" in text or "goth" in text:
        subgenres.append("darkwave")
    if "hi-nrg" in text or "club" in text:
        subgenres.append("hi_nrg")
    if not subgenres or "synth" in text:
        if "electropop" not in subgenres and len(subgenres) < 2:
            subgenres.append("electropop")

    tempo = "midtempo_groove"
    moods = ["nocturnal", "neon_drenched"]
    if any(w in text for w in ["slow", "contemplative", "sad", "melanchol", "ambient", "ballad", "chill"]):
        tempo = "slow_ambient"
        moods = ["contemplative", "melancholic"]
    elif any(w in text for w in ["fast", "dance", "danceable", "disco", "party", "upbeat", "energy", "club", "energetic"]):
        tempo = "upbeat_dance"
        moods = ["euphoric", "neon_drenched"]

    return VibeQuery(
        subgenres=subgenres[:2],
        tempo_energy=tempo,
        synth_timbres=["arpeggiated_sequence", "brass_stabs"],
        drums_and_mix=["motorik_pulse", "crisp_linndrum"],
        mood_and_vibe=moods,
        reasoning="Fallback local keyword parser used (Gemini API unavailable or key missing)."
    )

def get_vibe(prompt_text: str, current_vibe=None):
    if not api_key_loaded:
        return fallback_keyword_vibe(prompt_text)
    client = genai.Client()
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VibeQuery,
                    temperature=0.1,
                ),
            )
            return VibeQuery.model_validate_json(response.text)
        except Exception:
            time.sleep(1.5)
    return fallback_keyword_vibe(prompt_text)

def pick_next_track(tracks, vibe, played_ids, recent_artists):
    slow_moods = {"contemplative", "melancholic", "cold_detached"}
    fast_moods = {"euphoric", "neon_drenched"}

    def is_tempo_compatible(track_tempo: str) -> bool:
        if vibe.tempo_energy == "slow_ambient":
            return track_tempo == "slow_ambient"
        elif vibe.tempo_energy in ["upbeat_dance", "high_energy_club"]:
            return track_tempo in ["upbeat_dance", "high_energy_club"]
        else:
            # midtempo_groove excludes slow_ambient ballads
            return track_tempo != "slow_ambient"

    def score_candidates(ignore_played: bool, strict_artist: bool):
        scored = []
        for track in tracks:
            if not ignore_played and track["id"] in played_ids:
                continue

            track_tempo = track.get("tempo_energy", "midtempo_groove")
            # STRICT TEMPO LOCK: Never cross fast and slow tracks!
            if not is_tempo_compatible(track_tempo):
                continue

            if strict_artist and track["artist"].lower() in [a.lower() for a in recent_artists[-3:]]:
                continue

            score = 0
            if track_tempo == vibe.tempo_energy:
                score += 10
            if track["subgenre"] in vibe.subgenres:
                score += 4

            track_moods = set(track["mood_and_vibe"])
            vibe_moods = set(vibe.mood_and_vibe)
            score += len(track_moods & vibe_moods) * 4

            if (vibe_moods & slow_moods) and (track_moods & fast_moods):
                score -= 12
            if (vibe_moods & fast_moods) and (track_moods & slow_moods):
                score -= 12

            score += len(set(track["synth_timbres"]) & set(vibe.synth_timbres)) * 1
            score += len(set(track["drums_and_mix"]) & set(vibe.drums_and_mix)) * 1
            score += random.uniform(0, 0.5)
            scored.append((score, track))
        return scored

    for ignore_p, strict_a in [(False, True), (False, False), (True, True), (True, False)]:
        candidates = score_candidates(ignore_p, strict_a)
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
    return None


# 3. Web App UI Setup
st.set_page_config(page_title="80s Synth-Pop Vibe Radio", page_icon="🎹")
st.title("🎹 1980s Synth-Pop Vibe Radio")
st.caption("v2.1 — Strict Tempo Filtering & Anti-Repeat Rolling Queue")

tracks = load_tracks()
st.sidebar.metric("Catalog Size", f"{len(tracks)} Verified Tracks")

for key, default in [
    ("played_ids", []),
    ("recent_artists", []),
    ("liked", []),
    ("skipped", []),
    ("current_vibe", None),
    ("current_track", None),
    ("prompt", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

st.sidebar.metric("Tracks Played This Session", len(st.session_state.played_ids))

prompt_input = st.text_input(
    "Describe your 80s synth-pop vibe:",
    placeholder="e.g., fast danceable 80s synth pop, or slow contemplative synth pop"
)

if st.button("Start Rolling Radio", type="primary") and prompt_input:
    st.session_state.prompt = prompt_input
    st.session_state.played_ids = []
    st.session_state.recent_artists = []
    st.session_state.liked = []
    st.session_state.skipped = []

    with st.spinner("Translating vibe into 1980s studio hardware & tempo tags..."):
        full_prompt = (
            f"Translate this music vibe into 1980s synth-pop sonic tags: '{prompt_input}'. "
            f"Pay strict attention to tempo_energy: "
            f"- 'slow', 'contemplative', 'ballad', 'ambient' -> 'slow_ambient'. "
            f"- 'fast', 'dance', 'danceable', 'upbeat', 'disco' -> 'upbeat_dance' or 'high_energy_club'. "
            f"Include up to 2 subgenres if blended."
        )
        vibe = get_vibe(full_prompt)
        st.session_state.current_vibe = vibe
        next_t = pick_next_track(tracks, vibe, st.session_state.played_ids, st.session_state.recent_artists)
        if next_t:
            st.session_state.played_ids.append(next_t["id"])
            st.session_state.recent_artists.append(next_t["artist"])
            st.session_state.current_track = next_t

if st.session_state.current_track and st.session_state.current_vibe:
    track = st.session_state.current_track
    vibe = st.session_state.current_vibe

    st.divider()
    st.subheader(f"Now Playing: {track['artist']} — {track['title']} ({track['year']})")
    st.markdown(
        f"**Subgenre:** `{track['subgenre']}` | **Pacing:** `{track.get('tempo_energy', 'N/A')}` | "
        f"**Mood:** `{', '.join(track['mood_and_vibe'])}`"
    )
    st.markdown(f"**Synths:** `{', '.join(track['synth_timbres'])}` | **Mix:** `{', '.join(track['drums_and_mix'])}`")
    
    if track.get("preview_url"):
        st.audio(track["preview_url"])

    with st.expander("See AI Sonic Translation & Reasoning", expanded=True):
        st.write(f"**Target Subgenres:** {vibe.subgenres}")
        st.write(f"**Target Pacing & Mood:** `{vibe.tempo_energy}` | {vibe.mood_and_vibe}")
        st.write(f"**Target Hardware:** {vibe.synth_timbres} + {vibe.drums_and_mix}")
        st.write(f"**Reasoning:** {vibe.reasoning}")

    col1, col2, col3 = st.columns(3)
    
    def advance_queue(refresh_ai: bool):
        if refresh_ai:
            fb = ""
            if st.session_state.liked:
                fb += f" User liked: {', '.join(st.session_state.liked[-3:])}."
            if st.session_state.skipped:
                fb += f" User skipped: {', '.join(st.session_state.skipped[-3:])}."
            full_p = f"Translate this vibe into 1980s synth-pop tags: '{st.session_state.prompt}'. Maintain the requested tempo_energy unless user feedback changes it.{fb}"
            st.session_state.current_vibe = get_vibe(full_p, st.session_state.current_vibe)
        next_t = pick_next_track(tracks, st.session_state.current_vibe, st.session_state.played_ids, st.session_state.recent_artists)
        if not next_t:
            st.session_state.played_ids = []
            next_t = pick_next_track(tracks, st.session_state.current_vibe, st.session_state.played_ids, st.session_state.recent_artists)
        st.session_state.played_ids.append(next_t["id"])
        st.session_state.recent_artists.append(next_t["artist"])
        st.session_state.current_track = next_t
        st.rerun()

    if col1.button("👍 Like & Keep Rolling"):
        st.session_state.liked.append(f"{track['artist']} - {track['title']}")
        advance_queue(refresh_ai=True)

    if col2.button("⏭️ Next Track"):
        advance_queue(refresh_ai=False)

    if col3.button("👎 Skip & Steer Away"):
        st.session_state.skipped.append(f"{track['artist']} - {track['title']}")
        advance_queue(refresh_ai=True)

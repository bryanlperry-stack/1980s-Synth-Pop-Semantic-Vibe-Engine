import os
import json
import time
import random
import streamlit as st
from typing import Literal, List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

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

def detect_prompt_overrides(prompt_text: str):
    text = prompt_text.lower()
    tempo = None
    if any(w in text for w in ["slow", "contemplative", "sad", "melanchol", "ambient", "ballad", "chill", "downtempo"]):
        tempo = "slow_ambient"
    elif any(w in text for w in ["fast", "dance", "danceable", "disco", "party", "upbeat", "energy", "club", "energetic", "hi-nrg"]):
        tempo = "upbeat_dance"

    explicit_subgenres = []
    if "sophisti" in text:
        explicit_subgenres.append("sophisti_pop")
    if "italo" in text:
        explicit_subgenres.append("italo_disco")
    if "minimal" in text or "coldwave" in text:
        explicit_subgenres.append("minimal_synth")
    if "new romantic" in text:
        explicit_subgenres.append("new_romantic")
    if "darkwave" in text or "goth" in text:
        explicit_subgenres.append("darkwave")
    if "hi-nrg" in text or "hi nrg" in text:
        explicit_subgenres.append("hi_nrg")
    if ("synth-pop" in text or "synth pop" in text or "electropop" in text) and len(explicit_subgenres) < 2:
        if "only" not in text and ("both" in text or "and" in text or not explicit_subgenres):
            explicit_subgenres.append("electropop")

    return tempo, explicit_subgenres[:2]

def fallback_keyword_vibe(prompt_text: str) -> VibeQuery:
    tempo_override, sub_override = detect_prompt_overrides(prompt_text)
    subgenres = sub_override if sub_override else ["electropop"]
    tempo = tempo_override if tempo_override else "midtempo_groove"
    moods = ["contemplative", "melancholic"] if tempo == "slow_ambient" else ["nocturnal", "neon_drenched"]

    return VibeQuery(
        subgenres=subgenres,
        tempo_energy=tempo,
        synth_timbres=["warm_analog_pad", "glassy_dx7_fm"],
        drums_and_mix=["crisp_linndrum", "drenched_chorus"],
        mood_and_vibe=moods,
        reasoning="Matched using deterministic local keyword parser."
    )

def get_vibe(prompt_text: str, raw_user_prompt: str = ""):
    target_text = raw_user_prompt or prompt_text
    tempo_override, sub_override = detect_prompt_overrides(target_text)

    if not api_key_loaded:
        return fallback_keyword_vibe(target_text)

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
            vibe = VibeQuery.model_validate_json(response.text)
            if tempo_override == "slow_ambient":
                vibe.tempo_energy = "slow_ambient"
            elif tempo_override == "upbeat_dance" and vibe.tempo_energy not in ["upbeat_dance", "high_energy_club"]:
                vibe.tempo_energy = "upbeat_dance"
            if sub_override:
                vibe.subgenres = sub_override
            return vibe
        except Exception:
            time.sleep(1.5)
    return fallback_keyword_vibe(target_text)

def pick_next_track(tracks, vibe, played_ids, recent_artists, has_explicit_tempo: bool, has_explicit_subgenre: bool):
    slow_moods = {"contemplative", "melancholic", "cold_detached"}
    fast_moods = {"euphoric", "neon_drenched"}

    def passes_bpm_gate(track: dict) -> bool:
        bpm = track.get("bpm", 115)
        tempo = track.get("tempo_energy", "midtempo_groove")
        if vibe.tempo_energy == "slow_ambient":
            return bpm <= 112 and tempo in ["slow_ambient", "midtempo_groove"]
        elif vibe.tempo_energy in ["upbeat_dance", "high_energy_club"]:
            return bpm >= 116 and tempo in ["upbeat_dance", "high_energy_club"]
        return True

    def score_candidates(ignore_played: bool, strict_subgenre: bool, strict_bpm: bool, strict_artist: bool):
        scored = []
        for track in tracks:
            if not ignore_played and track["id"] in played_ids:
                continue
            if strict_artist and track["artist"].lower() in [a.lower() for a in recent_artists[-2:]]:
                continue
            if strict_subgenre and track["subgenre"] not in vibe.subgenres:
                continue
            if strict_bpm and has_explicit_tempo and not passes_bpm_gate(track):
                continue

            score = 0
            if track["subgenre"] in vibe.subgenres:
                score += 15

            bpm = track.get("bpm", 115)
            if vibe.tempo_energy in ["upbeat_dance", "high_energy_club"]:
                score += (bpm - 110) * 0.2
            elif vibe.tempo_energy == "slow_ambient":
                score += (115 - bpm) * 0.2

            track_moods = set(track["mood_and_vibe"])
            vibe_moods = set(vibe.mood_and_vibe)
            score += len(track_moods & vibe_moods) * 3

            if (vibe_moods & slow_moods) and (track_moods & fast_moods):
                score -= 8
            if (vibe_moods & fast_moods) and (track_moods & slow_moods):
                score -= 8

            score += len(set(track["synth_timbres"]) & set(vibe.synth_timbres)) * 1
            score += len(set(track["drums_and_mix"]) & set(vibe.drums_and_mix)) * 1
            score += random.uniform(0, 1.0)
            scored.append((score, track))
        return scored

    if has_explicit_subgenre:
        passes = [
            (False, True, True, True),
            (False, True, True, False),
            (False, True, False, False),
            (True, True, False, False),
        ]
    else:
        passes = [
            (False, True, True, True),
            (False, True, False, False),
            (False, False, False, False),
            (True, False, False, False),
        ]

    for ignore_p, strict_s, strict_b, strict_a in passes:
        candidates = score_candidates(ignore_p, strict_s, strict_b, strict_a)
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
    return None

st.set_page_config(page_title="80s Synth-Pop Vibe Radio", page_icon="🎹")
st.title("🎹 1980s Synth-Pop Vibe Radio")
st.caption("v3.3 — Strict Subgenre Lock, DSP BPM Filtering & Anti-Repeat Queue")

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
    placeholder="e.g., ONLY sophisti-pop songs, or upbeat danceable 80s synth pop"
)

if st.button("Start Rolling Radio", type="primary") and prompt_input:
    st.session_state.prompt = prompt_input
    st.session_state.played_ids = []
    st.session_state.recent_artists = []
    st.session_state.liked = []
    st.session_state.skipped = []

    tempo_ov, sub_ov = detect_prompt_overrides(prompt_input)
    with st.spinner("Translating vibe into 1980s studio hardware & subgenre locks..."):
        full_prompt = f"Translate this music vibe into 1980s synth-pop sonic tags: '{prompt_input}'."
        vibe = get_vibe(full_prompt, raw_user_prompt=prompt_input)
        st.session_state.current_vibe = vibe
        next_t = pick_next_track(
            tracks, vibe, st.session_state.played_ids, st.session_state.recent_artists,
            has_explicit_tempo=bool(tempo_ov), has_explicit_subgenre=bool(sub_ov)
        )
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
        f"**Subgenre:** `{track['subgenre']}` | **Tempo:** `{track.get('bpm', 'N/A')} BPM` (`{track.get('tempo_energy', 'N/A')}`) | "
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
        tempo_ov, sub_ov = detect_prompt_overrides(st.session_state.prompt)
        if refresh_ai:
            fb = ""
            if st.session_state.liked:
                fb += f" User liked: {', '.join(st.session_state.liked[-3:])}."
            if st.session_state.skipped:
                fb += f" User skipped: {', '.join(st.session_state.skipped[-3:])}."
            full_p = f"Translate this vibe into 1980s synth-pop tags: '{st.session_state.prompt}'.{fb}"
            st.session_state.current_vibe = get_vibe(full_p, raw_user_prompt=st.session_state.prompt)
        next_t = pick_next_track(
            tracks, st.session_state.current_vibe, st.session_state.played_ids, st.session_state.recent_artists,
            has_explicit_tempo=bool(tempo_ov), has_explicit_subgenre=bool(sub_ov)
        )
        if next_t:
            if next_t["id"] in st.session_state.played_ids:
                st.session_state.played_ids = []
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

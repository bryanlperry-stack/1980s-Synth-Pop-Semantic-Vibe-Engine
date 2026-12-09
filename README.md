# 1980s Synth-Pop Semantic Vibe Engine

A hybrid AI music recommendation engine that translates abstract, situational prompts (e.g., *"European 80s discotheque"* or *"nocturnal 80s highway drive"*) into structured 1980s studio synthesis and production attributes to power a real-time rolling playlist.

## System Architecture

```mermaid
flowchart LR
    A[User Vibe Prompt] --> B[Gemini 3.5 Flash-Lite<br/>Constrained Decoding]
    B --> C[Pydantic VibeQuery<br/>Multi-Label Schema]
    C --> D[Weighted Set-Intersection<br/>Scoring Engine]
    E[(Verified 1980s Catalog<br/>iTunes API + Gemini Tags)] --> D
    D --> F[Rolling Radio Queue<br/>Like / Skip Session Steering]
    F -->|Explicit Feedback| B
```

## Key Engineering Highlights

* **Schema-Enforced Constrained Decoding:** Uses Pydantic `Literal` enums paired with Gemini Structured Outputs (`response_schema`) to lock the model onto a controlled 1980s acoustic vocabulary (`minimal_synth`, `italo_disco`, `sophisti_pop`, `glassy_dx7_fm`, `gated_reverb_snare`), eliminating invalid tag hallucinations.
* **Hybrid Multi-Label Vibe Blending:** Models `subgenres` as a multi-label list (`min_length=1, max_length=2`) alongside hardware-level production traits. A deterministic weighted scoring function computes set intersections across subgenre (+3), synth/drum hardware (+2), and mood (+1), surfacing crossover tracks (e.g., *synth-pop + sophisti-pop*) even when tracks carry a single primary genre tag.
* **Grounded Zero-Hallucination Catalog (`generate_dataset.py`):** Bootstraps track metadata directly from the Apple iTunes Search API (filtered strictly to `1980–1989` studio releases with 30-second audio previews) before enriching each verified track with studio hardware tags.
* **Stateless In-Context Session Adaptation:** Supports continuous radio-style playback with explicit (`like`, `skip`) and implicit (`next`) feedback loops. Recent likes/skips dynamically steer subsequent LLM translations in-context, while `next` transitions bypass LLM calls entirely for zero-latency playback and lower token usage.
* **Resilient API Handling:** Implements exponential/timed retry loops with cached vibe fallbacks to prevent session interruptions during upstream `503` traffic spikes.
## Evaluation & Benchmarks (`/evals`)

To verify system reliability before deployment, an automated evaluation suite (`evals/run_evals.py`) tests the semantic query parser and rolling retrieval engine across multi-genre, situational, and hardware-specific prompts:

| Metric | Result | Verification Method |
| :--- | :--- | :--- |
| **Schema Adherence Rate** | **100% (5/5)** | Strict Pydantic `Literal` enum validation via Gemini Structured Outputs |
| **Catalog Grounding** | **100% (0% Hallucinations)** | Every recommended track ID verified against `data/tracks.json` |
| **Rolling Deduplication** | **100% (0% Repeats)** | Session state tracking (`played_ids`) across multi-turn rolling queues |
| **Average Response Latency** | **~1043 ms** | End-to-end semantic parsing + deterministic set-intersection ranking |


## Quickstart

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd synthpop-recommender
   ```

2. **Install dependencies:**
   ```bash
   pip3 install -r requirements.txt
   ```

3. **Configure your API key:**
   ```bash
   cp .env.example .env
   # Add your free Google AI Studio key inside .env
   ```

4. **Run the rolling playlist engine:**
   ```bash
   python3 recommender.py
   ```

import json

with open("data/tracks.json", "r", encoding="utf-8") as file:
    tracks = json.load(file)

print(f"Loaded {len(tracks)} 80s synth-pop tracks!\n")

for track in tracks:
    print(f"- {track['artist']} - {track['title']} ({track['year']}) | Subgenre: {track['subgenre']}")

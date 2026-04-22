import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

# ─── Song Pool ───────────────────────────────────────────────────────────────
SONGS = [
    # Pop
    ("Blinding Lights", "The Weeknd", "Pop", 2020),
    ("As It Was", "Harry Styles", "Pop", 2022),
    ("Anti-Hero", "Taylor Swift", "Pop", 2022),
    ("Flowers", "Miley Cyrus", "Pop", 2023),
    ("Levitating", "Dua Lipa", "Pop", 2020),
    ("Save Your Tears", "The Weeknd", "Pop", 2020),
    ("Good 4 U", "Olivia Rodrigo", "Pop", 2021),
    ("Stay", "The Kid LAROI", "Pop", 2021),
    ("Peaches", "Justin Bieber", "Pop", 2021),
    ("Watermelon Sugar", "Harry Styles", "Pop", 2019),
    ("drivers license", "Olivia Rodrigo", "Pop", 2021),
    ("Unholy", "Sam Smith", "Pop", 2022),
    ("Heat Waves", "Glass Animals", "Pop", 2020),
    ("Industry Baby", "Lil Nas X", "Pop", 2021),
    ("MONTERO", "Lil Nas X", "Pop", 2021),
    ("Easy On Me", "Adele", "Pop", 2021),
    ("abcdefu", "GAYLE", "Pop", 2021),
    ("About Damn Time", "Lizzo", "Pop", 2022),
    ("Running Up That Hill", "Kate Bush", "Pop", 1985),
    ("Shivers", "Ed Sheeran", "Pop", 2021),
    # Hip-Hop
    ("God's Plan", "Drake", "Hip-Hop", 2018),
    ("HUMBLE.", "Kendrick Lamar", "Hip-Hop", 2017),
    ("Rockstar", "Post Malone", "Hip-Hop", 2017),
    ("Sicko Mode", "Travis Scott", "Hip-Hop", 2018),
    ("Sunflower", "Post Malone", "Hip-Hop", 2018),
    ("Lucid Dreams", "Juice WRLD", "Hip-Hop", 2018),
    ("Mo Bamba", "Sheck Wes", "Hip-Hop", 2018),
    ("OLD TOWN ROAD", "Lil Nas X", "Hip-Hop", 2019),
    ("Thotiana", "Blueface", "Hip-Hop", 2019),
    ("Life Is Good", "Future", "Hip-Hop", 2020),
    ("The Box", "Roddy Ricch", "Hip-Hop", 2019),
    ("Savage", "Megan Thee Stallion", "Hip-Hop", 2020),
    ("WAP", "Cardi B", "Hip-Hop", 2020),
    ("Laugh Now Cry Later", "Drake", "Hip-Hop", 2020),
    ("Essence", "Wizkid", "Hip-Hop", 2020),
    # R&B
    ("Señorita", "Shawn Mendes", "R&B", 2019),
    ("Positions", "Ariana Grande", "R&B", 2020),
    ("Leave The Door Open", "Bruno Mars", "R&B", 2021),
    ("Telepatía", "Kali Uchis", "R&B", 2020),
    ("Essence", "Tems", "R&B", 2020),
    ("SLOW MOTION", "Trey Songz", "R&B", 2017),
    ("For You", "Liam Payne", "R&B", 2018),
    ("Smile", "Nat King Cole", "R&B", 1954),
    ("Golden", "Jill Scott", "R&B", 2004),
    ("Adorn", "Miguel", "R&B", 2012),
    # Rock
    ("Smells Like Teen Spirit", "Nirvana", "Rock", 1991),
    ("Bohemian Rhapsody", "Queen", "Rock", 1975),
    ("Hotel California", "Eagles", "Rock", 1977),
    ("Sweet Child O' Mine", "Guns N' Roses", "Rock", 1987),
    ("Back in Black", "AC/DC", "Rock", 1980),
    ("Stairway to Heaven", "Led Zeppelin", "Rock", 1971),
    ("Mr. Brightside", "The Killers", "Rock", 2003),
    ("Seven Nation Army", "The White Stripes", "Rock", 2003),
    ("Somebody That I Used to Know", "Gotye", "Rock", 2011),
    ("Take Me Out", "Franz Ferdinand", "Rock", 2004),
    # Electronic
    ("Titanium", "David Guetta", "Electronic", 2011),
    ("Levels", "Avicii", "Electronic", 2011),
    ("Animals", "Martin Garrix", "Electronic", 2013),
    ("Wake Me Up", "Avicii", "Electronic", 2013),
    ("Lean On", "Major Lazer", "Electronic", 2015),
    ("Don't You Worry Child", "Swedish House Mafia", "Electronic", 2012),
    ("Clarity", "Zedd", "Electronic", 2012),
    ("Turn Down for What", "DJ Snake", "Electronic", 2013),
    ("Midnight City", "M83", "Electronic", 2011),
    ("Strobe", "deadmau5", "Electronic", 2009),
    # Latin
    ("Despacito", "Luis Fonsi", "Latin", 2017),
    ("Con Calma", "Daddy Yankee", "Latin", 2019),
    ("Taki Taki", "DJ Snake", "Latin", 2018),
    ("MIA", "Bad Bunny", "Latin", 2018),
    ("Hawái", "Maluma", "Latin", 2020),
    ("Dákiti", "Bad Bunny", "Latin", 2020),
    ("Perreo", "Justin Quiles", "Latin", 2019),
    ("Tusa", "KAROL G", "Latin", 2019),
    ("Ay, DiOs Mío!", "KAROL G", "Latin", 2020),
    ("Unforgettable", "French Montana", "Latin", 2017),
    # Indie
    ("505", "Arctic Monkeys", "Indie", 2007),
    ("Do I Wanna Know?", "Arctic Monkeys", "Indie", 2013),
    ("R U Mine?", "Arctic Monkeys", "Indie", 2013),
    ("Pumped Up Kicks", "Foster The People", "Indie", 2010),
    ("Ho Hey", "The Lumineers", "Indie", 2012),
    ("Stubborn Love", "The Lumineers", "Indie", 2012),
    ("Holocene", "Bon Iver", "Indie", 2011),
    ("Skinny Love", "Bon Iver", "Indie", 2007),
    ("Little Talks", "Of Monsters and Men", "Indie", 2011),
    ("Crystalised", "The xx", "Indie", 2009),
    # Jazz/Soul
    ("What a Wonderful World", "Louis Armstrong", "Jazz", 1967),
    ("Feeling Good", "Nina Simone", "Jazz", 1965),
    ("Take Five", "Dave Brubeck", "Jazz", 1959),
    ("So What", "Miles Davis", "Jazz", 1959),
    ("Fly Me to the Moon", "Frank Sinatra", "Jazz", 1964),
    ("My Favorite Things", "John Coltrane", "Jazz", 1960),
]

MOODS = ["Happy", "Sad", "Energetic", "Calm", "Romantic", "Angry", "Melancholic", "Uplifting"]

def gen_features(genre):
    """Generate realistic audio features based on genre."""
    base = {
        "Pop":        dict(energy=0.7, valence=0.65, danceability=0.72, acousticness=0.15, instrumentalness=0.02, tempo=120),
        "Hip-Hop":    dict(energy=0.75, valence=0.55, danceability=0.80, acousticness=0.08, instrumentalness=0.01, tempo=95),
        "R&B":        dict(energy=0.60, valence=0.60, danceability=0.75, acousticness=0.20, instrumentalness=0.02, tempo=100),
        "Rock":       dict(energy=0.85, valence=0.50, danceability=0.55, acousticness=0.10, instrumentalness=0.10, tempo=130),
        "Electronic": dict(energy=0.88, valence=0.60, danceability=0.82, acousticness=0.03, instrumentalness=0.25, tempo=128),
        "Latin":      dict(energy=0.78, valence=0.78, danceability=0.85, acousticness=0.12, instrumentalness=0.03, tempo=115),
        "Indie":      dict(energy=0.60, valence=0.55, danceability=0.58, acousticness=0.35, instrumentalness=0.08, tempo=115),
        "Jazz":       dict(energy=0.40, valence=0.65, danceability=0.55, acousticness=0.70, instrumentalness=0.30, tempo=90),
    }.get(genre, dict(energy=0.65, valence=0.60, danceability=0.65, acousticness=0.20, instrumentalness=0.05, tempo=110))
    noise = lambda v, s=0.10: float(np.clip(v + np.random.normal(0, s), 0, 1))
    return {
        "energy":           noise(base["energy"]),
        "valence":          noise(base["valence"]),
        "danceability":     noise(base["danceability"]),
        "acousticness":     noise(base["acousticness"]),
        "instrumentalness": noise(base["instrumentalness"], 0.05),
        "tempo":            float(np.clip(base["tempo"] + np.random.normal(0, 12), 60, 200)),
        "loudness":         float(np.clip(-5 + np.random.normal(0, 4), -20, 0)),
        "speechiness":      float(np.clip(np.random.beta(1.5, 8), 0, 1)),
        "liveness":         float(np.clip(np.random.beta(2, 8), 0, 1)),
        "duration_ms":      int(np.clip(np.random.normal(210000, 30000), 120000, 360000)),
        "popularity":       int(np.clip(np.random.normal(72, 15), 10, 100)),
        "key":              random.randint(0, 11),
        "mode":             random.randint(0, 1),
        "time_signature":   random.choice([3, 4, 4, 4]),
    }

# ─── Build songs DataFrame ────────────────────────────────────────────────────
rows = []
for i, (title, artist, genre, year) in enumerate(SONGS):
    feats = gen_features(genre)
    mood = random.choice(MOODS)
    rows.append({
        "song_id":   f"S{i+1:04d}",
        "title":     title,
        "artist":    artist,
        "genre":     genre,
        "year":      year,
        "mood":      mood,
        **feats,
        "album":     f"{title} (Album)",
        "image_url": f"https://picsum.photos/seed/{i+42}/300/300",
    })

songs_df = pd.DataFrame(rows)
songs_df.to_csv("/home/claude/music_recommender/data/songs.csv", index=False)

# ─── Build user-listening DataFrame (collaborative filtering data) ────────────
NUM_USERS = 300
user_ids = [f"U{i+1:04d}" for i in range(NUM_USERS)]
song_ids = songs_df["song_id"].tolist()

listen_rows = []
for uid in user_ids:
    # Each user listens to 15-40 songs with varying play counts & ratings
    n = random.randint(15, 40)
    user_songs = random.sample(song_ids, n)
    genre_pref = random.choice(songs_df["genre"].unique())
    for sid in user_songs:
        song_genre = songs_df.loc[songs_df["song_id"] == sid, "genre"].values[0]
        base_rating = 4.0 if song_genre == genre_pref else 3.0
        listen_rows.append({
            "user_id":    uid,
            "song_id":    sid,
            "play_count": random.randint(1, 50),
            "rating":     round(float(np.clip(base_rating + np.random.normal(0, 0.8), 1, 5)), 1),
            "liked":      random.random() > 0.4,
        })

listens_df = pd.DataFrame(listen_rows)
listens_df.to_csv("/home/claude/music_recommender/data/user_listens.csv", index=False)

print(f"✅  songs.csv       → {len(songs_df)} songs")
print(f"✅  user_listens.csv → {len(listens_df)} listen events across {NUM_USERS} users")

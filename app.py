import html
import hashlib
import re
from functools import lru_cache

import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

from analysis import analyze_audio, load_audio_from_bytes




st.set_page_config(
    page_title="Sonora — The Listening Room",
    page_icon="♫",
    layout="wide",
    initial_sidebar_state="collapsed",
)



PAPER = "#FFFCF6"
INK = "#3C4036"
MUTED = "#74766B"
TERRA = "#B96F58"
PEACH = "#E9BBA7"
SAGE = "#B5C1A9"
BLUE = "#B5CDD5"
LAVENDER = "#D0C1DD"
BORDER = "#DDD3C3"



def ui(content):
    st.html(content)


def safe(value):
    return html.escape(str(value))



def metric_card(label, value, description="", tint="paper"):

    backgrounds = {
        "paper": PAPER,
        "peach": "#F4E0D5",
        "sage": "#E4E9DE",
        "blue": "#E1EAED",
        "lavender": "#EAE3EF",
    }

    background = backgrounds.get(tint, PAPER)

    ui(f"""
    <div style="
        background:{background};
        border:1px solid {BORDER};
        border-radius:8px;
        padding:20px;
        min-height:145px;
        margin-bottom:12px;
        box-sizing:border-box;
    ">
        <div style="
            color:#55594D;
            font-family:'DM Mono',monospace;
            font-size:10px;
            font-weight:500;
            letter-spacing:1.4px;
            text-transform:uppercase;
            margin-bottom:18px;
        ">{safe(label)}</div>
        <div style="
            color:#A9553E;
            font-family:'Instrument Serif',Georgia,serif;
            font-size:38px;
            line-height:1.1;
            overflow-wrap:anywhere;
        ">{safe(value)}</div>
        <div style="
            color:#626459;
            font-family:'DM Sans',sans-serif;
            font-size:12px;
            margin-top:10px;
            line-height:1.5;
        ">{safe(description)}</div>
    </div>
    """)


# ============================================================
# DESIGN SYSTEM
# ============================================================

st.markdown("""
<style>
@import url(
'https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap'
);

:root {
    --paper: #FFFCF6;
    --ink: #3C4036;
    --muted: #74766B;
    --terra: #B96F58;
    --border: #DDD3C3;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 5% 12%,
            rgba(233,187,167,.30),
            transparent 34%
        ),
        radial-gradient(
            ellipse at 95% 25%,
            rgba(181,205,213,.35),
            transparent 32%
        ),
        linear-gradient(
            140deg,
            #F5EFE4,
            #EEE5D7,
            #F7F0E6
        );
    color: var(--ink);
}

.block-container {
    max-width: 1320px;
    padding: 1.5rem 2.2rem 4rem;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3, h4 {
    font-family: 'Instrument Serif', Georgia, serif !important;
    color: #3C4036 !important;
    font-weight: 400 !important;
    letter-spacing: -.035em;
}

p, label {
    color: #55594D;
}

header[data-testid="stHeader"] {
    background: rgba(245,239,228,.92);
}

#MainMenu, footer {
    visibility: hidden;
}

/* NAVIGATION */

.sonora-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 8px 0 18px;
    margin-bottom: 34px;
    border-bottom: 1px solid var(--border);
}

.sonora-logo {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 36px;
    letter-spacing: -2px;
    color: var(--ink);
}

.sonora-logo span {
    color: var(--terra);
}

.nav-note {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 1.3px;
    text-transform: uppercase;
}

.nav-badge {
    border: 1px solid #D7B6A7;
    border-radius: 30px;
    padding: 8px 12px;
    color: #874D3C;
    font-family: 'DM Mono', monospace;
    font-size: 9px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    min-height: 350px;
    padding: clamp(25px, 5vw, 65px);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 32px;
    background: linear-gradient(
        110deg,
        rgba(255,252,246,.98),
        rgba(255,252,246,.88) 55%,
        rgba(233,187,167,.48)
    );
}

.hero-art {
    position: absolute;
    right: 7%;
    top: 10%;
    width: 270px;
    height: 270px;
    border-radius: 48% 52% 61% 39% / 40% 45% 55% 60%;
    background:
        radial-gradient(circle at 35% 30%, #FFF9EF, transparent 23%),
        radial-gradient(circle at 35% 40%, #E9BBA7, transparent 48%),
        radial-gradient(circle at 68% 65%, #D0C1DD, transparent 50%),
        radial-gradient(circle at 50% 50%, #B5C1A9, transparent 72%);
    animation: drift 12s ease-in-out infinite;
}

.hero-note {
    position: absolute;
    right: 17%;
    top: 29%;
    z-index: 1;
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 75px;
    color: rgba(60,64,54,.7);
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 650px;
}

.eyebrow, .section-kicker {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    color: #A9553E;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: clamp(55px, 7vw, 94px);
    line-height: .92;
    letter-spacing: -3.5px;
    color: var(--ink);
    margin: 25px 0;
    animation: rise .8s ease both;
}

.hero-title em {
    color: var(--terra);
    font-weight: 400;
}

.hero-description {
    max-width: 440px;
    font-size: 14px;
    line-height: 1.9;
    color: #626459;
}

.handwritten {
    font-family: 'Instrument Serif', Georgia, serif;
    font-style: italic;
    font-size: 20px;
    color: #A9553E;
    margin-top: 20px;
}

@keyframes drift {
    0%, 100% { transform: translateY(0) rotate(0); }
    50% { transform: translateY(-10px) rotate(8deg); }
}

@keyframes rise {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

/* SECTIONS */

.section-kicker {
    margin: 36px 0 10px;
}

.section-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: clamp(30px, 4vw, 44px);
    letter-spacing: -1.5px;
    color: var(--ink);
    margin-bottom: 8px;
}

.section-copy {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.8;
    margin-bottom: 22px;
}

/* CARDS */

.paper-card {
    background: rgba(255,252,246,.95);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 22px;
    margin-bottom: 12px;
}

.card-label {
    color: #55594D;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin-bottom: 14px;
}

.card-caption {
    color: #626459;
    font-size: 12px;
    margin-top: 9px;
    line-height: 1.6;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background: #B96F58 !important;
    color: white !important;
    border: 1px solid #B96F58 !important;
    border-radius: 5px !important;
    min-height: 43px;
    font-size: 13px;
    transition: all .2s ease;
}

.stButton > button p,
.stDownloadButton > button p {
    color: white !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #985A46 !important;
    border-color: #985A46 !important;
    transform: translateY(-2px);
}

/* UPLOAD */

div[data-testid="stFileUploader"] {
    background: rgba(255,252,246,.8);
    border: 1px dashed #CDB7A8;
    border-radius: 7px;
    padding: 12px;
}

/* INPUTS */

.stTextArea textarea,
.stTextInput input {
    background: #FFFCF6 !important;
    color: #3C4036 !important;
    border-color: #DDD3C3 !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #FFFCF6;
    color: #3C4036;
}

[data-testid="stToggle"] label,
[data-testid="stRadio"] label {
    color: #3C4036 !important;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    color: #55594D;
    padding: 12px;
}

.stTabs [aria-selected="true"] {
    color: #A9553E !important;
    border-bottom: 2px solid #B96F58 !important;
}

/* LYRICS */

.lyric-line {
    padding: 14px 16px;
    margin: 6px 0;
    border-left: 2px solid #B96F58;
    border-radius: 3px;
    background: rgba(255,252,246,.88);
}

.lyric-time {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: #626459;
}

.lyric-chords {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    color: #A9553E;
    margin: 7px 0;
}

.lyric-text {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 23px;
    color: #3C4036;
    line-height: 1.5;
}

/* CHORD CARDS */

.chord-card {
    background: rgba(255,252,246,.95);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 17px;
    margin-bottom: 10px;
}

.chord-name {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 35px;
    color: #A9553E;
}

/* FOOTER */

.sonora-footer {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 14px;
    border-top: 1px solid var(--border);
    padding-top: 18px;
    margin-top: 45px;
    color: #626459;
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
    line-height: 1.8;
}

@media(max-width:800px) {
    .block-container {
        padding: 15px 15px 40px;
    }

    .nav-note {
        display: none;
    }

    .hero {
        min-height: 430px;
    }

    .hero-art {
        width: 165px;
        height: 165px;
        right: -5px;
        top: 62%;
        opacity: .65;
    }

    .hero-note {
        right: 12%;
        top: 67%;
        font-size: 48px;
    }
}

@media(prefers-reduced-motion:reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}
</style>
""", unsafe_allow_html=True)




def style_plot(fig):

    fig.patch.set_facecolor(PAPER)

    for ax in fig.axes:
        ax.set_facecolor(PAPER)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(INK)

        for spine in ax.spines.values():
            spine.set_color(BORDER)

    return fig


def make_waveform(y, sr):

    step = max(1, int(np.ceil(len(y) / 6000)))

    signal = y[::step]
    times = np.arange(len(signal)) * step / sr

    fig, ax = plt.subplots(figsize=(12, 3))

    ax.fill_between(
        times,
        signal,
        0,
        color=PEACH,
        alpha=.7,
        linewidth=0,
    )

    ax.plot(
        times,
        signal,
        color=TERRA,
        linewidth=.7,
    )

    ax.axhline(0, color=BORDER, linewidth=.7)

    ax.set_xlim(0, max(len(y) / sr, .1))
    ax.set_xlabel("TIME / SECONDS", fontsize=8)
    ax.set_ylabel("AMPLITUDE", fontsize=8)

    style_plot(fig)
    fig.tight_layout()

    return fig


def make_spectrogram(y, sr):

    spec = librosa.stft(y, n_fft=2048, hop_length=512)

    db = librosa.amplitude_to_db(
        np.abs(spec),
        ref=np.max,
    )

    cmap = LinearSegmentedColormap.from_list(
        "sonora",
        [SAGE, BLUE, LAVENDER, PEACH, TERRA],
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    image = librosa.display.specshow(
        db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="log",
        cmap=cmap,
        ax=ax,
    )

    ax.set_title(
        "FREQUENCIES IN THE AFTERNOON",
        loc="left",
        fontsize=10,
    )

    style_plot(fig)

    colorbar = fig.colorbar(image, ax=ax, pad=.02)
    colorbar.ax.tick_params(colors=MUTED, labelsize=8)

    fig.tight_layout()

    return fig


def make_chroma(matrix, sr):

    cmap = LinearSegmentedColormap.from_list(
        "sonora_chroma",
        [PAPER, SAGE, BLUE, LAVENDER, PEACH, TERRA],
    )

    fig, ax = plt.subplots(figsize=(12, 3.5))

    librosa.display.specshow(
        matrix,
        sr=sr,
        x_axis="time",
        y_axis="chroma",
        cmap=cmap,
        ax=ax,
    )

    ax.set_title(
        "TWELVE NOTES, A THOUSAND LITTLE WORLDS",
        loc="left",
        fontsize=10,
    )

    style_plot(fig)
    fig.tight_layout()

    return fig


# ============================================================
# CACHED AUDIO ANALYSIS
# ============================================================

@st.cache_data(show_spinner=False, max_entries=3)
def cached_analysis(audio_bytes):

    y, sr = load_audio_from_bytes(
        audio_bytes,
        sr=22050,
    )

    results = analyze_audio(y, sr)

    return y, sr, results




def parse_lrc(content):

    entries = []

    pattern = re.compile(
        r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]"
    )

    for raw_line in content.splitlines():

        matches = list(pattern.finditer(raw_line))

        if not matches:
            continue

        text = pattern.sub("", raw_line).strip()

        for match in matches:

            minutes = int(match.group(1))
            seconds = int(match.group(2))
            fraction = match.group(3) or "0"

            decimal = int(fraction) / (10 ** len(fraction))

            entries.append({
                "time": minutes * 60 + seconds + decimal,
                "text": text,
            })

    return sorted(entries, key=lambda item: item["time"])



def render_lyrics(lyrics, chords):

    for index, line in enumerate(lyrics):

        timestamp = line.get("time")

        if timestamp is None:
            time_label = "UNTIMED"
            chord_names = []

        else:

            time_label = (
                f"{int(timestamp // 60):02d}:"
                f"{timestamp % 60:05.2f}"
            )

            next_time = (
                lyrics[index + 1]["time"]
                if index + 1 < len(lyrics)
                else float("inf")
            )

            chord_names = [
                chord["chord"]
                for chord in chords
                if (
                    chord["start"] < next_time
                    and chord["end"] > timestamp
                )
            ]

        chord_text = " · ".join(dict.fromkeys(chord_names))

        ui(f"""
        <div class="lyric-line">
            <div class="lyric-time">{safe(time_label)}</div>
            <div class="lyric-chords">{safe(chord_text or "—")}</div>
            <div class="lyric-text">{safe(line["text"])}</div>
        </div>
        """)



ui("""
<div class="sonora-nav">
    <div class="sonora-logo">sonora<span>.</span></div>
    <div class="nav-note">A LISTENING ROOM FOR CURIOUS PEOPLE</div>
    <div class="nav-badge">LISTEN · LEARN · PLAY</div>
</div>
""")




ui("""
<div class="hero">
    <div class="hero-art"></div>
    <div class="hero-note">♫</div>
    <div class="hero-content">
        <div class="eyebrow">A LITTLE SCIENCE · A LOT OF FEELING</div>
        <div class="hero-title">
            Hear it.<br>
            <em>Feel around.</em><br>
            Play it back.
        </div>
        <div class="hero-description">
            Every song hides a tiny universe.
            Explore its rhythm, harmony and frequencies,
            then turn what you hear into something you can play.
        </div>
        <div class="handwritten">
            for long afternoons & songs on repeat ♫
        </div>
    </div>
</div>
""")



ui("""
<div class="section-kicker">00 / YOUR LISTENING ROOM</div>
<div class="section-title">Choose your little universe.</div>
<div class="section-copy">
Keep the experience simple, or open up the technical details.
</div>
""")

c1, c2, c3, c4 = st.columns(4)

with c1:
    show_visuals = st.toggle("Visual studies", value=True)

with c2:
    show_rhythm = st.toggle("Rhythm", value=True)

with c3:
    show_songbook = st.toggle("Lyrics + chords", value=True)

with c4:
    show_technical = st.toggle("Technical details", value=False)

st.divider()




ui("""
<div class="section-kicker">01 / BRING A SONG</div>
<div class="section-title">What have you been listening to?</div>
<div class="section-copy">
Upload a track to explore its estimated musical structure.
</div>
""")

upload_col, note_col = st.columns([1.2, 1], gap="large")

with upload_col:

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
    )

with note_col:

    ui("""
    <div class="paper-card" style="background:#E4E9DE">
        <div class="card-label">A NOTE FROM SONORA</div>
        <div style="
            font-family:'Instrument Serif',Georgia,serif;
            font-size:30px;
            color:#3C4036;
            line-height:1.1;
        ">
            The same song<br>can be a different place.
        </div>
        <div class="card-caption">
            LISTEN → NOTICE → WONDER → REPEAT
        </div>
    </div>
    """)




if "sonora_data" not in st.session_state:
    st.session_state.sonora_data = None

if "sonora_hash" not in st.session_state:
    st.session_state.sonora_hash = None

if "sonora_lyrics" not in st.session_state:
    st.session_state.sonora_lyrics = []

if "sonora_lyrics_hash" not in st.session_state:
    st.session_state.sonora_lyrics_hash = None




if uploaded_file is None:

    ui("""
    <div class="paper-card">
        <div class="card-label">THE LISTENING ROOM IS READY</div>
        <div style="
            font-family:'Instrument Serif',Georgia,serif;
            font-size:28px;
            color:#3C4036;
        ">
            Waiting for a song to arrive.
        </div>
        <div class="card-caption">
            Your waveform, harmony and songbook will appear here.
        </div>
    </div>
    <div class="sonora-footer">
        <span>SONORA · AN EXPERIMENT IN LISTENING</span>
        <span>MADE OF FREQUENCIES & FEELINGS ♡</span>
    </div>
    """)

    st.stop()



audio_bytes = uploaded_file.getvalue()

audio_hash = hashlib.sha256(audio_bytes).hexdigest()

if st.session_state.sonora_hash != audio_hash:

    st.session_state.sonora_data = None
    st.session_state.sonora_hash = audio_hash
    st.session_state.sonora_lyrics = []
    st.session_state.sonora_lyrics_hash = None

ui(f"""
<div class="paper-card" style="background:#F4E0D5">
    <div class="card-label">NOW IN THE LISTENING ROOM</div>
    <div style="
        font-family:'Instrument Serif',Georgia,serif;
        font-size:27px;
        color:#3C4036;
        overflow-wrap:anywhere;
    ">
        ♫ {safe(uploaded_file.name)}
    </div>
    <div class="card-caption">
        {len(audio_bytes) / (1024 * 1024):.2f} MB · AUDIO READY
    </div>
</div>
""")

st.audio(audio_bytes)



if st.button(
    "Open the song up ↗",
    use_container_width=True,
    type="primary",
):

    try:

        with st.spinner("Listening closely…"):

            y, sr, results = cached_analysis(audio_bytes)

        st.session_state.sonora_data = {
            "waveform": y,
            "sr": sr,
            "results": results,
        }

        st.success("Your track is ready to explore.")

    except Exception as exc:

        st.error("Sonora couldn't analyze this track.")

        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")

        st.stop()




data = st.session_state.sonora_data

if data is None:
    st.info("Press **Open the song up** to begin.")
    st.stop()

y = data["waveform"]
sr = data["sr"]
results = data["results"]

info = results["audio_info"]
tempo = results["tempo"]
key = results["key"]
chroma = results["chroma"]
chords = results["chords"]




ui("""
<div class="section-kicker">02 / FIRST IMPRESSIONS</div>
<div class="section-title">A few things the song is telling us.</div>
<div class="section-copy">
Musical estimates, not absolute ground truth.
</div>
""")

key_name = (
    f'{key["key"]} {key["mode"]}'
    if key.get("key") != "Unknown"
    else "Unknown"
)

metrics = [
    ("THE PULSE", f'{tempo["bpm"]:.1f}', "Estimated beats per minute", "peach"),
    ("THE KEY", key_name, "Estimated musical key", "sage"),
    ("THE LENGTH", info["duration_formatted"], "Minutes : seconds", "blue"),
    ("THE CHORDS", len(chords), "Detected chord segments", "lavender"),
]

cols = st.columns(4, gap="small")

for col, (label, value, description, tint) in zip(cols, metrics):

    with col:
        metric_card(label, value, description, tint)




ui("""
<div class="section-kicker">03 / INSTRUMENT STUDIO</div>
<div class="section-title">Turn the song into something you can play.</div>
<div class="section-copy">
Explore estimated chord changes and their timestamps.
</div>
""")

instrument = st.radio(
    "Choose your instrument",
    ["Guitar", "Piano"],
    horizontal=True,
)

transpose = st.slider(
    "Transpose displayed chord names",
    min_value=-11,
    max_value=11,
    value=0,
)


NOTE_NAMES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
]

NOTE_ALIASES = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
}


def transpose_chord_name(name, semitones):

    match = re.match(r"^([A-G])([#b]?)(.*)$", str(name).strip())

    if not match:
        return str(name)

    root = match.group(1) + match.group(2)
    suffix = match.group(3)

    root = NOTE_ALIASES.get(root, root)

    if root not in NOTE_NAMES:
        return str(name)

    index = NOTE_NAMES.index(root)

    return NOTE_NAMES[(index + semitones) % 12] + suffix


chord_rows = []

for chord in chords:

    chord_rows.append({
        "Chord": transpose_chord_name(chord["chord"], transpose),
        "Start (s)": round(float(chord["start"]), 2),
        "End (s)": round(float(chord["end"]), 2),
        "Similarity": round(float(chord.get("confidence", 0)), 3),
    })

chord_df = pd.DataFrame(chord_rows)

if chord_df.empty:

    st.warning("No chord segments were detected.")

else:

    unique_chords = list(dict.fromkeys(chord_df["Chord"].tolist()))

    st.markdown("##### Chord progression")

    cols = st.columns(min(4, len(unique_chords)))

    for i, chord_name in enumerate(unique_chords):

        with cols[i % len(cols)]:

            ui(f"""
            <div class="chord-card">
                <div class="card-label">CHORD {i + 1}</div>
                <div class="chord-name">{safe(chord_name)}</div>
            </div>
            """)

    selected_chord = st.selectbox(
        "Inspect a chord",
        unique_chords,
    )

    st.markdown(f"### {safe(selected_chord)}")

    if instrument == "Guitar":

        st.caption("Standard tuning: E · A · D · G · B · E")

        st.info(
            "Chord fingering diagrams are not generated by this version. "
            "The chord name is an estimate; the appropriate guitar voicing "
            "depends on the chord quality and arrangement."
        )

    else:

        root_match = re.match(r"^([A-G][#b]?)", selected_chord)

        if root_match:

            root = NOTE_ALIASES.get(root_match.group(1), root_match.group(1))

            if root in NOTE_NAMES:

                root_index = NOTE_NAMES.index(root)

                st.write("**Root note:**", root)

                st.write(
                    "**Chromatic scale:**",
                    " · ".join(
                        NOTE_NAMES[(root_index + i) % 12]
                        for i in range(12)
                    ),
                )

        st.info(
            "This identifies the root and chromatic scale. "
            "It is not a complete piano chord voicing."
        )

    st.markdown("##### Chord timeline")

    st.dataframe(
        chord_df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download chord progression ↓",
        data=chord_df.to_csv(index=False).encode("utf-8"),
        file_name="sonora_chords.csv",
        mime="text/csv",
    )




if show_songbook:

    ui("""
    <div class="section-kicker">04 / THE SONGBOOK</div>
    <div class="section-title">Lyrics, with the harmony underneath.</div>
    <div class="section-copy">
Paste lyrics or upload timestamped LRC lyrics.
    </div>
    """)

    paste_tab, upload_tab = st.tabs(["Paste lyrics", "Upload .lrc"])

    with paste_tab:

        pasted = st.text_area(
            "Lyrics",
            placeholder="One lyric line at a time…",
            height=200,
        )

        if st.button("Build my songbook"):

            st.session_state.sonora_lyrics = [
                {"time": None, "text": line.strip()}
                for line in pasted.splitlines()
                if line.strip()
            ]

            st.session_state.sonora_lyrics_hash = audio_hash

            st.success("Lyrics added.")

    with upload_tab:

        lrc_file = st.file_uploader(
            "Upload timestamped lyrics",
            type=["lrc"],
            key="lrc_upload",
        )

        if lrc_file is not None:

            try:

                content = lrc_file.getvalue().decode("utf-8-sig")
                parsed = parse_lrc(content)

                if parsed:

                    st.write(f"{len(parsed)} timestamped lines found.")

                    if st.button("Use these lyrics"):

                        st.session_state.sonora_lyrics = parsed
                        st.session_state.sonora_lyrics_hash = audio_hash

                        st.success("Lyrics loaded.")

                else:

                    st.warning(
                        "No timestamps found. Expected format: [00:12.50]"
                    )

            except UnicodeDecodeError:

                st.error("The LRC file could not be decoded as UTF-8.")

    lyrics = st.session_state.sonora_lyrics

    if st.session_state.sonora_lyrics_hash != audio_hash:
        lyrics = []

    if lyrics:

        render_lyrics(lyrics, chords)

        lyrics_df = pd.DataFrame([
            {
                "Time": line.get("time"),
                "Lyrics": line["text"],
            }
            for line in lyrics
        ])

        st.download_button(
            "Download lyrics ↓",
            data=lyrics_df.to_csv(index=False).encode("utf-8"),
            file_name="sonora_lyrics.csv",
            mime="text/csv",
        )

    else:

        st.info("Add lyrics or upload an LRC file to begin.")



if show_visuals:

    ui("""
    <div class="section-kicker">05 / VISUAL STUDIES</div>
    <div class="section-title">Sound, seen from another angle.</div>
    <div class="section-copy">
Waveform, frequency spectrum and pitch-class structure.
    </div>
    """)

    wave_tab, spec_tab, chroma_tab = st.tabs([
        "〰 Waveform",
        "☼ Spectrogram",
        "▦ Chroma",
    ])

    with wave_tab:

        fig = make_waveform(y, sr)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    with spec_tab:

        fig = make_spectrogram(y, sr)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    with chroma_tab:

        fig = make_chroma(chroma["chroma_matrix"], sr)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        pitch_df = pd.DataFrame({
            "Pitch class": chroma["pitch_classes"],
            "Average energy": chroma["average_chroma"],
        }).sort_values("Average energy", ascending=False)

        st.markdown("##### Notes with the highest average energy")

        st.bar_chart(
            pitch_df.set_index("Pitch class"),
            y="Average energy",
        )




if show_rhythm:

    ui("""
    <div class="section-kicker">06 / RHYTHM NOTES</div>
    <div class="section-title">Find the pulse.</div>
    <div class="section-copy">
Explore the estimated tempo and detected beat positions.
    </div>
    """)

    left, right = st.columns([1, 2])

    with left:

        metric_card(
            "BEATS PER MINUTE",
            f'{tempo["bpm"]:.1f}',
            "Estimated tempo",
            "sage",
        )

    with right:

        beat_times = tempo.get("beat_times", [])

        if len(beat_times):

            beat_df = pd.DataFrame({
                "Beat": np.arange(1, len(beat_times) + 1),
                "Time (seconds)": beat_times,
            })

            st.dataframe(
                beat_df,
                use_container_width=True,
                hide_index=True,
                height=250,
            )

            st.download_button(
                "Download beat map ↓",
                data=beat_df.to_csv(index=False).encode("utf-8"),
                file_name="sonora_beats.csv",
                mime="text/csv",
            )

        else:

            st.info("No reliable beat positions were detected.")




if show_technical:

    ui("""
    <div class="section-kicker">07 / UNDER THE HOOD</div>
    <div class="section-title">A little nerd corner.</div>
    <div class="section-copy">
The measurements behind this listening session.
    </div>
    """)

    technical = [
        ("SAMPLE COUNT", f'{info["sample_count"]:,}', "Decoded samples", "paper"),
        ("PEAK AMPLITUDE", f'{info["peak_amplitude"]:.4f}', "Highest absolute sample", "peach"),
        ("RMS AMPLITUDE", f'{info["rms_amplitude"]:.4f}', "Root mean square amplitude", "sage"),
        ("SAMPLE RATE", f'{sr:,} Hz', "Samples per second", "blue"),
    ]

    cols = st.columns(4)

    for col, (label, value, description, tint) in zip(cols, technical):

        with col:
            metric_card(label, value, description, tint)

    st.caption(
        "Audio is analyzed in mono. Estimates may be less reliable for "
        "complex mixes, percussion-heavy tracks or ambiguous harmony."
    )



ui("""
<div class="section-kicker">08 / KEEP A LITTLE RECORD</div>
<div class="section-title">Take your session with you.</div>
<div class="section-copy">
Download the current analysis summary.
</div>
""")

summary = {
    "filename": uploaded_file.name,
    "duration_seconds": info["duration_seconds"],
    "duration": info["duration_formatted"],
    "sample_rate": sr,
    "estimated_bpm": tempo["bpm"],
    "estimated_key": key["key"],
    "estimated_mode": key["mode"],
    "chord_segments": len(chords),
    "peak_amplitude": info["peak_amplitude"],
    "rms_amplitude": info["rms_amplitude"],
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Property", "Value"],
)

st.download_button(
    "Export my Sonora session ↓",
    data=summary_df.to_csv(index=False).encode("utf-8"),
    file_name="sonora_session.csv",
    mime="text/csv",
    use_container_width=True,
)



ui("""
<div class="sonora-footer">
    <span>SONORA · AN EXPERIMENT IN LISTENING</span>
    <span>FOR LONG AFTERNOONS & SONGS ON REPEAT ♡</span>
    <span>MADE OF FREQUENCIES AND FEELINGS</span>
</div>
""")
import html
import hashlib
import re
from functools import lru_cache

import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

from analysis import analyze_audio, load_audio_from_bytes




st.set_page_config(
    page_title="Sonora — The Listening Room",
    page_icon="♫",
    layout="wide",
    initial_sidebar_state="collapsed",
)




PAPER = "#FFFCF6"
INK = "#3C4036"
MUTED = "#74766B"
TERRA = "#B96F58"
PEACH = "#E9BBA7"
SAGE = "#B5C1A9"
BLUE = "#B5CDD5"
LAVENDER = "#D0C1DD"
BORDER = "#DDD3C3"



def ui(content):
    st.html(content)


def safe(value):
    return html.escape(str(value))




def metric_card(label, value, description="", tint="paper"):

    backgrounds = {
        "paper": PAPER,
        "peach": "#F4E0D5",
        "sage": "#E4E9DE",
        "blue": "#E1EAED",
        "lavender": "#EAE3EF",
    }

    background = backgrounds.get(tint, PAPER)

    ui(f"""
    <div style="
        background:{background};
        border:1px solid {BORDER};
        border-radius:8px;
        padding:20px;
        min-height:145px;
        margin-bottom:12px;
        box-sizing:border-box;
    ">
        <div style="
            color:#55594D;
            font-family:'DM Mono',monospace;
            font-size:10px;
            font-weight:500;
            letter-spacing:1.4px;
            text-transform:uppercase;
            margin-bottom:18px;
        ">{safe(label)}</div>
        <div style="
            color:#A9553E;
            font-family:'Instrument Serif',Georgia,serif;
            font-size:38px;
            line-height:1.1;
            overflow-wrap:anywhere;
        ">{safe(value)}</div>
        <div style="
            color:#626459;
            font-family:'DM Sans',sans-serif;
            font-size:12px;
            margin-top:10px;
            line-height:1.5;
        ">{safe(description)}</div>
    </div>
    """)


XXX
st.markdown("""
<style>
@import url(
'https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap'
);

:root {
    --paper: #FFFCF6;
    --ink: #3C4036;
    --muted: #74766B;
    --terra: #B96F58;
    --border: #DDD3C3;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 5% 12%,
            rgba(233,187,167,.30),
            transparent 34%
        ),
        radial-gradient(
            ellipse at 95% 25%,
            rgba(181,205,213,.35),
            transparent 32%
        ),
        linear-gradient(
            140deg,
            #F5EFE4,
            #EEE5D7,
            #F7F0E6
        );
    color: var(--ink);
}

.block-container {
    max-width: 1320px;
    padding: 1.5rem 2.2rem 4rem;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3, h4 {
    font-family: 'Instrument Serif', Georgia, serif !important;
    color: #3C4036 !important;
    font-weight: 400 !important;
    letter-spacing: -.035em;
}

p, label {
    color: #55594D;
}

header[data-testid="stHeader"] {
    background: rgba(245,239,228,.92);
}

#MainMenu, footer {
    visibility: hidden;
}

/* NAVIGATION */

.sonora-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 8px 0 18px;
    margin-bottom: 34px;
    border-bottom: 1px solid var(--border);
}

.sonora-logo {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 36px;
    letter-spacing: -2px;
    color: var(--ink);
}

.sonora-logo span {
    color: var(--terra);
}

.nav-note {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 1.3px;
    text-transform: uppercase;
}

.nav-badge {
    border: 1px solid #D7B6A7;
    border-radius: 30px;
    padding: 8px 12px;
    color: #874D3C;
    font-family: 'DM Mono', monospace;
    font-size: 9px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    min-height: 350px;
    padding: clamp(25px, 5vw, 65px);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 32px;
    background: linear-gradient(
        110deg,
        rgba(255,252,246,.98),
        rgba(255,252,246,.88) 55%,
        rgba(233,187,167,.48)
    );
}

.hero-art {
    position: absolute;
    right: 7%;
    top: 10%;
    width: 270px;
    height: 270px;
    border-radius: 48% 52% 61% 39% / 40% 45% 55% 60%;
    background:
        radial-gradient(circle at 35% 30%, #FFF9EF, transparent 23%),
        radial-gradient(circle at 35% 40%, #E9BBA7, transparent 48%),
        radial-gradient(circle at 68% 65%, #D0C1DD, transparent 50%),
        radial-gradient(circle at 50% 50%, #B5C1A9, transparent 72%);
    animation: drift 12s ease-in-out infinite;
}

.hero-note {
    position: absolute;
    right: 17%;
    top: 29%;
    z-index: 1;
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 75px;
    color: rgba(60,64,54,.7);
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 650px;
}

.eyebrow, .section-kicker {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    color: #A9553E;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: clamp(55px, 7vw, 94px);
    line-height: .92;
    letter-spacing: -3.5px;
    color: var(--ink);
    margin: 25px 0;
    animation: rise .8s ease both;
}

.hero-title em {
    color: var(--terra);
    font-weight: 400;
}

.hero-description {
    max-width: 440px;
    font-size: 14px;
    line-height: 1.9;
    color: #626459;
}

.handwritten {
    font-family: 'Instrument Serif', Georgia, serif;
    font-style: italic;
    font-size: 20px;
    color: #A9553E;
    margin-top: 20px;
}

@keyframes drift {
    0%, 100% { transform: translateY(0) rotate(0); }
    50% { transform: translateY(-10px) rotate(8deg); }
}

@keyframes rise {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

/* SECTIONS */

.section-kicker {
    margin: 36px 0 10px;
}

.section-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: clamp(30px, 4vw, 44px);
    letter-spacing: -1.5px;
    color: var(--ink);
    margin-bottom: 8px;
}

.section-copy {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.8;
    margin-bottom: 22px;
}

/* CARDS */

.paper-card {
    background: rgba(255,252,246,.95);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 22px;
    margin-bottom: 12px;
}

.card-label {
    color: #55594D;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin-bottom: 14px;
}

.card-caption {
    color: #626459;
    font-size: 12px;
    margin-top: 9px;
    line-height: 1.6;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background: #B96F58 !important;
    color: white !important;
    border: 1px solid #B96F58 !important;
    border-radius: 5px !important;
    min-height: 43px;
    font-size: 13px;
    transition: all .2s ease;
}

.stButton > button p,
.stDownloadButton > button p {
    color: white !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #985A46 !important;
    border-color: #985A46 !important;
    transform: translateY(-2px);
}

/* UPLOAD */

div[data-testid="stFileUploader"] {
    background: rgba(255,252,246,.8);
    border: 1px dashed #CDB7A8;
    border-radius: 7px;
    padding: 12px;
}

/* INPUTS */

.stTextArea textarea,
.stTextInput input {
    background: #FFFCF6 !important;
    color: #3C4036 !important;
    border-color: #DDD3C3 !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #FFFCF6;
    color: #3C4036;
}

[data-testid="stToggle"] label,
[data-testid="stRadio"] label {
    color: #3C4036 !important;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    color: #55594D;
    padding: 12px;
}

.stTabs [aria-selected="true"] {
    color: #A9553E !important;
    border-bottom: 2px solid #B96F58 !important;
}

/* LYRICS */

.lyric-line {
    padding: 14px 16px;
    margin: 6px 0;
    border-left: 2px solid #B96F58;
    border-radius: 3px;
    background: rgba(255,252,246,.88);
}

.lyric-time {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: #626459;
}

.lyric-chords {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    color: #A9553E;
    margin: 7px 0;
}

.lyric-text {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 23px;
    color: #3C4036;
    line-height: 1.5;
}

/* CHORD CARDS */

.chord-card {
    background: rgba(255,252,246,.95);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 17px;
    margin-bottom: 10px;
}

.chord-name {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 35px;
    color: #A9553E;
}

/* FOOTER */

.sonora-footer {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 14px;
    border-top: 1px solid var(--border);
    padding-top: 18px;
    margin-top: 45px;
    color: #626459;
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
    line-height: 1.8;
}

@media(max-width:800px) {
    .block-container {
        padding: 15px 15px 40px;
    }

    .nav-note {
        display: none;
    }

    .hero {
        min-height: 430px;
    }

    .hero-art {
        width: 165px;
        height: 165px;
        right: -5px;
        top: 62%;
        opacity: .65;
    }

    .hero-note {
        right: 12%;
        top: 67%;
        font-size: 48px;
    }
}

@media(prefers-reduced-motion:reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# PLOT HELPERS
# ============================================================

def style_plot(fig):

    fig.patch.set_facecolor(PAPER)

    for ax in fig.axes:
        ax.set_facecolor(PAPER)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(INK)

        for spine in ax.spines.values():
            spine.set_color(BORDER)

    return fig


def make_waveform(y, sr):

    step = max(1, int(np.ceil(len(y) / 6000)))

    signal = y[::step]
    times = np.arange(len(signal)) * step / sr

    fig, ax = plt.subplots(figsize=(12, 3))

    ax.fill_between(
        times,
        signal,
        0,
        color=PEACH,
        alpha=.7,
        linewidth=0,
    )

    ax.plot(
        times,
        signal,
        color=TERRA,
        linewidth=.7,
    )

    ax.axhline(0, color=BORDER, linewidth=.7)

    ax.set_xlim(0, max(len(y) / sr, .1))
    ax.set_xlabel("TIME / SECONDS", fontsize=8)
    ax.set_ylabel("AMPLITUDE", fontsize=8)

    style_plot(fig)
    fig.tight_layout()

    return fig


def make_spectrogram(y, sr):

    spec = librosa.stft(y, n_fft=2048, hop_length=512)

    db = librosa.amplitude_to_db(
        np.abs(spec),
        ref=np.max,
    )

    cmap = LinearSegmentedColormap.from_list(
        "sonora",
        [SAGE, BLUE, LAVENDER, PEACH, TERRA],
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    image = librosa.display.specshow(
        db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="log",
        cmap=cmap,
        ax=ax,
    )

    ax.set_title(
        "FREQUENCIES IN THE AFTERNOON",
        loc="left",
        fontsize=10,
    )

    style_plot(fig)

    colorbar = fig.colorbar(image, ax=ax, pad=.02)
    colorbar.ax.tick_params(colors=MUTED, labelsize=8)

    fig.tight_layout()

    return fig


def make_chroma(matrix, sr):

    cmap = LinearSegmentedColormap.from_list(
        "sonora_chroma",
        [PAPER, SAGE, BLUE, LAVENDER, PEACH, TERRA],
    )

    fig, ax = plt.subplots(figsize=(12, 3.5))

    librosa.display.specshow(
        matrix,
        sr=sr,
        x_axis="time",
        y_axis="chroma",
        cmap=cmap,
        ax=ax,
    )

    ax.set_title(
        "TWELVE NOTES, A THOUSAND LITTLE WORLDS",
        loc="left",
        fontsize=10,
    )

    style_plot(fig)
    fig.tight_layout()

    return fig


# ============================================================
# CACHED AUDIO ANALYSIS
# ============================================================

@st.cache_data(show_spinner=False, max_entries=3)
def cached_analysis(audio_bytes):

    y, sr = load_audio_from_bytes(
        audio_bytes,
        sr=22050,
    )

    results = analyze_audio(y, sr)

    return y, sr, results


# ============================================================
# LRC LYRICS PARSER
# ============================================================

def parse_lrc(content):

    entries = []

    pattern = re.compile(
        r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]"
    )

    for raw_line in content.splitlines():

        matches = list(pattern.finditer(raw_line))

        if not matches:
            continue

        text = pattern.sub("", raw_line).strip()

        for match in matches:

            minutes = int(match.group(1))
            seconds = int(match.group(2))
            fraction = match.group(3) or "0"

            decimal = int(fraction) / (10 ** len(fraction))

            entries.append({
                "time": minutes * 60 + seconds + decimal,
                "text": text,
            })

    return sorted(entries, key=lambda item: item["time"])


# ============================================================
# LYRICS RENDERER
# ============================================================

def render_lyrics(lyrics, chords):

    for index, line in enumerate(lyrics):

        timestamp = line.get("time")

        if timestamp is None:
            time_label = "UNTIMED"
            chord_names = []

        else:

            time_label = (
                f"{int(timestamp // 60):02d}:"
                f"{timestamp % 60:05.2f}"
            )

            next_time = (
                lyrics[index + 1]["time"]
                if index + 1 < len(lyrics)
                else float("inf")
            )

            chord_names = [
                chord["chord"]
                for chord in chords
                if (
                    chord["start"] < next_time
                    and chord["end"] > timestamp
                )
            ]

        chord_text = " · ".join(dict.fromkeys(chord_names))

        ui(f"""
        <div class="lyric-line">
            <div class="lyric-time">{safe(time_label)}</div>
            <div class="lyric-chords">{safe(chord_text or "—")}</div>
            <div class="lyric-text">{safe(line["text"])}</div>
        </div>
        """)


# ============================================================
# HEADER
# ============================================================

ui("""
<div class="sonora-nav">
    <div class="sonora-logo">sonora<span>.</span></div>
    <div class="nav-note">A LISTENING ROOM FOR CURIOUS PEOPLE</div>
    <div class="nav-badge">LISTEN · LEARN · PLAY</div>
</div>
""")


# ============================================================
# HERO
# ============================================================

ui("""
<div class="hero">
    <div class="hero-art"></div>
    <div class="hero-note">♫</div>
    <div class="hero-content">
        <div class="eyebrow">A LITTLE SCIENCE · A LOT OF FEELING</div>
        <div class="hero-title">
            Hear it.<br>
            <em>Feel around.</em><br>
            Play it back.
        </div>
        <div class="hero-description">
            Every song hides a tiny universe.
            Explore its rhythm, harmony and frequencies,
            then turn what you hear into something you can play.
        </div>
        <div class="handwritten">
            for long afternoons & songs on repeat ♫
        </div>
    </div>
</div>
""")


# ============================================================
# SETTINGS
# ============================================================

ui("""
<div class="section-kicker">00 / YOUR LISTENING ROOM</div>
<div class="section-title">Choose your little universe.</div>
<div class="section-copy">
Keep the experience simple, or open up the technical details.
</div>
""")

c1, c2, c3, c4 = st.columns(4)

with c1:
    show_visuals = st.toggle("Visual studies", value=True)

with c2:
    show_rhythm = st.toggle("Rhythm", value=True)

with c3:
    show_songbook = st.toggle("Lyrics + chords", value=True)

with c4:
    show_technical = st.toggle("Technical details", value=False)

st.divider()


# ============================================================
# UPLOAD
# ============================================================

ui("""
<div class="section-kicker">01 / BRING A SONG</div>
<div class="section-title">What have you been listening to?</div>
<div class="section-copy">
Upload a track to explore its estimated musical structure.
</div>
""")

upload_col, note_col = st.columns([1.2, 1], gap="large")

with upload_col:

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
    )

with note_col:

    ui("""
    <div class="paper-card" style="background:#E4E9DE">
        <div class="card-label">A NOTE FROM SONORA</div>
        <div style="
            font-family:'Instrument Serif',Georgia,serif;
            font-size:30px;
            color:#3C4036;
            line-height:1.1;
        ">
            The same song<br>can be a different place.
        </div>
        <div class="card-caption">
            LISTEN → NOTICE → WONDER → REPEAT
        </div>
    </div>
    """)


# ============================================================
# SESSION STATE
# ============================================================

if "sonora_data" not in st.session_state:
    st.session_state.sonora_data = None

if "sonora_hash" not in st.session_state:
    st.session_state.sonora_hash = None

if "sonora_lyrics" not in st.session_state:
    st.session_state.sonora_lyrics = []

if "sonora_lyrics_hash" not in st.session_state:
    st.session_state.sonora_lyrics_hash = None


# ============================================================
# EMPTY STATE
# ============================================================

if uploaded_file is None:

    ui("""
    <div class="paper-card">
        <div class="card-label">THE LISTENING ROOM IS READY</div>
        <div style="
            font-family:'Instrument Serif',Georgia,serif;
            font-size:28px;
            color:#3C4036;
        ">
            Waiting for a song to arrive.
        </div>
        <div class="card-caption">
            Your waveform, harmony and songbook will appear here.
        </div>
    </div>
    <div class="sonora-footer">
        <span>SONORA · AN EXPERIMENT IN LISTENING</span>
        <span>MADE OF FREQUENCIES & FEELINGS ♡</span>
    </div>
    """)

    st.stop()


# ============================================================
# AUDIO STATE
# ============================================================

audio_bytes = uploaded_file.getvalue()

audio_hash = hashlib.sha256(audio_bytes).hexdigest()

if st.session_state.sonora_hash != audio_hash:

    st.session_state.sonora_data = None
    st.session_state.sonora_hash = audio_hash
    st.session_state.sonora_lyrics = []
    st.session_state.sonora_lyrics_hash = None

ui(f"""
<div class="paper-card" style="background:#F4E0D5">
    <div class="card-label">NOW IN THE LISTENING ROOM</div>
    <div style="
        font-family:'Instrument Serif',Georgia,serif;
        font-size:27px;
        color:#3C4036;
        overflow-wrap:anywhere;
    ">
        ♫ {safe(uploaded_file.name)}
    </div>
    <div class="card-caption">
        {len(audio_bytes) / (1024 * 1024):.2f} MB · AUDIO READY
    </div>
</div>
""")

st.audio(audio_bytes)


# ============================================================
# ANALYZE
# ============================================================

if st.button(
    "Open the song up ↗",
    use_container_width=True,
    type="primary",
):

    try:

        with st.spinner("Listening closely…"):

            y, sr, results = cached_analysis(audio_bytes)

        st.session_state.sonora_data = {
            "waveform": y,
            "sr": sr,
            "results": results,
        }

        st.success("Your track is ready to explore.")

    except Exception as exc:

        st.error("Sonora couldn't analyze this track.")

        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")

        st.stop()


# ============================================================
# ANALYSIS RESULTS
# ============================================================

data = st.session_state.sonora_data

if data is None:
    st.info("Press **Open the song up** to begin.")
    st.stop()

y = data["waveform"]
sr = data["sr"]
results = data["results"]

info = results["audio_info"]
tempo = results["tempo"]
key = results["key"]
chroma = results["chroma"]
chords = results["chords"]


# ============================================================
# FIRST IMPRESSIONS
# ============================================================

ui("""
<div class="section-kicker">02 / FIRST IMPRESSIONS</div>
<div class="section-title">A few things the song is telling us.</div>
<div class="section-copy">
Musical estimates, not absolute ground truth.
</div>
""")

key_name = (
    f'{key["key"]} {key["mode"]}'
    if key.get("key") != "Unknown"
    else "Unknown"
)

metrics = [
    ("THE PULSE", f'{tempo["bpm"]:.1f}', "Estimated beats per minute", "peach"),
    ("THE KEY", key_name, "Estimated musical key", "sage"),
    ("THE LENGTH", info["duration_formatted"], "Minutes : seconds", "blue"),
    ("THE CHORDS", len(chords), "Detected chord segments", "lavender"),
]

cols = st.columns(4, gap="small")

for col, (label, value, description, tint) in zip(cols, metrics):

    with col:
        metric_card(label, value, description, tint)


# ============================================================
# INSTRUMENT STUDIO
# ============================================================

ui("""
<div class="section-kicker">03 / INSTRUMENT STUDIO</div>
<div class="section-title">Turn the song into something you can play.</div>
<div class="section-copy">
Explore estimated chord changes and their timestamps.
</div>
""")

instrument = st.radio(
    "Choose your instrument",
    ["Guitar", "Piano"],
    horizontal=True,
)

transpose = st.slider(
    "Transpose displayed chord names",
    min_value=-11,
    max_value=11,
    value=0,
)


NOTE_NAMES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
]

NOTE_ALIASES = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
}


def transpose_chord_name(name, semitones):

    match = re.match(r"^([A-G])([#b]?)(.*)$", str(name).strip())

    if not match:
        return str(name)

    root = match.group(1) + match.group(2)
    suffix = match.group(3)

    root = NOTE_ALIASES.get(root, root)

    if root not in NOTE_NAMES:
        return str(name)

    index = NOTE_NAMES.index(root)

    return NOTE_NAMES[(index + semitones) % 12] + suffix


chord_rows = []

for chord in chords:

    chord_rows.append({
        "Chord": transpose_chord_name(chord["chord"], transpose),
        "Start (s)": round(float(chord["start"]), 2),
        "End (s)": round(float(chord["end"]), 2),
        "Similarity": round(float(chord.get("confidence", 0)), 3),
    })

chord_df = pd.DataFrame(chord_rows)

if chord_df.empty:

    st.warning("No chord segments were detected.")

else:

    unique_chords = list(dict.fromkeys(chord_df["Chord"].tolist()))

    st.markdown("##### Chord progression")

    cols = st.columns(min(4, len(unique_chords)))

    for i, chord_name in enumerate(unique_chords):

        with cols[i % len(cols)]:

            ui(f"""
            <div class="chord-card">
                <div class="card-label">CHORD {i + 1}</div>
                <div class="chord-name">{safe(chord_name)}</div>
            </div>
            """)

    selected_chord = st.selectbox(
        "Inspect a chord",
        unique_chords,
    )

    st.markdown(f"### {safe(selected_chord)}")

    if instrument == "Guitar":

        st.caption("Standard tuning: E · A · D · G · B · E")

        st.info(
            "Chord fingering diagrams are not generated by this version. "
            "The chord name is an estimate; the appropriate guitar voicing "
            "depends on the chord quality and arrangement."
        )

    else:

        root_match = re.match(r"^([A-G][#b]?)", selected_chord)

        if root_match:

            root = NOTE_ALIASES.get(root_match.group(1), root_match.group(1))

            if root in NOTE_NAMES:

                root_index = NOTE_NAMES.index(root)

                st.write("**Root note:**", root)

                st.write(
                    "**Chromatic scale:**",
                    " · ".join(
                        NOTE_NAMES[(root_index + i) % 12]
                        for i in range(12)
                    ),
                )

        st.info(
            "This identifies the root and chromatic scale. "
            "It is not a complete piano chord voicing."
        )

    st.markdown("##### Chord timeline")

    st.dataframe(
        chord_df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download chord progression ↓",
        data=chord_df.to_csv(index=False).encode("utf-8"),
        file_name="sonora_chords.csv",
        mime="text/csv",
    )


# ============================================================
# SONGBOOK
# ============================================================

if show_songbook:

    ui("""
    <div class="section-kicker">04 / THE SONGBOOK</div>
    <div class="section-title">Lyrics, with the harmony underneath.</div>
    <div class="section-copy">
Paste lyrics or upload timestamped LRC lyrics.
    </div>
    """)

    paste_tab, upload_tab = st.tabs(["Paste lyrics", "Upload .lrc"])

    with paste_tab:

        pasted = st.text_area(
            "Lyrics",
            placeholder="One lyric line at a time…",
            height=200,
        )

        if st.button("Build my songbook"):

            st.session_state.sonora_lyrics = [
                {"time": None, "text": line.strip()}
                for line in pasted.splitlines()
                if line.strip()
            ]

            st.session_state.sonora_lyrics_hash = audio_hash

            st.success("Lyrics added.")

    with upload_tab:

        lrc_file = st.file_uploader(
            "Upload timestamped lyrics",
            type=["lrc"],
            key="lrc_upload",
        )

        if lrc_file is not None:

            try:

                content = lrc_file.getvalue().decode("utf-8-sig")
                parsed = parse_lrc(content)

                if parsed:

                    st.write(f"{len(parsed)} timestamped lines found.")

                    if st.button("Use these lyrics"):

                        st.session_state.sonora_lyrics = parsed
                        st.session_state.sonora_lyrics_hash = audio_hash

                        st.success("Lyrics loaded.")

                else:

                    st.warning(
                        "No timestamps found. Expected format: [00:12.50]"
                    )

            except UnicodeDecodeError:

                st.error("The LRC file could not be decoded as UTF-8.")

    lyrics = st.session_state.sonora_lyrics

    if st.session_state.sonora_lyrics_hash != audio_hash:
        lyrics = []

    if lyrics:

        render_lyrics(lyrics, chords)

        lyrics_df = pd.DataFrame([
            {
                "Time": line.get("time"),
                "Lyrics": line["text"],
            }
            for line in lyrics
        ])

        st.download_button(
            "Download lyrics ↓",
            data=lyrics_df.to_csv(index=False).encode("utf-8"),
            file_name="sonora_lyrics.csv",
            mime="text/csv",
        )

    else:

        st.info("Add lyrics or upload an LRC file to begin.")


# ============================================================
# VISUAL STUDIES
# ============================================================

if show_visuals:

    ui("""
    <div class="section-kicker">05 / VISUAL STUDIES</div>
    <div class="section-title">Sound, seen from another angle.</div>
    <div class="section-copy">
Waveform, frequency spectrum and pitch-class structure.
    </div>
    """)

    wave_tab, spec_tab, chroma_tab = st.tabs([
        "〰 Waveform",
        "☼ Spectrogram",
        "▦ Chroma",
    ])

    with wave_tab:

        fig = make_waveform(y, sr)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    with spec_tab:

        fig = make_spectrogram(y, sr)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    with chroma_tab:

        fig = make_chroma(chroma["chroma_matrix"], sr)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        pitch_df = pd.DataFrame({
            "Pitch class": chroma["pitch_classes"],
            "Average energy": chroma["average_chroma"],
        }).sort_values("Average energy", ascending=False)

        st.markdown("##### Notes with the highest average energy")

        st.bar_chart(
            pitch_df.set_index("Pitch class"),
            y="Average energy",
        )


# ============================================================
# RHYTHM
# ============================================================

if show_rhythm:

    ui("""
    <div class="section-kicker">06 / RHYTHM NOTES</div>
    <div class="section-title">Find the pulse.</div>
    <div class="section-copy">
Explore the estimated tempo and detected beat positions.
    </div>
    """)

    left, right = st.columns([1, 2])

    with left:

        metric_card(
            "BEATS PER MINUTE",
            f'{tempo["bpm"]:.1f}',
            "Estimated tempo",
            "sage",
        )

    with right:

        beat_times = tempo.get("beat_times", [])

        if len(beat_times):

            beat_df = pd.DataFrame({
                "Beat": np.arange(1, len(beat_times) + 1),
                "Time (seconds)": beat_times,
            })

            st.dataframe(
                beat_df,
                use_container_width=True,
                hide_index=True,
                height=250,
            )

            st.download_button(
                "Download beat map ↓",
                data=beat_df.to_csv(index=False).encode("utf-8"),
                file_name="sonora_beats.csv",
                mime="text/csv",
            )

        else:

            st.info("No reliable beat positions were detected.")


# ============================================================
# TECHNICAL DETAILS
# ============================================================

if show_technical:

    ui("""
    <div class="section-kicker">07 / UNDER THE HOOD</div>
    <div class="section-title">A little nerd corner.</div>
    <div class="section-copy">
The measurements behind this listening session.
    </div>
    """)

    technical = [
        ("SAMPLE COUNT", f'{info["sample_count"]:,}', "Decoded samples", "paper"),
        ("PEAK AMPLITUDE", f'{info["peak_amplitude"]:.4f}', "Highest absolute sample", "peach"),
        ("RMS AMPLITUDE", f'{info["rms_amplitude"]:.4f}', "Root mean square amplitude", "sage"),
        ("SAMPLE RATE", f'{sr:,} Hz', "Samples per second", "blue"),
    ]

    cols = st.columns(4)

    for col, (label, value, description, tint) in zip(cols, technical):

        with col:
            metric_card(label, value, description, tint)

    st.caption(
        "Audio is analyzed in mono. Estimates may be less reliable for "
        "complex mixes, percussion-heavy tracks or ambiguous harmony."
    )


# ============================================================
# EXPORT SESSION
# ============================================================

ui("""
<div class="section-kicker">08 / KEEP A LITTLE RECORD</div>
<div class="section-title">Take your session with you.</div>
<div class="section-copy">
Download the current analysis summary.
</div>
""")

summary = {
    "filename": uploaded_file.name,
    "duration_seconds": info["duration_seconds"],
    "duration": info["duration_formatted"],
    "sample_rate": sr,
    "estimated_bpm": tempo["bpm"],
    "estimated_key": key["key"],
    "estimated_mode": key["mode"],
    "chord_segments": len(chords),
    "peak_amplitude": info["peak_amplitude"],
    "rms_amplitude": info["rms_amplitude"],
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Property", "Value"],
)

st.download_button(
    "Export my Sonora session ↓",
    data=summary_df.to_csv(index=False).encode("utf-8"),
    file_name="sonora_session.csv",
    mime="text/csv",
    use_container_width=True,
)


# ============================================================
# FOOTER
# ============================================================

ui("""
<div class="sonora-footer">
    <span>SONORA · AN EXPERIMENT IN LISTENING</span>
    <span>FOR LONG AFTERNOONS & SONGS ON REPEAT ♡</span>
    <span>MADE OF FREQUENCIES AND FEELINGS</span>
</div>
""")
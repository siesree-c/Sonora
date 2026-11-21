"""
SONORA — AUDIO ANALYSIS ENGINE
--------------------------------
Core functionality:
    1. Audio loading and preprocessing
    2. Audio metadata extraction
    3. Tempo and beat detection
    4. Musical key estimation
    5. Chroma analysis
    6. Major/minor chord estimation
    7. Guitar chord references
    8. Piano chord voicings
    9. Lyrics and chord alignment

Compatible with the current Sonora Streamlit app.
"""

from __future__ import annotations

import io
import math
from typing import Any

import librosa
import numpy as np


# ============================================================
# CONSTANTS
# ============================================================

SAMPLE_RATE = 22050

PITCH_CLASSES = [
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
]

PITCH_CLASS_INDEX = {
    name: index
    for index, name in enumerate(PITCH_CLASSES)
}


# ============================================================
# GUITAR CHORD REFERENCE
# ============================================================

# String order:
# Low E, A, D, G, B, high E
#
# x = muted string
# 0 = open string

GUITAR_CHORDS = {
    "C": {
        "frets": ["x", "3", "2", "0", "1", "0"],
        "fingers": [None, 3, 2, None, 1, None],
        "difficulty": "Beginner",
    },

    "Cm": {
        "frets": ["x", "3", "5", "5", "4", "3"],
        "fingers": [None, 1, 3, 4, 2, 1],
        "difficulty": "Intermediate",
    },

    "C#": {
        "frets": ["x", "4", "6", "6", "6", "4"],
        "fingers": [None, 1, 3, 3, 3, 1],
        "difficulty": "Intermediate",
    },

    "C#m": {
        "frets": ["x", "4", "6", "6", "5", "4"],
        "fingers": [None, 1, 3, 4, 2, 1],
        "difficulty": "Intermediate",
    },

    "D": {
        "frets": ["x", "x", "0", "2", "3", "2"],
        "fingers": [None, None, None, 1, 3, 2],
        "difficulty": "Beginner",
    },

    "Dm": {
        "frets": ["x", "x", "0", "2", "3", "1"],
        "fingers": [None, None, None, 2, 3, 1],
        "difficulty": "Beginner",
    },

    "D#": {
        "frets": ["x", "6", "8", "8", "8", "6"],
        "fingers": [None, 1, 3, 3, 3, 1],
        "difficulty": "Intermediate",
    },

    "D#m": {
        "frets": ["x", "6", "8", "8", "7", "6"],
        "fingers": [None, 1, 3, 4, 2, 1],
        "difficulty": "Intermediate",
    },

    "E": {
        "frets": ["0", "2", "2", "1", "0", "0"],
        "fingers": [None, 2, 3, 1, None, None],
        "difficulty": "Beginner",
    },

    "Em": {
        "frets": ["0", "2", "2", "0", "0", "0"],
        "fingers": [None, 2, 3, None, None, None],
        "difficulty": "Beginner",
    },

    "F": {
        "frets": ["1", "3", "3", "2", "1", "1"],
        "fingers": [1, 3, 4, 2, 1, 1],
        "difficulty": "Intermediate",
    },

    "Fm": {
        "frets": ["1", "3", "3", "1", "1", "1"],
        "fingers": [1, 3, 4, 1, 1, 1],
        "difficulty": "Intermediate",
    },

    "F#": {
        "frets": ["2", "4", "4", "3", "2", "2"],
        "fingers": [1, 3, 4, 2, 1, 1],
        "difficulty": "Intermediate",
    },

    "F#m": {
        "frets": ["2", "4", "4", "2", "2", "2"],
        "fingers": [1, 3, 4, 1, 1, 1],
        "difficulty": "Intermediate",
    },

    "G": {
        "frets": ["3", "2", "0", "0", "0", "3"],
        "fingers": [3, 2, None, None, None, 4],
        "difficulty": "Beginner",
    },

    "Gm": {
        "frets": ["3", "5", "5", "3", "3", "3"],
        "fingers": [1, 3, 4, 1, 1, 1],
        "difficulty": "Intermediate",
    },

    "G#": {
        "frets": ["4", "6", "6", "5", "4", "4"],
        "fingers": [1, 3, 4, 2, 1, 1],
        "difficulty": "Intermediate",
    },

    "G#m": {
        "frets": ["4", "6", "6", "4", "4", "4"],
        "fingers": [1, 3, 4, 1, 1, 1],
        "difficulty": "Intermediate",
    },

    "A": {
        "frets": ["x", "0", "2", "2", "2", "0"],
        "fingers": [None, None, 1, 2, 3, None],
        "difficulty": "Beginner",
    },

    "Am": {
        "frets": ["x", "0", "2", "2", "1", "0"],
        "fingers": [None, None, 2, 3, 1, None],
        "difficulty": "Beginner",
    },

    "A#": {
        "frets": ["x", "1", "3", "3", "3", "1"],
        "fingers": [None, 1, 3, 3, 3, 1],
        "difficulty": "Intermediate",
    },

    "A#m": {
        "frets": ["x", "1", "3", "3", "2", "1"],
        "fingers": [None, 1, 3, 4, 2, 1],
        "difficulty": "Intermediate",
    },

    "B": {
        "frets": ["x", "2", "4", "4", "4", "2"],
        "fingers": [None, 1, 3, 3, 3, 1],
        "difficulty": "Intermediate",
    },

    "Bm": {
        "frets": ["x", "2", "4", "4", "3", "2"],
        "fingers": [None, 1, 3, 4, 2, 1],
        "difficulty": "Intermediate",
    },
}


# ============================================================
# PIANO CHORD REFERENCE
# ============================================================

PIANO_INTERVALS = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "diminished": [0, 3, 6],
    "augmented": [0, 4, 8],
}

# Simple chord voicings in semitones relative to the root.
# These are playable examples, not transcriptions of a recording.

PIANO_VOICINGS = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "major_7": [0, 4, 7, 11],
    "minor_7": [0, 3, 7, 10],
    "dominant_7": [0, 4, 7, 10],
}


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio_from_bytes(
    audio_bytes: bytes,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """
    Decode an uploaded audio file into mono floating-point audio.

    Parameters
    ----------
    audio_bytes:
        Raw bytes from Streamlit's UploadedFile.
    sr:
        Target sampling rate.

    Returns
    -------
    y:
        Mono audio waveform.
    sr:
        Actual sampling rate.

    Notes
    -----
    librosa relies on an available audio decoder for formats such
    as MP3, M4A and some FLAC/OGG files.
    """

    if not audio_bytes:
        raise ValueError("The uploaded audio file is empty.")

    if sr <= 0:
        raise ValueError("The sample rate must be positive.")

    try:
        audio_buffer = io.BytesIO(audio_bytes)

        y, actual_sr = librosa.load(
            audio_buffer,
            sr=sr,
            mono=True,
        )

    except Exception as exc:
        raise ValueError(
            "Could not decode the audio. "
            "Try a WAV file or install a compatible audio decoder."
        ) from exc

    y = np.asarray(y, dtype=np.float32)

    if y.size == 0:
        raise ValueError(
            "No audio samples were found in the uploaded file."
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "The decoded audio contains invalid numerical values."
        )

    return y, int(actual_sr)


# ============================================================
# AUDIO VALIDATION
# ============================================================

def validate_audio(
    y: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, int]:
    """Validate and normalize the waveform representation."""

    y = np.asarray(y, dtype=np.float32)

    if y.ndim != 1:
        raise ValueError(
            "Expected a mono, one-dimensional audio waveform."
        )

    if y.size == 0:
        raise ValueError("The audio waveform is empty.")

    if sr <= 0:
        raise ValueError("Invalid sampling rate.")

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "The waveform contains invalid numerical values."
        )

    return y, int(sr)


# ============================================================
# AUDIO INFORMATION
# ============================================================

def extract_audio_info(
    y: np.ndarray,
    sr: int,
) -> dict[str, Any]:
    """Extract basic metadata from a mono waveform."""

    duration_seconds = len(y) / sr

    duration_seconds = float(duration_seconds)

    total_seconds = int(duration_seconds)

    minutes = total_seconds // 60
    seconds = total_seconds % 60

    peak_amplitude = float(
        np.max(np.abs(y))
    )

    rms_amplitude = float(
        np.sqrt(np.mean(np.square(y)))
    )

    return {
        "duration_seconds": duration_seconds,

        "duration_formatted": (
            f"{minutes:02d}:{seconds:02d}"
        ),

        "sample_count": int(len(y)),

        "sample_rate": int(sr),

        "peak_amplitude": peak_amplitude,

        "rms_amplitude": rms_amplitude,

        # Audio is decoded to mono before analysis.
        "channels_analyzed": 1,
    }


# ============================================================
# TEMPO AND BEAT DETECTION
# ============================================================

def analyze_tempo(
    y: np.ndarray,
    sr: int,
) -> dict[str, Any]:
    """
    Estimate tempo and beat positions.

    Tempo estimates can be ambiguous: for example, a track at
    70 BPM may sometimes be estimated near 140 BPM.
    """

    duration = len(y) / sr

    if duration < 0.25:
        return {
            "bpm": 0.0,
            "beat_times": [],
            "beat_count": 0,
        }

    try:
        onset_env = librosa.onset.onset_strength(
            y=y,
            sr=sr,
        )

        tempo_values = librosa.feature.tempo(
            onset_envelope=onset_env,
            sr=sr,
        )

        bpm = float(
            np.asarray(tempo_values).reshape(-1)[0]
        )

        beat_frames = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            onset_envelope=onset_env,
            backtrack=False,
        )

        beat_times = librosa.frames_to_time(
            beat_frames,
            sr=sr,
        )

        beat_times = np.asarray(
            beat_times,
            dtype=float,
        )

        beat_times = beat_times[
            (beat_times >= 0)
            & (beat_times < duration)
        ]

        return {
            "bpm": round(max(bpm, 0.0), 2),
            "beat_times": beat_times.tolist(),
            "beat_count": int(len(beat_times)),
        }

    except Exception:
        return {
            "bpm": 0.0,
            "beat_times": [],
            "beat_count": 0,
        }


# ============================================================
# CHROMA ANALYSIS
# ============================================================

def analyze_chroma(
    y: np.ndarray,
    sr: int,
) -> dict[str, Any]:
    """
    Calculate chroma features.

    Chroma groups spectral energy into twelve pitch classes,
    regardless of octave.
    """

    if len(y) < 2048:
        y_for_analysis = librosa.util.fix_length(
            y,
            size=2048,
        )
    else:
        y_for_analysis = y

    chroma_matrix = librosa.feature.chroma_stft(
        y=y_for_analysis,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        tuning=None,
    )

    chroma_matrix = np.nan_to_num(
        chroma_matrix,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    average_chroma = np.mean(
        chroma_matrix,
        axis=1,
    )

    return {
        "chroma_matrix": chroma_matrix,

        "pitch_classes": PITCH_CLASSES.copy(),

        "average_chroma": average_chroma.tolist(),
    }


# ============================================================
# MUSICAL KEY ESTIMATION
# ============================================================

# Krumhansl-style tonal profiles.
# These are statistical templates, not definitive key labels.

MAJOR_PROFILE = np.array([
    6.35,
    2.23,
    3.48,
    2.33,
    4.38,
    4.09,
    2.52,
    5.19,
    2.39,
    3.66,
    2.29,
    2.88,
], dtype=float)

MINOR_PROFILE = np.array([
    6.33,
    2.68,
    3.52,
    5.38,
    2.60,
    3.53,
    2.54,
    4.75,
    3.98,
    2.69,
    3.34,
    3.17,
], dtype=float)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Safely calculate Pearson correlation."""

    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0

    result = np.corrcoef(a, b)[0, 1]

    if not np.isfinite(result):
        return 0.0

    return float(result)


def analyze_key(
    chroma_matrix: np.ndarray,
) -> dict[str, Any]:
    """
    Estimate musical key using correlations with major/minor
    pitch-class profiles.
    """

    chroma_matrix = np.asarray(
        chroma_matrix,
        dtype=float,
    )

    if chroma_matrix.ndim != 2 or chroma_matrix.size == 0:
        return {
            "key": "Unknown",
            "mode": "Unknown",
            "correlation": 0.0,
        }

    profile = np.mean(
        chroma_matrix,
        axis=1,
    )

    if np.max(profile) < 1e-10:
        return {
            "key": "Unknown",
            "mode": "Unknown",
            "correlation": 0.0,
        }

    candidates = []

    for tonic in range(12):
        major_template = np.roll(
            MAJOR_PROFILE,
            tonic,
        )

        minor_template = np.roll(
            MINOR_PROFILE,
            tonic,
        )

        candidates.append({
            "key": PITCH_CLASSES[tonic],
            "mode": "major",
            "correlation": _correlation(
                profile,
                major_template,
            ),
        })

        candidates.append({
            "key": PITCH_CLASSES[tonic],
            "mode": "minor",
            "correlation": _correlation(
                profile,
                minor_template,
            ),
        })

    best = max(
        candidates,
        key=lambda item: item["correlation"],
    )

    return {
        "key": best["key"],
        "mode": best["mode"],
        "correlation": round(
            best["correlation"],
            4,
        ),
    }


# ============================================================
# CHORD TEMPLATES
# ============================================================

CHORD_INTERVALS = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
}


def build_chord_templates() -> tuple[list[str], np.ndarray]:
    """
    Construct twelve major and twelve minor chord templates.

    Returns
    -------
    labels:
        Chord names.
    templates:
        Array of shape (24, 12).
    """

    labels = []
    templates = []

    for root in range(12):
        for mode, intervals in CHORD_INTERVALS.items():

            template = np.zeros(
                12,
                dtype=float,
            )

            for interval in intervals:
                pitch = (root + interval) % 12
                template[pitch] = 1.0

            # Mildly reward the root without eliminating the
            # importance of the third and fifth.
            template[root] = 1.25

            labels.append(
                PITCH_CLASSES[root]
                + ("m" if mode == "minor" else "")
            )

            templates.append(template)

    return (
        labels,
        np.asarray(
            templates,
            dtype=float,
        ),
    )


CHORD_LABELS, CHORD_TEMPLATES = build_chord_templates()


# ============================================================
# CHORD DETECTION
# ============================================================

def analyze_chords(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    min_duration: float = 0.45,
) -> list[dict[str, Any]]:
    """
    Estimate chord labels over time using chroma-template matching.

    Each segment contains:
        chord
        start
        end
        confidence

    Confidence is a template similarity score, NOT a calibrated
    probability that the chord label is correct.
    """

    duration = len(y) / sr

    if duration < 0.25:
        return []

    if len(y) < 2048:
        y = librosa.util.fix_length(
            y,
            size=2048,
        )

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr,
        n_fft=2048,
        hop_length=hop_length,
    )

    if chroma.size == 0:
        return []

    # Normalize each time frame so chord comparison focuses on
    # relative pitch-class energy.
    frame_norms = np.linalg.norm(
        chroma,
        axis=0,
        keepdims=True,
    )

    normalized_chroma = chroma / np.maximum(
        frame_norms,
        1e-10,
    )

    template_norms = np.linalg.norm(
        CHORD_TEMPLATES,
        axis=1,
        keepdims=True,
    )

    normalized_templates = (
        CHORD_TEMPLATES
        / np.maximum(template_norms, 1e-10)
    )

    # Similarity for every chord at every time frame.
    similarities = (
        normalized_templates
        @ normalized_chroma
    )

    best_indices = np.argmax(
        similarities,
        axis=0,
    )

    best_scores = similarities[
        best_indices,
        np.arange(similarities.shape[1]),
    ]

    labels = np.asarray(CHORD_LABELS)

    frame_labels = labels[best_indices]

    # Suppress very weak frames rather than confidently assigning
    # a chord to near-silent material.
    energy = np.mean(
        chroma,
        axis=0,
    )

    silence_threshold = max(
        float(np.percentile(energy, 20)) * 0.35,
        1e-8,
    )

    frame_labels = frame_labels.copy()

    frame_labels[energy < silence_threshold] = "N"

    # A small median filter reduces isolated one-frame changes.
    if len(frame_labels) >= 5:
        from scipy.ndimage import median_filter

        # Filter numerical label IDs rather than string labels.
        numeric_labels = np.where(
            frame_labels == "N",
            -1,
            best_indices,
        )

        filtered = median_filter(
            numeric_labels,
            size=5,
            mode="nearest",
        )

        for i, value in enumerate(filtered):
            if value < 0:
                frame_labels[i] = "N"
            else:
                frame_labels[i] = labels[int(value)]

    frame_duration = hop_length / sr

    # Convert frame labels into consecutive time segments.
    segments = []

    current_label = frame_labels[0]
    segment_start = 0

    for frame in range(1, len(frame_labels) + 1):

        label_changed = (
            frame == len(frame_labels)
            or frame_labels[frame] != current_label
        )

        if not label_changed:
            continue

        start_time = segment_start * frame_duration

        end_time = min(
            frame * frame_duration,
            duration,
        )

        segment_length = end_time - start_time

        if (
            current_label != "N"
            and segment_length >= min_duration
        ):

            frame_slice = slice(
                segment_start,
                frame,
            )

            confidence = float(
                np.mean(
                    best_scores[frame_slice]
                )
            )

            segments.append({
                "chord": str(current_label),
                "start": round(
                    max(start_time, 0.0),
                    3,
                ),
                "end": round(
                    max(end_time, start_time),
                    3,
                ),
                "confidence": round(
                    confidence,
                    4,
                ),
            })

        if frame < len(frame_labels):
            current_label = frame_labels[frame]
            segment_start = frame

    return segments


# ============================================================
# GUITAR CHORD LOOKUP
# ============================================================

def get_guitar_chord(
    chord_name: str,
) -> dict[str, Any] | None:
    """
    Return a reference guitar shape for a chord.

    This returns a playable reference shape, not necessarily the
    fingering used in the original recording.
    """

    normalized = (
        str(chord_name)
        .replace("♯", "#")
        .strip()
    )

    return GUITAR_CHORDS.get(
        normalized
    )


# ============================================================
# PIANO CHORD LOOKUP
# ============================================================

def get_piano_chord(
    chord_name: str,
    octave: int = 4,
    voicing: str = "triad",
) -> dict[str, Any]:
    """
    Return piano chord notes.

    octave uses the common MIDI convention where C4 is MIDI 60.

    voicing options:
        triad
        major_7
        minor_7
        dominant_7
    """

    chord_name = (
        str(chord_name)
        .replace("♯", "#")
        .strip()
    )

    is_minor = chord_name.endswith("m")

    root_name = (
        chord_name[:-1]
        if is_minor
        else chord_name
    )

    if root_name not in PITCH_CLASS_INDEX:
        raise ValueError(
            f"Unknown chord: {chord_name}"
        )

    root = PITCH_CLASS_INDEX[root_name]

    if voicing == "triad":
        intervals = (
            PIANO_INTERVALS["minor"]
            if is_minor
            else PIANO_INTERVALS["major"]
        )
    elif voicing == "major_7":
        intervals = PIANO_VOICINGS["major_7"]
    elif voicing == "minor_7":
        intervals = PIANO_VOICINGS["minor_7"]
    elif voicing == "dominant_7":
        intervals = PIANO_VOICINGS["dominant_7"]
    else:
        raise ValueError(
            f"Unsupported piano voicing: {voicing}"
        )

    midi_notes = [
        (octave + 1) * 12 + root + interval
        for interval in intervals
    ]

    note_names = [
        PITCH_CLASSES[midi_note % 12]
        for midi_note in midi_notes
    ]

    return {
        "chord": chord_name,
        "voicing": voicing,
        "notes": note_names,
        "midi_notes": midi_notes,
        "octave": octave,
    }


# ============================================================
# CHORD TRANSPOSITION
# ============================================================

def transpose_chord(
    chord_name: str,
    semitones: int,
) -> str:
    """
    Transpose a major/minor chord by a number of semitones.

    Uses sharps for the output spelling.
    """

    chord_name = (
        str(chord_name)
        .replace("♯", "#")
        .strip()
    )

    is_minor = chord_name.endswith("m")

    root_name = (
        chord_name[:-1]
        if is_minor
        else chord_name
    )

    if root_name not in PITCH_CLASS_INDEX:
        raise ValueError(
            f"Unknown chord: {chord_name}"
        )

    root_index = PITCH_CLASS_INDEX[root_name]

    new_index = (
        root_index + int(semitones)
    ) % 12

    return (
        PITCH_CLASSES[new_index]
        + ("m" if is_minor else "")
    )


# ============================================================
# LYRICS + CHORD ALIGNMENT
# ============================================================

def align_lyrics_with_chords(
    lyrics: str,
    chords: list[dict[str, Any]],
    line_duration: float | None = None,
) -> list[dict[str, Any]]:
    """
    Associate lyric lines with chord estimates.

    IMPORTANT:
    Without lyric timestamps, this function cannot know exactly
    when each line is sung.

    If line_duration is provided, it creates approximate line
    timestamps starting at zero.

    If line_duration is omitted, the lines are returned without
    invented timestamps, with chord estimates associated using
    their temporal order as a rough reference.
    """

    lines = [
        line.strip()
        for line in str(lyrics).splitlines()
        if line.strip()
    ]

    if not lines:
        return []

    results = []

    if line_duration is not None:
        if line_duration <= 0:
            raise ValueError(
                "line_duration must be positive."
            )

        for index, line in enumerate(lines):

            start = index * line_duration
            end = start + line_duration

            overlapping = [
                chord
                for chord in chords
                if (
                    chord["start"] < end
                    and chord["end"] > start
                )
            ]

            results.append({
                "line": line,
                "start": round(start, 3),
                "end": round(end, 3),
                "chords": [
                    chord["chord"]
                    for chord in overlapping
                ],
            })

    else:
        # No timestamps were supplied. Avoid claiming that the
        # lyrics and chord changes are precisely synchronized.
        for index, line in enumerate(lines):

            chord = (
                chords[index]
                if index < len(chords)
                else None
            )

            results.append({
                "line": line,
                "start": None,
                "end": None,
                "chords": (
                    [chord["chord"]]
                    if chord is not None
                    else []
                ),
            })

    return results


# ============================================================
# COMPLETE AUDIO ANALYSIS
# ============================================================

def analyze_audio(
    y: np.ndarray,
    sr: int,
) -> dict[str, Any]:
    """
    Run Sonora's complete audio-analysis pipeline.

    The output structure is compatible with app.py.
    """

    y, sr = validate_audio(
        y,
        sr,
    )

    audio_info = extract_audio_info(
        y,
        sr,
    )

    tempo = analyze_tempo(
        y,
        sr,
    )

    chroma = analyze_chroma(
        y,
        sr,
    )

    key = analyze_key(
        chroma["chroma_matrix"]
    )

    chords = analyze_chords(
        y,
        sr,
    )

    return {
        "audio_info": audio_info,
        "tempo": tempo,
        "key": key,
        "chroma": chroma,
        "chords": chords,
    }
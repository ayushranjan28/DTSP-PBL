"""
Unit tests for Audio IO, resampling, validation, and metadata extraction.
"""

import os
import io
import tempfile
import numpy as np
import pytest
import soundfile as sf

from src.audio_io import (
    load_audio,
    save_audio,
    audio_to_bytes,
    get_audio_metadata,
    generate_clean_speech_synthetic
)


def test_generate_clean_speech_synthetic():
    sr = 16000
    duration = 2.0
    speech = generate_clean_speech_synthetic(duration=duration, sr=sr, seed=123)

    assert isinstance(speech, np.ndarray)
    assert speech.dtype == np.float32
    assert len(speech) == int(duration * sr)
    assert np.all(np.isfinite(speech))
    assert np.max(np.abs(speech)) <= 1.0
    assert np.max(np.abs(speech)) > 0.1


def test_save_and_load_audio_roundtrip():
    sr = 16000
    original = generate_clean_speech_synthetic(duration=1.0, sr=sr, seed=42)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        save_audio(tmp_path, original, sr)
        assert os.path.exists(tmp_path)

        loaded, loaded_sr = load_audio(tmp_path, target_sr=16000)
        assert loaded_sr == 16000
        assert len(loaded) == len(original)
        assert np.all(np.isfinite(loaded))

        # Check numerical roundtrip (16-bit PCM quantization introduces small error < 1e-3)
        diff = np.abs(loaded - original)
        assert np.max(diff) < 2e-3
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_audio_to_bytes():
    sr = 16000
    audio = generate_clean_speech_synthetic(duration=1.0, sr=sr)
    raw_bytes = audio_to_bytes(audio, sr)

    assert isinstance(raw_bytes, bytes)
    assert len(raw_bytes) > 0

    # Read back bytes
    buf = io.BytesIO(raw_bytes)
    data, r_sr = sf.read(buf, dtype="float32")
    assert r_sr == sr
    assert len(data) == len(audio)


def test_get_audio_metadata():
    sr = 16000
    duration = 1.5
    audio = generate_clean_speech_synthetic(duration=duration, sr=sr)
    meta = get_audio_metadata(audio, sr)

    assert meta["sample_rate"] == 16000
    assert meta["duration_seconds"] == pytest.approx(1.5, abs=0.05)
    assert meta["n_samples"] == int(duration * sr)
    assert meta["peak_amplitude"] > 0
    assert meta["rms_dbfs"] < 0
    assert meta["is_silent"] is False


def test_load_amr_audio():
    amr_path = "data/test_samples/sample.amr"
    if os.path.exists(amr_path):
        audio, sr = load_audio(amr_path, target_sr=16000)
        assert sr == 16000
        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        assert len(audio) > 0
        assert np.all(np.isfinite(audio))

        # Test from BytesIO
        with open(amr_path, "rb") as f:
            raw_bytes = f.read()
        audio_buf, sr_buf = load_audio(io.BytesIO(raw_bytes), target_sr=16000)
        assert sr_buf == 16000
        assert len(audio_buf) == len(audio)


def test_load_mobile_m4a_and_webm_audio():
    import av

    sr_in = 44100
    t = np.linspace(0, 0.5, int(sr_in * 0.5), endpoint=False)
    sig = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    stereo = np.vstack([sig, sig * 0.5])

    for fmt, codec, ext in [("mp4", "aac", ".m4a"), ("webm", "libopus", ".webm")]:
        rate = 44100 if fmt == "mp4" else 48000
        n_samp = int(rate * 0.5)
        t_fmt = np.linspace(0, 0.5, n_samp, endpoint=False)
        sig_fmt = (0.4 * np.sin(2 * np.pi * 440 * t_fmt)).astype(np.float32)
        stereo_fmt = np.vstack([sig_fmt, sig_fmt * 0.5])

        buf = io.BytesIO()
        with av.open(buf, mode="w", format=fmt) as out_c:
            stream = out_c.add_stream(codec, rate=rate)
            stream.layout = "stereo"
            frame = av.AudioFrame.from_ndarray(stereo_fmt, format="fltp", layout="stereo")
            frame.sample_rate = rate
            for pkt in stream.encode(frame):
                out_c.mux(pkt)
            for pkt in stream.encode(None):
                out_c.mux(pkt)

        buf.seek(0)
        audio, out_sr = load_audio(buf, target_sr=16000, filename=f"voice_memo{ext}")
        assert out_sr == 16000
        assert audio.ndim == 1
        assert audio.dtype == np.float32
        assert len(audio) >= 7000
        assert np.all(np.isfinite(audio))


def test_load_audio_invalid():
    with pytest.raises(ValueError):
        load_audio(io.BytesIO(b"not an audio file"))

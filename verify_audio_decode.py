"""Exercise the same audio decode path used by transcription without a model download."""

from io import BytesIO
from wave import open as wave_open

from faster_whisper.audio import decode_audio


audio = BytesIO()
with wave_open(audio, "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(b"\0\0" * 16000)
audio.seek(0)

samples = decode_audio(audio, sampling_rate=16000)
if len(samples) != 16000:
    raise SystemExit(f"Unexpected decoded sample count: {len(samples)}")
print("Audio decode check passed")

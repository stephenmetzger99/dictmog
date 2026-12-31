"""Exercise the same audio decode path used by transcription without a model download."""

import argparse
from io import BytesIO
from wave import open as wave_open

from faster_whisper.audio import decode_audio


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mlx", action="store_true", help="also verify MLX GPU execution")
args = parser.parse_args()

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

if args.mlx:
    import mlx.core as mx
    import mlx_whisper

    if not mx.metal.is_available():
        raise SystemExit("MLX cannot access the Apple GPU.")
    with mx.stream(mx.gpu):
        if (mx.ones((2, 2)) @ mx.ones((2, 2))).sum().item() != 8:
            raise SystemExit("Unexpected MLX GPU result.")
    print(f"MLX GPU check passed (MLX Whisper {mlx_whisper.__version__})")

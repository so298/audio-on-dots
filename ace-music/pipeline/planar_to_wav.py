"""Convert native decoder planar stereo float32 to upstream-style PCM16 WAV."""
import argparse
import wave
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("planar")
p.add_argument("wav")
a = p.parse_args()
x = np.fromfile(a.planar, dtype="<f4")
if x.size == 0 or x.size % 2 or not np.isfinite(x).all():
    raise ValueError("expected nonempty finite planar stereo")
y = (np.clip(x.reshape(2, -1).T, -1, 1) * 32767).astype("<i2")
with wave.open(a.wav, "wb") as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(48000)
    f.writeframes(y.tobytes())

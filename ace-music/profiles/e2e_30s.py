#!/usr/bin/env python3
"""Parse 30 s complete text-to-audio runs (not decoder-only replays)."""
import re
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def read(name):
    return (ROOT / "benchmarks" / name).read_text()

def get(pattern, text):
    return float(re.search(pattern, text).group(1))

def parse(text, native=False):
    plan = sum(map(float, re.findall(r"\[LM\] Plan: .*?, ([\d.]+) s \(", text)))
    music = get(r"\[LM\] Music: .*?, ([\d.]+) s \(", text)
    dit = get(r"\[DiT\] Generated: .*?, (\d+) ms", text) / 1000
    conditions = get(r"\[Render\] Conditions: .*?, (\d+) ms", text) / 1000
    lm_load = get(r"\[Store\] Load LM: (\d+) ms", text) / 1000
    dit_load = get(r"\[Store\] Load DiT: (\d+) ms", text) / 1000
    if native:
        total = get(r"e2e_wall_seconds=([\d.]+)", text)
        decoder_stage = get(r"decode_wall=([\d.]+)", text)
        decoder_core = get(r"pass=0 frames=750 wall=([\d.]+)", text)
        rss = max(get(r"synth_peak_rss_kib=(\d+)", text),
                  get(r"decode_peak_rss_kib=(\d+)", text))
    else:
        total = get(r'"wall_seconds": ([\d.]+)', text)
        decoder_core = get(r"\[AudioDecoder\] Decoded: .*?, (\d+) ms", text) / 1000
        decoder_stage = decoder_core + get(r"\[Store\] Load Decoder: (\d+) ms", text) / 1000
        rss = get(r'"max_rss_kib": (\d+)', text)
    # The plan/music timers already include their prefill. Never add it again.
    other = total - plan - music - dit - decoder_stage
    assert other >= 0
    return dict(total=total, plan=plan, music=music, dit=dit,
                decoder_stage=decoder_stage, decoder_core=decoder_core,
                lm_load=lm_load, dit_load=dit_load, conditions=conditions,
                other=other, rss_gib=rss/1048576)

def measurements():
    return [parse(read("specialized-30s-15steps.log")),
            parse(read("e2e-30s-native-vae.log"), native=True)]

if __name__ == "__main__":
    print(json.dumps(measurements(), indent=2))

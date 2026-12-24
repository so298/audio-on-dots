#!/usr/bin/env python3
"""Nominal matrix ops and serialized weight bytes from model tensor indices.

Generate indices using lm/inspect.py and dit/inspect.py on the pinned GGUFs.
This is an algorithmic estimate, not measured DRAM traffic or perf counters.
"""
import argparse
from math import prod
import re
import json

# GGML serialized type widths; Q5_K/Q6_K include scales and block metadata.
BYTES = {0: 4, 13:176/256, 14:210/256, 30:2}
def tensors(path):
    for line in open(path):
        if line.startswith("#"): continue
        name, _, typ, *dims = line.split()
        yield name, int(typ), tuple(map(int, dims))

def size(n,typ):
    return n*BYTES[typ]

def lm_cost(path, head_rows):
    params=0
    bytes_=0.
    for name,typ,dims in tensors(path):
        m=re.match(r"model.language_model.layers\.(\d+)\.",name)
        if m and len(dims)==2:
            repeat=2 if 8<=int(m.group(1))<16 else 1
        elif name=="loop.projection.weight":
            repeat=1
        elif name=="model.language_model.embed_tokens.weight":
            dims=(dims[0],head_rows) # tied output head, only permitted rows
            repeat=1
        else: continue
        n=prod(dims)*repeat
        params+=n
        bytes_+=size(n,typ)
    return dict(head_rows=head_rows,matrix_params_per_token_visit=params,
                nominal_matrix_ops_per_token=2*params,
                serialized_matrix_bytes_per_token=int(bytes_))

def dit_cost(path,S):
    params=0
    bytes_=0.
    for name,typ,dims in tensors(path):
        if not re.match(r"model.transformer.layers\.\d+\.",name):continue
        if len(dims)!=2 or "refiner_" in name:continue
        n=prod(dims)
        params+=n
        bytes_+=size(n,typ)
    return dict(sequence=S,backbone_matrix_params=params,
                nominal_matrix_ops_per_velocity=2*params*S,
                serialized_backbone_matrix_bytes=int(bytes_),
                # Noncausal QK^T and AV: six full GQA layers, 8 query heads.
                nominal_gqa_dot_ops_per_velocity=4*6*8*S*S*256)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("lm_index")
    p.add_argument("dit_index")
    a=p.parse_args()
    print(json.dumps({"lm_music":lm_cost(a.lm_index,32801),
                      "lm_plan":lm_cost(a.lm_index,248077),
                      "dit":dit_cost(a.dit_index,930)},indent=2))

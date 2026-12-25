#!/usr/bin/env python3
"""Read recorded VAE metrics; no raw tensors required."""
import json,re,csv,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
D=HERE/"results"
KEYS=["4-a","8-a","6-a","6-b","8-b","4-b","8-long","6-long"]
def load():
    rows=[]
    for k in KEYS:
        data=json.loads((D/(k+".json")).read_text())
        m=re.search(r"pass=0 frames=(\d+) wall=([\d.]+) prepare=([\d.]+) conv=([\d.]+) other=([\d.]+)",(D/(k+".log")).read_text())
        assert m and data["exit_code"]==0
        frames,decode,prepare,conv,other=map(float,m.groups())
        rows.append(dict(run=k,workers=int(k.split("-")[0]),frames=int(frames),wall_s=data["wall_s"],decoder_s=decode,prepare_s=prepare,conv_s=conv,other_s=other,cpu_seconds=data["child_user_cpu_s"]+data["child_system_cpu_s"],cpu_equiv=data["accounted_cpu_equivalents"],steal_pct=data["guest_cpu"]["cpu"]["steal_pct"],peak_rss_gib=data["peak_child_rss_kib"]/1048576))
    return rows
if __name__=="__main__":
    rows=load()
    w=csv.DictWriter(__import__("sys").stdout,rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)

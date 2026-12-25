#!/usr/bin/env python3
"""Opt-in last-suffix crop of the already probed F4 native decoder.
Build on the instrumented F4 source from build-long.py, never edit that source tree.
Conservative guard covers even F4 transform arithmetic dependencies, not only
the theoretical 3-tap convolution support. A changed shape can change rounding.
"""
import argparse,os,shutil,subprocess,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=lambda x:Path(x).resolve());p.add_argument('destination',type=lambda x:Path(x).resolve())
a=p.parse_args();d=a.destination;d.mkdir(exist_ok=False)
for f in a.source.iterdir():
 if f.name=='vendor':shutil.copytree(f,d/f.name)
 elif f.is_file() and (f.suffix in {'.h','.hpp','.cpp'} or f.name=='Makefile'):shutil.copyfile(f,d/f.name)
f=d/'native.cpp'
def patch(old,new):
 s=f.read_text();assert s.count(old)==1,old
 f.write_text(s.replace(old,new))
# Original time-only F4 stripes each have a phase origin. Keep the exact original
# final slab's mod-4 tile phase, and require that all needed STFT output rows
# would already have been committed by that one final slab in the original.
patch('    static int freq_limit(){','''    static bool tail_only_enabled(){
        const char*q=getenv("NATIVE_TAIL_ONLY_TRIM");
        if(q && string(q)!="0" && string(q)!="1")
            throw runtime_error("NATIVE_TAIL_ONLY_TRIM must be 0 or 1");
        return q && string(q)=="1";
    }
    static int final_crop_lo(int T,int owned_l){
        // 5 STFT hops for centered 4096/480 ISTFT; 3 for the
        // 7-tap final head; 10 convolutions (2 per block, streams2-6).
        // F(4,3) 4-output tile sees 6 inputs, so an output may
        // numerically depend on input offsets as far as +/-4 (not just +/-1).
        constexpr int guard=5+3+10*4;
        const auto last=spans(4*T,strip_limit(),2*(7-strip_from())+3).back();
        const int limit=4*owned_l-guard;
        if(limit<last.start || 4*owned_l-5 < last.l)return -1;
        // Round down relative to the full original last slab (not global zero).
        const int lo=last.start+4*((limit-last.start)/4);
        return lo>=last.start && lo<4*T ? lo : -1;
    }
    static int freq_limit(){''')
# Only the opt-in last partition passes a shortened ownership to decode().
# Keep all prefix convolutions at the original full latent window size.
patch('''                    int lo = max(grid_start, 4 * owned_l - guard), hi = min(grid_start + y.t, 4 * owned_r + guard);
                    y.trim_time(lo - grid_start, hi - grid_start);''','''                    int lo = max(grid_start, 4 * owned_l - guard), hi = min(grid_start + y.t, 4 * owned_r + guard);
                    if(tail_only_enabled()){
                        if(i!=1 || grid_start!=0 || owned_r!=T || split!=2)
                            throw runtime_error("last suffix crop path invariant");
                        lo=final_crop_lo(T,owned_l);hi=4*T;
                        if(lo<0)throw runtime_error("last suffix outside baseline final slab");
                        fprintf(stderr,"[Tail suffix] original_rows=%d crop_start=%d crop_end=%d owned_rows=%d halo_rows=%d\\\\n",
                                4*T,lo,hi,4*(owned_r-owned_l),4*owned_l-lo);
                    }
                    y.trim_time(lo - grid_start, hi - grid_start);''')
patch('''    const bool trim = tm && string(tm) == "owned";
    if (x.t <= chunk) {''','''    const bool trim = tm && string(tm) == "owned";
    const bool suffix=Decoder::tail_only_enabled();
    if(suffix){
        auto env_eq=[](const char*k,const char*v){const char*q=getenv(k);return q && string(q)==v;};
        if(trim || chunk!=383 || ov!=16 || Decoder::strip_from()!=2 ||
           Decoder::strip_limit()!=768 || Decoder::freq_limit()!=0 ||
           !env_eq("NATIVE_WINO_VARIANT","f4") || !env_eq("NATIVE_WINO_PHASE_VARIANT","f4") ||
           !env_eq("NATIVE_WINO_BATCH","23456") || !env_eq("NATIVE_WINO_PHASE","23456") ||
           !env_eq("NATIVE_HEAD","direct") || Decoder::final_mode()!=2)
            throw runtime_error("last suffix crop requires calibrated F4 383/16 path, global trim off");
    }
    if (x.t <= chunk) {''')
patch('''        V tmp = trim ? dec.decode(std::move(w), owned - start, stable - start) : dec.decode(std::move(w));
        for (int k = 0; k < 2; k++)
            memcpy(pcm.data() + ((size_t)k * x.t + owned) * spl,
                   tmp.data() + (trim ? (size_t)k * (stable - owned) : ((size_t)k * chunk + owned - start)) * spl,''','''        // Select only the original last window and only if the complete required
        // STFT support lives inside its original final slab. Never move seam
        // ownership or re-partition earlier windows.
        const bool crop=trim || (suffix && start==last && owned>start &&
                               Decoder::final_crop_lo(chunk,owned-start)>=0);
        V tmp = crop ? dec.decode(std::move(w), owned - start, stable - start) : dec.decode(std::move(w));
        for (int k = 0; k < 2; k++)
            memcpy(pcm.data() + ((size_t)k * x.t + owned) * spl,
                   tmp.data() + (crop ? (size_t)k * (stable - owned) : ((size_t)k * chunk + owned - start)) * spl,''')
# Escape the inserted C++ newline exactly once (source snippets are Python literals).
s=f.read_text();s=s.replace('halo_rows=%d\\\\n"', 'halo_rows=%d\\n"');f.write_text(s)
subprocess.run(['make','native-fast'],cwd=d,check=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
(d/'build-info.json').write_text(json.dumps({'original_native_cpp_sha256':sha(a.source/'native.cpp'),'candidate_native_cpp_sha256':sha(f),'candidate_binary_sha256':sha(d/'native-fast'),'compiler':subprocess.check_output([os.environ.get('CXX','g++'),'-dumpfullversion'],text=True).strip(),'guard_rows':48,'alignment':'mod 4 relative to final baseline slab start','default':'off'},indent=2)+'\n')

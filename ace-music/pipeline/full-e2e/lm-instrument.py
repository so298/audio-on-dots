#!/usr/bin/env python3
"""Low-frequency timing scopes: no inspection or mutation of logits, draws or token values."""
import sys
from pathlib import Path
p=Path(sys.argv[1])/'src/generate.h';s=p.read_text()
def apply(old,new):
 global s
 assert s.count(old)==1,old
 s=s.replace(old,new)
apply('    std::vector<float> logits((size_t) B * rows);','''    double ace_draw_wall=0,ace_eval_wall=0;
    double ace_draw_cpu=0,ace_eval_cpu=0;
    auto ace_cpu_now=[]() { timespec x{}; clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&x); return double(x.tv_sec)+1.e-9*double(x.tv_nsec); };
    const double ace_prefill_cpu_start=ace_cpu_now();
    std::vector<float> logits((size_t) B * rows);''')
apply('    fprintf(stderr, "[LM] %s prefill: %.0f ms, top_k=%d, songs=%d','''    const double ace_prefill_wall=timer.ms()/1000.,ace_prefill_cpu=ace_cpu_now()-ace_prefill_cpu_start;
    fprintf(stderr, "[LM] %s prefill: %.0f ms, top_k=%d, songs=%d''')
apply('        if (workers > 1) {','''        Timer ace_draw_t; double ace_draw_cpu_start=ace_cpu_now();
        if (workers > 1) {''')
apply('        bool pending = false;','''        ace_draw_wall+=ace_draw_t.ms()/1000.;ace_draw_cpu+=ace_cpu_now()-ace_draw_cpu_start;
        bool pending = false;''')
apply('        if (!lm_eval(lm, cache, tokens.data(), 1, B, 0, row0, rows, logits.data())) {\n            return false;\n        }',
'''        Timer ace_eval_t;double ace_eval_start=ace_cpu_now();
        if (!lm_eval(lm, cache,tokens.data(),1,B,0,row0,rows,logits.data())) {
            return false;
        }
        ace_eval_wall+=ace_eval_t.ms()/1000.;ace_eval_cpu+=ace_cpu_now()-ace_eval_start;''')
apply('    size_t total = 0;','''    fprintf(stderr,"[E2E LM detail] %s prefill_wall=%.6f prefill_cpu=%.6f eval_wall=%.6f eval_cpu=%.6f draw_wall=%.6f draw_cpu=%.6f\\n",label,ace_prefill_wall,ace_prefill_cpu,ace_eval_wall,ace_eval_cpu,ace_draw_wall,ace_draw_cpu);
    size_t total = 0;''')
p.write_text(s)

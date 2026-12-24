// Teacher-force previously supplied IDs through the opt-in patched upstream LM API.
#include "backend.h"
#include "lm.h"
#include <fstream>
int main(int argc,char**argv){
 if(argc!=3||!getenv("AM_NATIVE_LM_INDEX"))return 2;
 backend_set_device("CPU");LM m{};if(!lm_load(&m,argv[1])||!m.native)return 1;LMCache c{};if(!lm_cache_alloc(&m,&c,2,20))return 1;
 std::ifstream f(argv[2],std::ios::binary);int32_t ids[3];f.read((char*)ids,12);if(!f)return 2;
 const int row0=248077,rows=64;std::vector<float>o(rows),y(2*rows),r(rows);
 if(!lm_eval(&m,&c,ids,2,1,0,row0,rows,o.data()))return 1;
 lm_cache_copy(&c,0,1);int32_t repeat[2]={ids[2],ids[2]};
 if(!lm_eval(&m,&c,repeat,1,2,0,row0,rows,y.data()))return 1;
 float copy_err=0;for(int i=0;i<rows;i++)copy_err=std::max(copy_err,fabsf(y[i]-y[rows+i]));
 lm_cache_reset(&c,1);
 if(!lm_eval(&m,&c,ids,3,1,1,row0,rows,r.data()))return 1;
 // Different prefill/decode partition can alter floating reduction rounding. Report.
 float replay_err=0;for(int i=0;i<rows;i++)replay_err=std::max(replay_err,fabsf(r[i]-y[rows+i]));
 printf("copy/batched decode max_abs %.9g; reset and whole prefill vs cached steps max_abs %.9g; pos=%d,%d\n",copy_err,replay_err,c.pos[0],c.pos[1]);
 lm_cache_free(&c);lm_free(&m);return copy_err<1e-6f&&replay_err<.5f?0:1;
}

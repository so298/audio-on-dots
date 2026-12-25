// Internal fixture-only correctness: compare rollback from verified block
// to actual prefix evaluation + next-token forward.
#include "target/native_lm.h"
using namespace ace_native;
static float err(const Mat&a,const Mat&b){if(a.v.size()!=b.v.size())throw std::runtime_error("shape");float m=0;for(size_t i=0;i<a.v.size();i++)m=std::max(m,std::fabs(a.v[i]-b.v[i]));return m;}
int main(int argc,char**argv){try{
 if(argc!=4)return 2;Bank b(argv[1],argv[2]);NativeLM lm(b);std::ifstream f(argv[3],std::ios::binary);
 std::vector<int32_t>ids(242);f.read((char*)ids.data(),ids.size()*4);if(!f)return 2;
 const int P=234,T=4,row=248044,rows=32801;
 Cache base(lm.layout.size());std::vector<Cache*>cs{&base};
 auto init=lm.forward(ids.data(),P,cs,row,rows);
 Cache full=base;VerifySnapshots s;Mat taps;
 auto bat=lm.forward(ids.data()+P,T,{&full},row,rows,true,&taps,&s);
 Cache seq=base;Mat all(rows,T),seqtaps(10240,T);
 for(int j=0;j<T;j++){Mat tap;auto z=lm.forward(ids.data()+P+j,1,{&seq},row,rows,true,&tap);
    memcpy(all.at(j),z.at(0),rows*4);memcpy(seqtaps.at(j),tap.at(0),10240*4);}
 float max=err(bat,all),terr=err(taps,seqtaps);
 printf("batched four vs sequential max_logit_abs=%.9g max_tap_abs=%.9g\n",max,terr);
 for(int keep=1;keep<=T;keep++){
    Cache cut=full;s.keep(cut,keep);
    Cache expect=base;
    for(int k=0;k<keep;k++)lm.forward(ids.data()+P+k,1,{&expect},row,rows);
    Mat a=lm.forward(ids.data()+P+keep,1,{&cut},row,rows),b1=lm.forward(ids.data()+P+keep,1,{&expect},row,rows);
    float e=err(a,b1);printf("keep=%d next_logit_max_abs=%.9g pos=%d/%d\n",keep,e,cut.pos,expect.pos);max=std::max(max,e);
 }
 printf("max_all_logit_abs=%.9g\n",max);
 return max==0&&terr==0?0:3;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}

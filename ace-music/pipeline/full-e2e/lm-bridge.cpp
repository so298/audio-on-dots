// Native LM uses exactly the selected implementation; only this translation unit has -march=native.
#include "lm-bridge.h"
#include "native_lm.h"
#include <limits>
struct E2ELM { ace_native::Bank bank; ace_native::NativeLM model;
 E2ELM(const char*p,const char*i):bank(p,i),model(bank){} };
struct E2ECache { std::vector<ace_native::Cache> items; };
E2ELM *ace_e2e_lm_new(const char*p,const char*i,int n,std::vector<int>&layout,size_t&bytes){
 omp_set_dynamic(0);omp_set_num_threads(n);
 auto owner=std::make_unique<E2ELM>(p,i); layout=owner->model.layout;bytes=owner->bank.size;
 return owner.release();
}
void ace_e2e_lm_free(E2ELM*m){delete m;}
E2ECache *ace_e2e_cache_new(const E2ELM*m,int n){
 auto c=std::make_unique<E2ECache>();c->items.reserve(n);
 for(int i=0;i<n;i++)c->items.emplace_back(m->model.layout.size());
 return c.release();
}
void ace_e2e_cache_free(E2ECache*c){delete c;}
void ace_e2e_cache_reset(E2ECache*c,int n){auto &s=c->items.at(n);s=ace_native::Cache(s.slots.size());}
void ace_e2e_cache_copy(E2ECache*c,int src,int dst){c->items.at(dst)=c->items.at(src);}
bool ace_e2e_lm_eval(E2ELM*m,E2ECache*c,const int32_t*ids,int T,int N,int first,int row0,int rows,float*dst){
 if (!ids || !dst || T<1 || N<1 || first<0 || first+N>(int)c->items.size() || rows<1) return false;
 std::vector<ace_native::Cache*> q;for(int n=0;n<N;n++)q.push_back(&c->items[first+n]);
 auto out=m->model.forward(ids,T,q,row0,rows);
 if(out.v.size()!=size_t(N)*size_t(rows))return false;
 std::memcpy(dst,out.v.data(),out.v.size()*sizeof(float));return true;
}

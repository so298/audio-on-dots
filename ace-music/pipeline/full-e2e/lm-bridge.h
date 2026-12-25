// Experimental opaque boundary: never put AVX-specific LM headers in the solver TU.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
struct E2ELM;
struct E2ECache;
E2ELM *ace_e2e_lm_new(const char*,const char*,int,std::vector<int>&,size_t&);
void ace_e2e_lm_free(E2ELM*);
E2ECache *ace_e2e_cache_new(const E2ELM*,int);
void ace_e2e_cache_free(E2ECache*);
void ace_e2e_cache_reset(E2ECache*,int);
void ace_e2e_cache_copy(E2ECache*,int,int);
bool ace_e2e_lm_eval(E2ELM*,E2ECache*,const int32_t*,int,int,int,int,int,float*);

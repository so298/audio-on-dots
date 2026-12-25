#pragma once
#include <cstdint>
#include "expected-config.hpp"
#include <fstream>
#include <sstream>
#include <set>
// Called by the upstream loader after it has mapped the model. Validate the
// sidecar against actual GGUF descriptors, not merely against file length.
static bool ace_ultra_index_ok(const GGUFModel& gf,const char*index){
    const char*config=gf_get_str(gf,"acemusic-dit.config_json");
    if(!config||strcmp(config,ACE_ULTRA_CONFIG))return false;
    std::ifstream f(index);
    std::string line;
    std::set<std::string> seen;
    uint64_t layout=14695981039346656037ULL;
    while(std::getline(f,line)){
        if(line.empty()||line[0]=='#')continue;
        for(unsigned char c:line) layout=(layout^c)*1099511628211ULL;
        layout=(layout^uint64_t(10))*1099511628211ULL;
        std::istringstream row(line);
        std::string name;
        size_t off;
        int typ;
        if(!(row>>name>>off>>typ)||!seen.insert(name).second)return false;
        const int64_t idx=gguf_find_tensor(gf.gguf,name.c_str());
        struct ggml_tensor*t=ggml_get_tensor(gf.meta,name.c_str());
        if(idx<0||!t||int(t->type)!=typ||off!=gf.data_offset+gguf_get_tensor_offset(gf.gguf,idx))return false;
        int64_t d;
        int i=0;
        while(row>>d){if(i>=GGML_MAX_DIMS||d!=t->ne[i++])return false;}
        if(!row.eof()||!i)return false;
        for(;i<GGML_MAX_DIMS;i++)if(t->ne[i]!=1)return false;
    }
    if(seen.size()!=size_t(gguf_get_n_tensors(gf.gguf)))return false;
    return layout==ACE_ULTRA_LAYOUT;
}

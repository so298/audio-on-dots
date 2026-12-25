#pragma once
// Optional Linux advisory only. Never widen outside the allocation, change
// packed layout or require huge pages. 2 MiB-aligned interior is safe for
// glibc allocations; normal page fallback is always valid.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/resource.h>
#endif
namespace thp_hint {
inline bool enabled(){const char*p=getenv("DIT_WEIGHT_THP");return p&&atoi(p)!=0;}
inline std::atomic<size_t> attempted{0},accepted{0},calls{0},errors{0};
inline void advise(void* p,size_t bytes){
#ifdef __linux__
    constexpr uintptr_t huge=2u*1024u*1024u;
    if(!enabled()||!p||bytes<huge)return;
    uintptr_t a=reinterpret_cast<uintptr_t>(p),b=a+bytes;
    uintptr_t first=(a+huge-1)&~(huge-1),last=b&~(huge-1);
    if(last<=first)return;
    size_t len=last-first;
    calls++;attempted+=len;
    if(madvise(reinterpret_cast<void*>(first),len,MADV_HUGEPAGE)==0)accepted+=len;
    else errors++;
#else
    (void)p;(void)bytes;
#endif
}
inline void report(){
#ifdef __linux__
    size_t rss=0,anon_huge=0,shmem_huge=0;
    std::ifstream f("/proc/self/smaps_rollup");std::string line;
    while(std::getline(f,line)){
        if(line.rfind("Rss:",0)==0)sscanf(line.c_str(),"Rss: %zu",&rss);
        else if(line.rfind("AnonHugePages:",0)==0)sscanf(line.c_str(),"AnonHugePages: %zu",&anon_huge);
        else if(line.rfind("ShmemPmdMapped:",0)==0)sscanf(line.c_str(),"ShmemPmdMapped: %zu",&shmem_huge);
    }
    rusage u{};getrusage(RUSAGE_SELF,&u);
    fprintf(stderr,"thp enabled=%d calls=%zu attempted_bytes=%zu advised_bytes=%zu errors=%zu smaps_ok=%d rss_kib=%zu anon_huge_kib=%zu shmem_pmd_kib=%zu minor_faults=%ld major_faults=%ld sys_cpu_s=%.6f\n",
        enabled(),calls.load(),attempted.load(),accepted.load(),errors.load(),!f.fail()||rss>0,rss,anon_huge,shmem_huge,u.ru_minflt,u.ru_majflt,double(u.ru_stime.tv_sec)+1e-6*u.ru_stime.tv_usec);
#endif
}
}

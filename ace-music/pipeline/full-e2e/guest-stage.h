// Linux guest-wide /proc/stat counters (not a hardware counter or per-process steal metric).
#pragma once
#include <cstdio>
#include <cstdint>
struct AceGuest { unsigned long long total=0,steal=0; };
static inline AceGuest ace_guest_snap() {
 AceGuest r{};unsigned long long t[8]{};
 FILE*f=std::fopen("/proc/stat","r");if(!f)return r;
 int n=std::fscanf(f,"cpu %llu %llu %llu %llu %llu %llu %llu %llu", &t[0],&t[1],&t[2],&t[3],&t[4],&t[5],&t[6],&t[7]);
 std::fclose(f);if(n!=8)return r;for(int i=0;i<8;i++)r.total+=t[i]; r.steal=t[7];return r;
}
static inline void ace_guest_delta(const char*name,AceGuest s){
 auto e=ace_guest_snap();
 if(s.total && e.total>=s.total && e.steal>=s.steal)
   std::fprintf(stderr,"[E2E guest] %s total_ticks=%llu steal_ticks=%llu\n",name,e.total-s.total,e.steal-s.steal);
}

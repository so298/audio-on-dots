// SPDX-License-Identifier: MIT
// Guest CPU time and steer/steal diagnostic, not host allocation proof.
#include <chrono>
#include <thread>
#include <barrier>
#include <vector>
#include <atomic>
#include <cstdio>
#include <ctime>
#include <sched.h>
#include <cstdint>
#include <fstream>
#include <string>
#include <sstream>
#include <array>
using clocktype=std::chrono::steady_clock;
static double cputime() { timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec/1e9; }
static std::array<long long,8> stats(){std::ifstream f("/proc/stat");std::string name;std::array<long long,8> q{};f>>name;for(auto &v:q) f>>v;return q;}
int main(){
  puts("workers,trial,wall,thread_cpu_sum,cpu_equivalent,avg_worker_cpu_fraction,guest_steal_pct,guest_busy_pct,affinity_failures,per_thread_cpu_seconds");
  for (int workers:{1,4,8,8,8,9,8}) {
    static int trial=0;std::barrier ready(workers+1);std::vector<double> cp(workers);std::vector<std::thread> ts;
    std::atomic<int> failures{0}; std::atomic<uint64_t> checksum{0}; clocktype::time_point deadline;
    for(int j=0;j<workers;j++)ts.emplace_back([&,j]{
       cpu_set_t set;CPU_ZERO(&set);CPU_SET(j,&set);
       if(sched_setaffinity(0,sizeof(set),&set))failures++;
       ready.arrive_and_wait();double c0=cputime();uint64_t x=1234567+j;
       while(clocktype::now()<deadline){for(int k=0;k<8192;k++){x=x*6364136223846793005ULL+1;x^=x>>17;}}
       cp[j]=cputime()-c0;checksum.fetch_xor(x,std::memory_order_relaxed);
    });
    auto s0=stats();auto start=clocktype::now();deadline=start+std::chrono::seconds(2);ready.arrive_and_wait();
    for(auto &t:ts)t.join();
    double wall=std::chrono::duration<double>(clocktype::now()-start).count(),cpu=0;for(auto v:cp)cpu+=v;
    auto s1=stats();long long tot=0;for(int i=0;i<8;i++)tot+=s1[i]-s0[i];double steal=tot?100.*(s1[7]-s0[7])/tot:0,busy=tot?100.*(tot-(s1[3]-s0[3])-(s1[4]-s0[4])-(s1[7]-s0[7]))/tot:0;
    printf("%d,%d,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%d,",workers,++trial,wall,cpu,cpu/wall,cpu/wall/workers,steal,busy,int(failures));for(int j=0;j<workers;j++)printf("%s%.3f",j?";":"",cp[j]);puts("");fflush(stdout);
  }
}

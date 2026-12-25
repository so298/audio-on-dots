#pragma once
#include <memory>
#include <cstdlib>
#include <new>
#include <limits>
#include <type_traits>
#include <utility>
#include <map>
#include <mutex>
#include <vector>
#include <cstdio>
#include <algorithm>
namespace ace_native {
// Read process-fixed options once before main, removing the per-element
// function-local-static guard checks from std::vector default construction.
inline const bool option_reuse=getenv("DIT_REUSE_F32")!=nullptr;
inline const bool option_poison=getenv("DIT_POISON_F32")!=nullptr;
inline const bool option_noinit=getenv("DIT_NOZERO_F32")!=nullptr;
inline const size_t option_cap=[](){const char*p=getenv("DIT_POOL_MB");long m=p?std::atol(p):128;return size_t(m>0?std::min(m,512L):0)*1024*1024;}();
// Keep a bounded exact-size cache for large ephemeral float allocations,
// optional. This avoids repeated malloc/mmap/page-zero overhead; does not
// retain logical tensors or skip required value initialization. Cache is
// cleared after the owning native model's members are destroyed.
template<typename T>struct FloatPool{
    std::mutex mu;std::map<size_t,std::vector<T*>> free;
    size_t bytes=0,peak=0,hits=0,misses=0;
    static FloatPool&instance(){static auto*p=new FloatPool;return *p;}
    void clear(){
        std::lock_guard<std::mutex>lock(mu);
        for(auto&[n,v]:free)for(T*p:v)std::allocator<T>{}.deallocate(p,n);
        free.clear();bytes=0;
    }
    void report(){
        std::lock_guard<std::mutex>lock(mu);
        fprintf(stderr,"float_pool hits=%zu misses=%zu cached_bytes=%zu peak_cached_bytes=%zu\n",hits,misses,bytes,peak);
    }
};
template<typename T>struct FloatWriteFirst:std::allocator<T>{
    using value_type=T;FloatWriteFirst()=default;
    template<typename U>FloatWriteFirst(const FloatWriteFirst<U>&){}
    template<typename U>struct rebind{using other=FloatWriteFirst<U>;};
    static bool reuse(){return option_reuse;}
    static size_t cap(){return option_cap;}
    static bool large(size_t n){return n>=1024*1024/sizeof(T)&&n<=cap()/sizeof(T);}
    T*allocate(size_t n){
        if(reuse()&&large(n)){
            auto&p=FloatPool<T>::instance();std::lock_guard<std::mutex>lock(p.mu);
            auto it=p.free.find(n);
            if(it!=p.free.end()&&!it->second.empty()){
                T*out=it->second.back();it->second.pop_back();p.bytes-=n*sizeof(T);p.hits++;return out;
            }
            p.misses++;
        }
        return std::allocator<T>{}.allocate(n);
    }
    void deallocate(T*x,size_t n)noexcept{
        if(reuse()&&large(n)){
            try{
                auto&p=FloatPool<T>::instance();std::lock_guard<std::mutex>lock(p.mu);
                if(p.bytes+n*sizeof(T)<=cap()){
                    p.free[n].push_back(x);p.bytes+=n*sizeof(T);p.peak=std::max(p.peak,p.bytes);return;
                }
            }catch(...){}
        }
        std::allocator<T>{}.deallocate(x,n);
    }
    // DIT_POISON_F32 deliberately fills default-constructed floats with NaN
    // to expose any accidental uninitialized read on exactness fixtures.
    template<typename U>void construct(U*p){
        if constexpr(std::is_same<U,float>::value){
            if(option_poison){::new((void*)p)U;*p=std::numeric_limits<float>::quiet_NaN();return;}
        }
        if(option_noinit)::new((void*)p)U;
        else ::new((void*)p)U();
    }
    template<typename U,class... A>void construct(U*p,A&&...a){::new((void*)p)U(std::forward<A>(a)...);}
};
struct FloatPoolGuard{
    ~FloatPoolGuard(){if(FloatWriteFirst<float>::reuse())FloatPool<float>::instance().clear();}
};
}

CXX ?= g++
CPPFLAGS += $(if $(DNNL_INCLUDE),-I$(DNNL_INCLUDE),)
CXXFLAGS ?= -O3 -march=native -fno-math-errno
DNNL_LIB ?= -ldnnl
native: native.cpp compact_phase.hpp pack_direct.hpp istft_parallel.hpp vendor/istft.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=gnu++17 -fopenmp $< $(DNNL_LIB) -o $@
# Linux glibc x86-64, AVX-512F/FMA required. Do not use on hosts without AVX-512.
native-fast: native.cpp compact_phase.hpp pack_direct.hpp tensor_pool.hpp tensor_arena.hpp istft_parallel.hpp cpu_fast.h spectral_head.hpp vendor/istft.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=gnu++17 -fopenmp -mavx512f -mfma -DNATIVE_FAST $< $(DNNL_LIB) -lmvec -o $@

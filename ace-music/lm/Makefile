CXX ?= g++
UPSTREAM ?= ../acemusic-cpp
CXXFLAGS ?= -O3 -march=native -std=gnu++17
native: native.cpp native_lm.h bank.h quant.h packed.h write_first.h
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@
smoke_quant: smoke_quant.cpp bank.h quant.h
	$(CXX) $(CXXFLAGS) $< -o $@
baseline: baseline.cpp
	$(CXX) $(CXXFLAGS) -DGGML_BACKEND_SHARED -DGGML_MAX_NAME=128 -DGGML_SHARED -DGGML_USE_CPU -I$(UPSTREAM)/src -I$(UPSTREAM)/build -I$(UPSTREAM)/vendor/yyjson -I$(UPSTREAM)/ggml/include $< -L$(UPSTREAM)/build -Wl,-rpath,$(abspath $(UPSTREAM)/build) -lyyjson -lggml -lggml-cpu -lggml-base -o $@

# Test-only fixture uses the upstream BPE/protocol implementation. Native eval itself does not.
fixture: fixture.cpp
	$(CXX) $(CXXFLAGS) -DGGML_BACKEND_SHARED -DGGML_MAX_NAME=128 -DGGML_SHARED -DGGML_USE_CPU -I$(UPSTREAM)/src -I$(UPSTREAM)/build -I$(UPSTREAM)/vendor/yyjson -I$(UPSTREAM)/ggml/include $< -L$(UPSTREAM)/build -Wl,-rpath,$(abspath $(UPSTREAM)/build) -lyyjson -lggml -lggml-cpu -lggml-base -o $@

smoke_packed: smoke_packed.cpp bank.h quant.h packed.h write_first.h
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

tile_bench: tile_bench.cpp native_lm.h bank.h quant.h packed.h write_first.h
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

smoke_bf: smoke_bf.cpp native_lm.h packed.h quant.h bank.h write_first.h
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

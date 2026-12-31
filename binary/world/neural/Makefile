# All fixtures are public, synthetic and CPU-only.
CXX ?= g++
PYTHON ?= python3
OUT ?= ../../../runs/neural
LIB = $(abspath $(OUT))/noise.so
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export CUDA_VISIBLE_DEVICES :=
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: all check core-check
all: $(LIB)
$(LIB): noise.cpp $(wildcard ../grow/*.h) ../io.h
	mkdir -p "$(dir $@)"
	$(CXX) -std=c++17 -O2 -fPIC -shared -Wall -Wextra noise.cpp -o "$@"
core-check: $(LIB)
	$(PYTHON) -B test_metrics183.py
	$(PYTHON) -B test_protocol183.py
	$(PYTHON) -B test_data.py
	$(PYTHON) -B test_roles.py
	$(PYTHON) -B test_guard.py
	$(PYTHON) -B test_score.py
	$(PYTHON) -B test_query.py
	$(PYTHON) -B test_tail.py
	$(PYTHON) -B test_compare.py
	$(PYTHON) -B test_noise.py "$(LIB)"
	$(PYTHON) -B test_memory.py "$(LIB)"
	$(PYTHON) -B test_parent174.py
	$(PYTHON) -B test_regrow.py
	$(PYTHON) -B test_contrast174.py
	$(PYTHON) -B test_refresh.py "$(LIB)"
	$(PYTHON) -B test_budget175.py
	$(PYTHON) -B test_data175.py
	$(PYTHON) -B test_avcaps175.py
	$(PYTHON) -B test_schedule175.py
	$(PYTHON) -B test_stream175.py
check: core-check
	$(PYTHON) -B test_net.py
	$(PYTHON) -B test_training.py "$(LIB)"
	$(PYTHON) -B test_paired.py "$(LIB)"
	$(PYTHON) -B test_174.py "$(LIB)"
	$(PYTHON) -B test_net175.py
	$(PYTHON) -B test_175.py "$(LIB)"
	$(PYTHON) -B test_signal183.py
	$(PYTHON) -B test_183.py "$(LIB)"

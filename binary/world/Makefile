CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
OUT ?= ../../runs/world
CORE = command.h query.h world.h io.h parts.h state.h discover.h relation.h roles.h edits.h recall.h ../context/mass.h
ENV = sensors.h $(wildcard ../v1/*.h)

.PHONY: all check examples
all: $(OUT)/world $(OUT)/evaluate
$(OUT):
	mkdir -p $@
$(OUT)/world: main.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/evaluate: evaluate.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/test_%: test_%.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
check: $(OUT)/test_roles $(OUT)/test_world $(OUT)/test_query $(OUT)/test_recall
	$(OUT)/test_roles
	$(OUT)/test_world
	$(OUT)/test_query
	$(OUT)/test_recall
$(OUT)/experience: experience.cpp $(ENV) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -pthread -o $@
$(OUT)/check_%: check_%.cpp $(CORE) $(ENV) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -pthread -o $@
examples: all $(OUT)/experience $(OUT)/check_motion $(OUT)/check_stream

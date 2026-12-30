CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
OUT ?= ../../runs/world
CORE = command.h query.h world.h io.h parts.h state.h discover.h relation.h roles.h edits.h recall.h ahead.h events.h role_tree.h transfer.h language.h reader.h distilled.h partition.h ../context/mass.h
CORE += $(wildcard grow/*.h) $(wildcard jepa/*.h)
ENV = sensors.h $(wildcard ../v1/*.h)

.PHONY: all check examples
all: $(OUT)/world $(OUT)/evaluate $(OUT)/evaluate_ahead $(OUT)/evaluate_events $(OUT)/evaluate_transfer $(OUT)/evaluate_language $(OUT)/evaluate_distill
$(OUT):
	mkdir -p $@
$(OUT)/world: main.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/evaluate: evaluate.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/evaluate_ahead: evaluate_ahead.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/evaluate_events: evaluate_events.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/evaluate_transfer: evaluate_transfer.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/evaluate_distill: evaluate_distill.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/evaluate_language: evaluate_language.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/test_%: test_%.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
check: $(OUT)/test_roles $(OUT)/test_world $(OUT)/test_query $(OUT)/test_recall $(OUT)/test_ahead $(OUT)/test_events $(OUT)/test_transfer $(OUT)/test_language $(OUT)/test_distill
	$(OUT)/test_roles
	$(OUT)/test_world
	$(OUT)/test_query
	$(OUT)/test_recall
	$(OUT)/test_ahead
	$(OUT)/test_events
	$(OUT)/test_transfer
	$(OUT)/test_language
	$(OUT)/test_distill

# The grow command uses Linux checkpoint and resource controls.
GROW_TESTS = $(addprefix $(OUT)/grow_test_,law checkpoint noise views watch model paths monitor)
.PHONY: grow-check migration-check
$(OUT)/grow_test_%: grow/test_%.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
grow-check: $(OUT)/world $(GROW_TESTS)
	set -e; for test in $(GROW_TESTS); do "$$test"; done
	python3 -B grow/test_stream.py
	python3 -B grow/test_continuous.py
	python3 -B grow/test_cli.py "$(abspath $(OUT))/world"
migration-check: $(OUT)/world
	test -n "$(OLD_WORLD)"
	python3 -B grow/test_migration.py "$(abspath $(OLD_WORLD))" "$(abspath $(OUT))/world"
	python3 -B grow/test_continuation.py "$(abspath $(OLD_WORLD))" "$(abspath $(OUT))/world"
ifeq ($(shell uname -s),Linux)
check: grow-check jepa-check
endif

JEPA_TESTS = $(addprefix $(OUT)/jepa_test_,encoder predictor readout metric)
.PHONY: jepa-check
$(OUT)/jepa_test_%: jepa/test_%.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
jepa-check: $(OUT)/world $(JEPA_TESTS)
	set -e; for test in $(JEPA_TESTS); do "$$test"; done
	python3 -B jepa/test_tape.py
	python3 -B jepa/test_run.py
	python3 -B jepa/test_cli.py "$(abspath $(OUT))/world"

$(OUT)/experience: experience.cpp $(ENV) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -pthread -o $@
$(OUT)/check_%: check_%.cpp $(CORE) $(ENV) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -pthread -o $@
examples: all $(OUT)/experience $(OUT)/check_motion $(OUT)/check_stream $(OUT)/check_ahead $(OUT)/check_events $(OUT)/check_symbols

# 166 is a removable decision over the existing reader. No private inputs here.
.PHONY: evidence-check
$(OUT)/trace: evidence/trace.cpp evidence/trace.h $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/test_trace: evidence/test_trace.cpp evidence/trace.h $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
$(OUT)/forest: evidence/forest.cpp $(CORE) | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@
evidence-check: $(OUT)/test_distill $(OUT)/trace $(OUT)/test_trace $(OUT)/forest
	$(OUT)/test_distill
	$(OUT)/test_trace
	FOREST_EXE="$(abspath $(OUT))/forest" python3 -B -m unittest discover -s evidence -p 'test_*.py'

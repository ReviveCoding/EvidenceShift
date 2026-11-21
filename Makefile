PYTHON ?= python3
KERNEL := es_run38/cache/borrow.so
POLICY_KERNEL := es_run38/cache/policy_tree.so
EULER_KERNEL := es_standard/work/progpy_euler.so

.PHONY: check ci
check: $(KERNEL) $(POLICY_KERNEL) $(EULER_KERNEL)
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) tools/check_primary.py

ci: check
	git ls-files -z -- '*.py' | xargs -0 $(PYTHON) -m py_compile

$(KERNEL): es_run38/src/borrowing.cpp
$(POLICY_KERNEL): es_run38/src/policy_tree.cpp
$(EULER_KERNEL): es_standard/src/progpy_euler.cpp

$(KERNEL) $(POLICY_KERNEL) $(EULER_KERNEL):
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 -std=c++17 -fPIC -shared $< -o $@

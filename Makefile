PYTHON ?= python3
KERNEL := es_run38/cache/borrow.so

.PHONY: check
check: $(KERNEL)
	$(PYTHON) -m unittest discover -s tests
	$(PYTHON) tools/check_primary.py

$(KERNEL): es_run38/src/borrowing.cpp
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 -std=c++17 -fPIC -shared $< -o $@

CXX ?= g++
CXXFLAGS ?= -std=gnu++17 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer
STACKFLOW_DIR := ..
TEST_SRC := StackFlowUtil_test.cpp
UTIL_SRC := $(STACKFLOW_DIR)/StackFlowUtil.cpp
TARGET := StackFlowUtil_test

.PHONY: all test clean

all: $(TARGET)

$(TARGET): $(TEST_SRC) $(UTIL_SRC)
	$(CXX) $(CXXFLAGS) -ffunction-sections -fdata-sections -Wl,--gc-sections \
		-I$(STACKFLOW_DIR) $(UTIL_SRC) $(TEST_SRC) -lpthread -o $@

test: $(TARGET)
	ASAN_OPTIONS=detect_leaks=0 ./$(TARGET)

clean:
	rm -f $(TARGET)

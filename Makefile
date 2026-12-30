# Compiler configuration
CXX       := g++-16
CXXFLAGS  := -std=c++26 -O3 -freflection --param=max-inline-insns-single=1000 --param=large-function-insns=10000 --param=large-function-growth=500 --param=max-inline-insns-auto=500 -Wall -Wextra -march=graniterapids -MMD -MP -fno-stack-protector
SAN_FLAGS ?= -fsanitize=address,undefined -fno-omit-frame-pointer
SDE       := ~/sde/sde64
BUILD_DIR := /tmp/lob_build

APP_DIR   := $(BUILD_DIR)/app
TEST_DIR  := $(BUILD_DIR)/test
PROF_DIR  := $(BUILD_DIR)/profile

APP_BIN   := $(APP_DIR)/app
TEST_BIN  := $(TEST_DIR)/test
PROF_BIN  := $(PROF_DIR)/profile
PATTERN   ?=

SRCS      := $(wildcard *.cpp)
APP_OBJS  := $(SRCS:%.cpp=$(APP_DIR)/%.o)
TEST_OBJS := $(SRCS:%.cpp=$(TEST_DIR)/%.o)
PROF_OBJS := $(SRCS:%.cpp=$(PROF_DIR)/%.o)

all: $(APP_BIN)

$(APP_BIN): $(APP_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(APP_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_BIN): $(TEST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(TEST_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -DTEST -c $< -o $@

$(PROF_BIN): $(PROF_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(PROF_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -DPROFILE -c $< -o $@

# Build and run test suite under Intel SDE
test: $(TEST_BIN)
	$(SDE) -gnr -ptr-check -- $(TEST_BIN)

# Build and run test suite with ASan/UBSan
test-san: BUILD_DIR := /tmp/lob_build_san
test-san: CXXFLAGS += $(SAN_FLAGS)
test-san: test

# Build and run MCA profiler
profile: $(PROF_BIN)
	SDE="$(SDE)" $(if $(PATTERN),PATTERN="$(PATTERN)") SDE=$(SDE) python3 sde_mca.py $(PROF_BIN)

clean:
	rm -rf /tmp/lob_build /tmp/lob_build_san

-include $(APP_OBJS:.o=.d) $(TEST_OBJS:.o=.d) $(PROF_OBJS:.o=.d)

.PHONY: all clean test test-san profile

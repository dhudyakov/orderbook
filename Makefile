# Compiler configuration
CXX       := g++-16
CXXFLAGS  := -std=c++26 -O3 -freflection --param=max-inline-insns-single=1000 --param=large-function-insns=10000 --param=large-function-growth=500  --param=max-inline-insns-auto=500 -Wall -Wextra -march=graniterapids -MMD -MP -fno-stack-protector
SDE       := ~/sde/sde64
BUILD_DIR := /tmp/lob_build

# Target executable name
TARGET    := $(BUILD_DIR)/test

# Source definitions
SRCS      := $(wildcard *.cpp)
OBJS      := $(SRCS:%.cpp=$(BUILD_DIR)/%.o)
DEPS      := $(SRCS:%.cpp=$(BUILD_DIR)/%.d)

# Default compilation rule
all: $(TARGET)

# Link the executable (default GNU ld.bfd on native /tmp)
$(TARGET): $(OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $^

# Compile source files to object files
$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Clean temporary build and binary artifacts
clean:
	rm -rf $(BUILD_DIR)

run: all
	$(SDE) -gnr -ptr-check -- $(TARGET)

san: BUILD_DIR := /tmp/lob_build_san
san: CXXFLAGS += $(SAN_FLAGS)
san: all

run-san: BUILD_DIR := /tmp/lob_build_san
run-san: CXXFLAGS += $(SAN_FLAGS)
run-san: run

-include $(DEPS)

.PHONY: all clean run san run-san

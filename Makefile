# Compiler configuration
CXX      := g++-16
CXXFLAGS := -std=c++26  -O3 -Wall -Wextra -march=graniterapids -MMD -MP -fno-stack-protector
SDE      := ~/sde/sde64

# Target executable name
TARGET   := test

# Source definitions
SRCS     := $(wildcard *.cpp)
OBJS     := $(SRCS:.cpp=.o)
DEPS     := $(SRCS:.cpp=.d) 

# Default compilation rule
all: $(TARGET)

# Link the executable
$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(OBJS)

# Compile source files to object files
%.o: %.cpp 
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Clean temporary build and binary artifacts
clean:
	rm -f $(OBJS) $(TARGET) $(DEPS)

run: all
	$(SDE)  -gnr  -- ./$(TARGET)

-include $(DEPS)

.PHONY: all clean run

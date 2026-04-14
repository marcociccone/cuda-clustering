# Simple standalone Makefile (replaces the old cutil/common.mk dependency).
# Requires: nvcc, GLEW, freeglut.

EXECUTABLE := meanshift
SRC        := meanshift1.cu

NVCC       ?= nvcc
NVCCFLAGS  ?= -O2 -std=c++11
LIBS       := -lGL -lGLU -lglut -lGLEW -lcuda

all: $(EXECUTABLE)

$(EXECUTABLE): $(SRC)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LIBS)

clean:
	rm -f $(EXECUTABLE) output.txt

.PHONY: all clean

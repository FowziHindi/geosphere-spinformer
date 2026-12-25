CXX := g++
CXXFLAGS := -O3 -march=native -mavx2 -mfma -mf16c -pthread -std=c++20 -Wall -Wextra

ifeq ($(OS),Windows_NT)
  TARGET := geosphere_stream_v2.exe
  LDFLAGS := -static
else
  TARGET := geosphere_stream_v2
  LDFLAGS :=
endif

all: $(TARGET)

$(TARGET): geosphere_stream_v2.cpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< -o $@

clean:
	rm -f geosphere_stream_v2 geosphere_stream_v2.exe

.PHONY: all clean

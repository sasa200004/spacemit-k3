CC ?= gcc
CFLAGS ?= -O3 -std=gnu11 -Wall -Wextra -Wpedantic

.PHONY: all k3 test clean

all: build/ozaki_ime_probe

k3:
	@mkdir -p build
	$(CC) $(CFLAGS) -march=rv64gcv -fno-tree-vectorize -fno-tree-slp-vectorize \
		probe/ozaki_ime_probe.c -o build/ozaki_ime_probe

build/ozaki_ime_probe: probe/ozaki_ime_probe.c
	@mkdir -p build
	$(CC) $(CFLAGS) $< -o $@

test: build/ozaki_ime_probe
	./build/ozaki_ime_probe --no-benchmark
	python3 -m unittest discover -s tests -v

clean:
	rm -rf build

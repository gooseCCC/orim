CMAKE ?= cmake
BUILD_DIR ?= build
JOBS ?= 8
RELEASE_FLAGS ?= -O3 -DNDEBUG

.PHONY: all configure build help

all: build

configure:
	$(CMAKE) -S . -B "$(BUILD_DIR)" \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_CXX_FLAGS_RELEASE="$(RELEASE_FLAGS)" \
		-DBUILD_TESTING=OFF

build: configure
	$(CMAKE) --build "$(BUILD_DIR)" --parallel "$(JOBS)"

help:
	@printf '%s\n' \
		'make                  Build production binaries with -O3 -DNDEBUG (tests disabled)' \
		'make JOBS=16          Override the default parallelism (8)' \
		'make BUILD_DIR=build2 Use another build directory'

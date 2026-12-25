#!/usr/bin/env bash
# Keep Homebrew CMake, but let Ubuntu GCC find its own linker and OpenMP runtime.
if [[ $(command -v cmake) == /home/linuxbrew/.linuxbrew/* ]]; then
    export PATH="$(dirname "$(readlink -f "$(command -v cmake)")"):/usr/bin:$PATH"
fi

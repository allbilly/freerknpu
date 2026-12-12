#pragma once
#include "freerknpu.h"
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <sys/file.h>
#if defined(__aarch64__) && defined(_OPENMP)
#define FREERKNPU_PARALLEL 1
inline void sync_lines(char * ptr, uint32_t bytes, bool to_device) {
    for (uint32_t i = 0; i < bytes; i += 64) {
        if (to_device) asm volatile("dc cvac, %0" :: "r"(ptr + i) : "memory");
        else asm volatile("dc civac, %0" :: "r"(ptr + i) : "memory");
    }
    asm volatile("dsb sy" ::: "memory");
}
#endif
template<class F> void transfer(uint32_t count, F copy) {
#ifdef FREERKNPU_PARALLEL
    #pragma omp parallel for num_threads(4)
#endif
    for (uint32_t i = 0; i < count; ++i) copy(i);
}
struct buffer {
    void * ptr = nullptr; uint64_t object = 0;
    uint32_t handle = 0, dma = 0, size = 0, active_bytes = 0, clean_bytes = 0;
};
struct freerknpu_weight {
    freerknpu_device * dev = nullptr; buffer packed;
    uint32_t n = 0, k = 0; freerknpu_weight * next = nullptr;
};
struct freerknpu_device {
    int fd; bool rocket, lock_per_call, failed = false, submit_failed = false;
    std::mutex lock{};
    buffer a{}, w{}, c{}, commands{}, task{};
    std::array<uint32_t, 6> vendor_key{};
    freerknpu_weight * weights = nullptr;
    int release(buffer & b);
    int reserve(buffer & b, uint32_t bytes);
    int sync(const buffer & b, bool to_device);
    int run(const buffer & wbuf, uint32_t body_words, uint32_t tasks);
    int submit(uint32_t body_words, uint32_t tasks);
};

#pragma once
#include "freerknpu.h"
#include <mutex>

struct buffer {
    void * ptr = nullptr;
    uint64_t object = 0;
    uint32_t handle = 0;
    uint32_t dma = 0;
    uint32_t size = 0;
};

struct freerknpu_weight {
    freerknpu_device * dev = nullptr;
    buffer packed;
    uint32_t n = 0;
    uint32_t k = 0;
    freerknpu_weight * next = nullptr;
};

struct freerknpu_device {
    int fd;
    bool rocket;
    bool failed = false;
    bool submit_failed = false;
    std::mutex lock;
    buffer a, w, c, commands, task;
    freerknpu_weight * weights = nullptr;

    int release(buffer & b);
    int reserve(buffer & b, uint32_t bytes);
    int sync(const buffer & b, bool to_device);
    int run(const buffer & wbuf, uint32_t body_words, bool sync_weight);
};

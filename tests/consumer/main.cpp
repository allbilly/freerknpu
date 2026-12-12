#include <freerknpu.h>

#include <cerrno>

int main() {
    return freerknpu_open(nullptr, nullptr) == -EINVAL ? 0 : 1;
}

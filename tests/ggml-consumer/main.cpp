#include <ggml-freerknpu.h>

int main() {
    return ggml_backend_freerknpu_reg() == nullptr;
}

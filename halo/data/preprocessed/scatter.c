#include <stdint.h>
#include <string.h>

void scatter(const uint32_t *src, const intptr_t *rows, const int32_t *offsets,
             int32_t *dest, size_t n, size_t width) {
    for (size_t i = 0; i < n; ++i) {
        intptr_t j = rows[i];
        memcpy(dest + offsets[j], src + i * width, sizeof(*src) * (offsets[j + 1] - offsets[j]));
    }
}

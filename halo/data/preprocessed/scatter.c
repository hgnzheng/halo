#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void scatter(const uint32_t *src, const intptr_t *rows, const int32_t *offsets,
             int32_t *dest, size_t n, size_t width) {
    for (size_t i = 0; i < n; ++i) {
        intptr_t j = rows[i];
        memcpy(dest + offsets[j], src + i * width, sizeof(*src) * (offsets[j + 1] - offsets[j]));
    }
}

/* Keep the free bins sorted by (space, insertion order). Lower bound takes
 * the oldest bin with the smallest adequate space. Upper bound reinserts
 * the updated bin behind peers. The caller supplies one bounded map block. */
struct gap {
    int32_t space, bin;
};

int32_t plan(const int32_t *lengths, const int64_t *order, int32_t n,
             int32_t capacity, int32_t *indices, int32_t *bounds) {
    struct gap *free_bins = malloc((size_t)n * sizeof(*free_bins));
    int32_t *slot = malloc((size_t)n * sizeof(*slot));
    int32_t bins = 0, count = 0, used = 0;
    if (!free_bins || !slot) {
        free(slot);
        free(free_bins);
        return -1;
    }
    for (; used < n; ++used) {
        if (order[used] < 0 || order[used] >= n ||
            lengths[order[used]] < 0 || lengths[order[used]] > capacity) {
            free(slot);
            free(free_bins);
            return -2;
        }
        int32_t len = lengths[order[used]];
        if (len == 0) break;
        int32_t lo = 0, hi = count;
        while (lo < hi) {
            int32_t mid = lo + (hi - lo) / 2;
            if (free_bins[mid].space < len) lo = mid + 1;
            else hi = mid;
        }
        struct gap g;
        if (lo == count) {
            g = (struct gap){capacity, bins++};
        } else {
            g = free_bins[lo];
            --count;
            memmove(free_bins + lo, free_bins + lo + 1, (count - lo) * sizeof(*free_bins));
        }
        slot[used] = g.bin;
        ++bounds[g.bin + 1];
        g.space -= len;
        if (g.space) {
            lo = 0;
            hi = count;
            while (lo < hi) {
                int32_t mid = lo + (hi - lo) / 2;
                if (free_bins[mid].space <= g.space) lo = mid + 1;
                else hi = mid;
            }
            memmove(free_bins + lo + 1, free_bins + lo, (count - lo) * sizeof(*free_bins));
            free_bins[lo] = g;
            ++count;
        }
    }
    for (int32_t i = 1; i <= bins; ++i) bounds[i] += bounds[i - 1];
    /* Traverse in reverse so each bin retains the input sort order. */
    for (int32_t i = used; i-- > 0;) indices[--bounds[slot[i] + 1]] = (int32_t)order[i];
    memmove(bounds, bounds + 1, bins * sizeof(*bounds));
    bounds[bins] = used;
    free(slot);
    free(free_bins);
    return bins;
}

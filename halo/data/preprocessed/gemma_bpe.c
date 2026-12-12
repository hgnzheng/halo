/* BPE for segments that no vocabulary entry can cross. Segments that
 * require byte fallback or added-token matching are returned to HF. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef struct {
    uint64_t pair;
    int32_t rank, merged;
} Rule;

static uint64_t pair_key(int32_t a, int32_t b) {
    return (((uint64_t)(uint32_t)a << 32) | (uint32_t)b) + 1;
}

static size_t slot(const Rule *rules, size_t mask, uint64_t key) {
    uint64_t hash = (key ^ (key >> 29)) * UINT64_C(0x9e3779b97f4a7c15);
    size_t i = (hash ^ (hash >> 32)) & mask;
    while (rules[i].pair && rules[i].pair != key)
        i = (i + 1) & mask;
    return i;
}

void build_rules(Rule *rules, size_t mask, const int32_t *triples, int n) {
    for (int rank = 0; rank < n; ++rank, triples += 3) {
        uint64_t key = pair_key(triples[0], triples[1]);
        rules[slot(rules, mask, key)] = (Rule){key, rank, triples[2]};
    }
}

enum { MAX_SYMBOLS = 128, CACHE_SIZE = 16384 };
typedef struct {
    const unsigned char *text;
    int bytes, start, count;
} Entry;

/* Input is a valid UTF-8 Arrow string. The caller maps U+0020 to the
 * tokenizer's replacement marker in the initial-symbol table. */
static int segment(const unsigned char *s, const unsigned char *end,
                   const int32_t *initial, const Rule *rules, size_t mask, int32_t *out) {
    int count = 0;
    while (s < end) {
        unsigned c = *s++;
        if (c >= 128) {
            int tail = c < 224 ? 1 : c < 240 ? 2 : 3;
            c &= 0x7f >> (tail + 1);
            if (end - s < tail)
                return -1;
            while (tail--)
                c = (c << 6) | (*s++ & 63);
        }
        if (c > 0x10ffff || initial[c] < 0 || count == MAX_SYMBOLS)
            return -1;
        out[count++] = initial[c];
    }
    /* Select the lowest rank, then the leftmost pair, as tokenizers does.
     * Only short, uncached segments reach this loop. */
    while (count > 1) {
        int best = INT_MAX, pos = 0, merged = 0;
        for (int i = 0; i < count - 1; ++i) {
            uint64_t key = pair_key(out[i], out[i + 1]);
            Rule r = rules[slot(rules, mask, key)];
            if (r.pair && r.rank < best) {
                best = r.rank;
                pos = i;
                merged = r.merged;
            }
        }
        if (best == INT_MAX)
            break;
        out[pos] = merged;
        --count;
        memmove(out + pos + 1, out + pos + 2, (size_t)(count - pos - 1) * sizeof(*out));
    }
    return count;
}

/* Record (output index, input start, input end) for each segment HF must
 * expand. A deferred segment occupies one ID, within the byte-length allocation. */
int encode_rows(const unsigned char *data, const int32_t *starts, int rows,
                const int32_t *initial, const unsigned char *left,
                const unsigned char *special, const Rule *rules, size_t mask,
                int32_t *ids, int32_t *offsets, int32_t *missing, int capacity) {
    Entry *cache = calloc(CACHE_SIZE, sizeof(*cache));
    if (!cache)
        return -1;
    int used = 0, misses = 0;
    offsets[0] = 0;
    for (int row = 0; row < rows; ++row) {
        const unsigned char *s = data + starts[row], *end = data + starts[row + 1];
        while (s < end) {
            const unsigned char *p = s;
            uint32_t hash = 2166136261u;
            int check_special = 0;
            do {
                check_special |= special[*p];
                hash = (hash ^ *p++) * 16777619u;
            } while (p < end && !(*p == ' ' && left[p[-1]]));
            int len = (int)(p - s);
            Entry *e = &cache[hash & (CACHE_SIZE - 1)];
            if (e->text && e->bytes == len && !memcmp(e->text, s, (size_t)len)) {
                memcpy(ids + used, ids + e->start, (size_t)e->count * sizeof(*ids));
                used += e->count;
            } else {
                int n = check_special ? -1 : segment(s, p, initial, rules, mask, ids + used);
                if (n < 0) {
                    if (misses == capacity) {
                        free(cache);
                        return -2;
                    }
                    missing[3 * (size_t)misses] = used;
                    missing[3 * (size_t)misses + 1] = (int)(s - data);
                    missing[3 * (size_t)misses + 2] = (int)(p - data);
                    ++misses;
                    ids[used++] = -1;
                    s = p;
                    continue;
                }
                *e = (Entry){s, len, used, n};
                used += n;
            }
            s = p;
        }
        offsets[row + 1] = used;
    }
    free(cache);
    return misses;
}

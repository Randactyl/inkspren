#pragma once
#include <stdint.h>

namespace ink_routed_q4 {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_Q4_INLINE __host__ __device__ __forceinline__
#else
#define INK_Q4_INLINE inline
#endif

struct ScaleMin { uint32_t scale, min; };

INK_Q4_INLINE ScaleMin scale_min(const uint8_t *scales, uint32_t group) {
    if (group < 4) return {scales[group] & 63u, scales[group + 4] & 63u};
    return {(scales[group + 4] & 15u) | ((scales[group - 4] >> 6) << 4),
            uint32_t(scales[group + 4] >> 4) | (uint32_t(scales[group] >> 6) << 4)};
}

// scale_min over the scales held as words: s[0..3] = scales[0..3], [4..7], [8..11].
INK_Q4_INLINE ScaleMin scale_min(const uint32_t (&s)[3], uint32_t group) {
    const auto byte = [&](uint32_t word, uint32_t i) { return (s[word] >> (8 * i)) & 255u; };
    if (group < 4) return {byte(0, group) & 63u, byte(1, group) & 63u};
    const uint32_t i = group - 4;
    return {(byte(2, i) & 15u) | ((byte(0, i) >> 6) << 4), (byte(2, i) >> 4) | ((byte(1, i) >> 6) << 4)};
}

INK_Q4_INLINE uint32_t nibble_word(const uint8_t *qs, uint32_t group, uint32_t word) {
    const uint8_t *p = qs + (group / 2) * 32 + 4 * word;
    uint32_t packed = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
        | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return (packed >> (4 * (group % 2))) & 0x0f0f0f0fu;
}
#undef INK_Q4_INLINE
} // namespace ink_routed_q4

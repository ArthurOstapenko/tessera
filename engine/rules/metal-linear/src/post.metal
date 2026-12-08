#include <metal_stdlib>
using namespace metal;

static inline float ml_post(float v, uint post, float s0, float s1, float ov) {
    if (post == 1u) return tanh(clamp(v, -10.0f, 10.0f));
    if (post == 2u) return 1.0f / (1.0f + exp(-v));
    if (post == 3u) return (1.0f / (1.0f + exp(-v))) * ov;
    if (post == 4u) return tanh(clamp(v, -10.0f, 10.0f)) * ov;
    if (post == 5u) {
        float x = v * s0;
        return x / (1.0f + exp(-x));
    }
    if (post == 6u) return (1.0f / (1.0f + exp(-(v * s0)))) * s1;
    if (post == 7u) return (v / (1.0f + exp(-v))) * ov;
    if (post == 8u) return v + ov;
    if (post == 9u) return v * ov;
    return v;
}

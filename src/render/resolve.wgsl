// Resolves the multisampled picture into its final pixels.
//
// The hardware resolve averages each pixel's own few samples. A stripe of
// paint thinner than a pixel then lights a varying handful of them, so as
// the paint drifts the stripe breaks into dots that crawl ("static"). Here
// every pixel instead gathers the samples of its 3x3 neighbourhood, each
// weighted by a smooth filter at its true position, which turns those few
// hits into a steady fraction. The weights are worked out once on the CPU.

struct Weights {
    // [dy][dx][sample] for dy, dx in -1..=1, packed four to a vector.
    w: array<vec4<f32>, 36>,
};

@group(0) @binding(0) var picture: texture_multisampled_2d<f32>;
@group(0) @binding(1) var<uniform> weights: Weights;

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // One triangle over the whole target: (-1, 1), (3, 1), (-1, -3).
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let n = i32(textureNumSamples(picture));
    let last = vec2<i32>(textureDimensions(picture)) - 1;
    let p = vec2<i32>(pos.xy);
    var acc = vec3<f32>(0.0);
    var k = 0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = clamp(p + vec2<i32>(dx, dy), vec2<i32>(0), last);
            for (var s = 0; s < n; s++) {
                // Loads of an sRGB picture come back in linear light.
                acc += weights.w[k / 4][k % 4] * textureLoad(picture, q, s).rgb;
                k++;
            }
        }
    }
    return vec4<f32>(acc, 1.0);
}

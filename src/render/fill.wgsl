// Stencil-and-cover fill of the floating films, in painter's order.
//
// Every contour lives in one storage buffer of points. A region's outline is
// cut into chunks of 64 consecutive points; each chunk is fanned from its
// first point, and the chunk starts form a "skeleton" polygon that is fanned
// from point 0. Each triangle inverts the stencil's low bit, so after all of
// them a pixel is odd exactly when it lies inside the outline (the chords
// between chunk starts cancel out). The cover pass then paints the region's
// bounding box where the stencil is set. For a pigmented film, quads laid
// just inside each edge then darken the margin, clipped to the stencil, and
// a last pass clears the stencil for the next region.
//
// The fill's grain and pinholes are looked up in "texture space": the
// material map tells, for every point of the bath, where its bit of surface
// started out, so the grain rides and stretches with the paint.

const CHUNK: u32 = 64u;
// How much the grain moves the colour toward the dense colour and back.
const GRAIN: f32 = 2.2;
// Grain scale of the finest octave, cm of texture space.
const GRAIN_CELL: f32 = 0.022;
// Pinhole cell size, cm of texture space.
const HOLE_CELL: f32 = 0.09;

struct View {
    // clip = p * xform.xy + xform.zw
    xform: vec4<f32>,
    // material map: nodes across, nodes down (0: at rest), node spacing (cm)
    mat: vec4<f32>,
    // pixels per cm, sheen strength, edge width (cm)
    look: vec4<f32>,
};

struct Region {
    start: u32,
    n: u32,
    chunks: u32,
    // +1 when the inside lies to the left of the outline's direction
    orient: f32,
    colour: vec4<f32>,
    // colour where the pigment lies thicker
    dense: vec4<f32>,
    // min.x, min.y, max.x, max.y in tray cm
    bbox: vec4<f32>,
    // grain, pinholes, edge strength
    look: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> pts: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> regions: array<Region>;
@group(0) @binding(3) var<storage, read> material: array<vec2<f32>>;

fn to_clip(p: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(p * view.xform.xy + view.xform.zw, 0.0, 1.0);
}

@vertex
fn vs_stencil(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4<f32> {
    let r = regions[ii];
    let tri = vi / 3u;
    let corner = vi % 3u;
    var idx = 0u;
    if tri < r.n {
        // Chunk fan: (chunk start, p[j], p[j+1]).
        let j = tri;
        if corner == 0u {
            idx = (j / CHUNK) * CHUNK;
        } else if corner == 1u {
            idx = j;
        } else {
            idx = (j + 1u) % r.n;
        }
    } else {
        // Skeleton fan: (p[0], s[k], s[k+1]) with s[k] = p[k * CHUNK].
        let k = tri - r.n;
        if corner == 0u {
            idx = 0u;
        } else if corner == 1u {
            idx = k * CHUNK;
        } else {
            idx = ((k + 1u) % r.chunks) * CHUNK;
        }
    }
    return to_clip(pts[r.start + idx]);
}

@fragment
fn fs_stencil() -> @location(0) vec4<f32> {
    // Colour writes are masked off; only the stencil changes.
    return vec4<f32>(0.0);
}

struct CoverOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) tray: vec2<f32>,
    @location(1) @interpolate(flat) colour: vec4<f32>,
    @location(2) @interpolate(flat) dense: vec4<f32>,
    @location(3) @interpolate(flat) look: vec4<f32>,
};

@vertex
fn vs_cover(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> CoverOut {
    let r = regions[ii];
    let b = r.bbox;
    // Two triangles: 0 1 2, 2 1 3 over corners (min,min) (max,min) (min,max) (max,max).
    var corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let c = corner[vi];
    let x = select(b.x, b.z, (c & 1u) != 0u);
    let y = select(b.y, b.w, (c & 2u) != 0u);
    var out: CoverOut;
    out.pos = to_clip(vec2<f32>(x, y));
    out.tray = vec2<f32>(x, y);
    out.colour = r.colour;
    out.dense = r.dense;
    out.look = r.look;
    return out;
}

@fragment
fn fs_flat(in: CoverOut) -> @location(0) vec4<f32> {
    return vec4<f32>(lit(in.colour.rgb, in.tray), in.colour.a);
}

// Texture-space point of the surface now at tray point `p`.
fn material_at(p: vec2<f32>) -> vec2<f32> {
    let nx = u32(view.mat.x);
    let ny = u32(view.mat.y);
    if nx < 2u || ny < 2u {
        return p;
    }
    let g = clamp(p / view.mat.z, vec2<f32>(0.0), vec2<f32>(f32(nx - 1u), f32(ny - 1u)) - 1e-3);
    let i = u32(g.x);
    let j = u32(g.y);
    let f = g - vec2<f32>(f32(i), f32(j));
    let k = j * nx + i;
    let a = mix(material[k], material[k + 1u], f.x);
    let b = mix(material[k + nx], material[k + nx + 1u], f.x);
    return mix(a, b, f.y);
}

fn hash(p: vec2<i32>) -> u32 {
    var h = (bitcast<u32>(p.x) * 0x8da6b343u) ^ (bitcast<u32>(p.y) * 0xd8163841u);
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    return h ^ (h >> 15u);
}

fn rnd(p: vec2<i32>) -> f32 {
    return f32(hash(p) >> 8u) / 16777216.0;
}

// Smooth value noise in [-1, 1] with features about one unit across.
fn vnoise(x: vec2<f32>) -> f32 {
    let fl = floor(x);
    let i = vec2<i32>(fl);
    let f = x - fl;
    let u = f * f * (3.0 - 2.0 * f);
    let a = rnd(i);
    let b = rnd(i + vec2<i32>(1, 0));
    let c = rnd(i + vec2<i32>(0, 1));
    let d = rnd(i + vec2<i32>(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 2.0 - 1.0;
}

// Pigment grain at texture point `t`, about [-1, 1]. Octaves finer than a
// couple of pixels (`fw` is the pixel's footprint in texture cm) fade out
// rather than shimmer.
fn grain(t: vec2<f32>, fw: f32) -> f32 {
    var g = 0.0;
    var s = GRAIN_CELL;
    var w = 1.0;
    for (var o = 0; o < 3; o++) {
        let vis = 1.0 - smoothstep(0.35, 0.9, fw / s);
        g += w * vis * vnoise(t / s + vec2<f32>(f32(o) * 17.31, f32(o) * -9.17));
        s *= 2.3;
        w *= 0.8;
    }
    return g * 0.55;
}

// How much of the pixel at texture point `t` is a hole in the film, for a
// film whose pinhole `amount` is 0..1.
fn pinholes(t: vec2<f32>, amount: f32, fw: f32) -> f32 {
    let x = t / HOLE_CELL;
    let fl = floor(x);
    let i = vec2<i32>(fl);
    let aa = 0.6 * fw / HOLE_CELL;
    var cov = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let c = i + vec2<i32>(dx, dy);
            let h = hash(c + vec2<i32>(7919, 104729));
            let pick = f32(h & 0xffffu) / 65535.0;
            let centre = vec2<f32>(c) + vec2<f32>(f32((h >> 16u) & 0xffu), f32(h >> 24u)) / 255.0;
            let rad = 0.12 + 0.26 * rnd(c + vec2<i32>(-331, 577));
            let inside = 1.0 - smoothstep(rad - aa, rad + aa, length(x - centre));
            cov = max(cov, select(0.0, inside, pick < amount));
        }
    }
    // Holes well under a pixel show as their average cover.
    let mean = amount * 0.24;
    return mix(cov, mean, smoothstep(0.2, 0.5, fw / HOLE_CELL));
}

@fragment
fn fs_cover(in: CoverOut) -> @location(0) vec4<f32> {
    let t = material_at(in.tray);
    let fw = max(length(dpdx(t)), length(dpdy(t))) + 1e-6;
    var c = in.colour.rgb;
    c += GRAIN * in.look.x * grain(t, fw) * (in.dense.rgb - c);
    // A pinhole shows what the film floats on: the bath, or the paper.
    c = mix(c, regions[1].colour.rgb, pinholes(t, in.look.y, fw));
    return vec4<f32>(lit(max(c, vec3<f32>(0.0)), in.tray), 1.0);
}

struct EdgeOut {
    @builtin(position) pos: vec4<f32>,
    // 0 on the outline, 1 at the edge band's inner side
    @location(0) across: f32,
    @location(1) @interpolate(flat) colour: vec4<f32>,
    @location(2) tray: vec2<f32>,
};

// One quad per outline segment, laid along its inner side and run past both
// ends so that the bands of neighbouring segments leave no gaps.
@vertex
fn vs_edge(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> EdgeOut {
    let r = regions[ii];
    let seg = vi / 6u;
    var corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let c = corner[vi % 6u];
    let a = pts[r.start + seg];
    let b = pts[r.start + (seg + 1u) % r.n];
    let d = b - a;
    let len = length(d);
    let tang = select(vec2<f32>(1.0, 0.0), d / max(len, 1e-12), len > 1e-9);
    let inward = vec2<f32>(-tang.y, tang.x) * r.orient;
    let w = max(view.look.z, 1.25 / view.look.x);
    let inner = (c & 2u) != 0u;
    var p = select(a - tang * w, b + tang * w, (c & 1u) != 0u);
    p += select(vec2<f32>(0.0), inward * w, inner);
    var out: EdgeOut;
    out.pos = to_clip(p);
    out.across = select(0.0, 1.0, inner);
    out.tray = p;
    // Pigment that gathers at the rim packs deeper still than a grain clump.
    out.colour = vec4<f32>(r.dense.rgb * 0.8, r.look.z);
    return out;
}

@fragment
fn fs_edge(in: EdgeOut) -> @location(0) vec4<f32> {
    let k = 1.0 - clamp(in.across, 0.0, 1.0);
    // Lit like the film beneath, so blending the two gives the lit blend.
    return vec4<f32>(lit(in.colour.rgb, in.tray), in.colour.a * k * sqrt(k));
}

// Light from a window falling on the water: a soft, broad, tilted band, laid
// over everything on the bath. It is worked out here, in float, rather than
// blended on afterwards: its alpha would span only a few 8-bit steps, and on
// a dark film each step shows as a line.
fn lit(c: vec3<f32>, tray: vec2<f32>) -> vec3<f32> {
    if view.look.y <= 0.0 {
        return c;
    }
    let b = regions[1].bbox;
    let uv = (tray - b.xy) / (b.zw - b.xy);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return c;
    }
    let d = uv - vec2<f32>(0.3, 0.28);
    let along = dot(d, vec2<f32>(0.8, -0.6));
    let across = dot(d, vec2<f32>(0.6, 0.8));
    let band = exp(-across * across / (2.0 * 0.06 * 0.06)) * exp(-along * along / (2.0 * 0.32 * 0.32));
    let a = view.look.y * (0.05 * band + 0.02 * (1.0 - uv.y));
    return mix(c, vec3<f32>(1.0, 0.99, 0.96), a);
}

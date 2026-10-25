// Screen-space ambient occlusion: how much of the ambient a point receives,
// estimated from the camera depth the prepass stored, at half the target's
// resolution, and then blurred along each axis with the depth as the guide.
//
// GTAO: Jimenez, Wu, Pesce and Jarabo, "Practical Realtime Strategies for
// Accurate Indirect Occlusion", 2016, equations 5-8. Each slice searches both
// horizons and integrates cosine-weighted visibility with the projected normal,
// following Intel's XeGTAO_MainPass. The distance chain is McGuire, Mara and
// Luebke, "Scalable Ambient Obscurance", HPG 2012, section 2.2: distant taps
// read coarser levels so the twelve samples stay close in memory near a wall.
//
// XeGTAO portions: Copyright (C) 2016-2021, Intel Corporation.
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Five entry points share one vertex stage, one set and one push block:
// `distanceMain` writes level zero of the chain from the camera depth,
// `downsampleMain` each level below from the one above, `occlusionMain` the
// raw estimate, and `blurMain` runs once along X into a second image and once
// along Y back into the first.

// Mirrors `ao.PushConstants`. Both fragment entry points read it whole.
struct AoPushConstants
{
    // One over the extent being written, in texels.
    float2 texel;

    // `AmbientOcclusionReconstruction` in lenore-scene: the view's half extents
    // at unit distance, and the two projection terms that turn a stored depth
    // into a distance.
    float half_width;
    float half_height;
    float depth_scale;
    float depth_offset;

    // World units, and the pixels one of them spans at unit distance at the
    // resolution being written.
    float radius;
    float pixels_per_unit;

    float intensity;

    // The blur's step, one texel along X or along Y.
    float2 direction;

    // The sub-pixel offset the frame's projection carries, in the framebuffer's
    // device coordinates, zero when unjittered.
    float2 jitter;
};

[[vk::push_constant]]
ConstantBuffer<AoPushConstants> ao;

// The camera depth, through a nearest sampler: a filtered depth between a near
// and a far surface is a point on neither. Read by `distanceMain` alone.
[[vk::binding(0, 0)]] Sampler2D depth_map;
// The estimate the blur reads. Unbound by nothing: every set writes all three.
[[vk::binding(1, 0)]] Sampler2D source;
// The distance chain, read by texel and level and never filtered, for the
// same reason as the depth. `downsampleMain` sees one level, the one above
// the level it writes; the estimate and the blur see the whole chain.
[[vk::binding(2, 0)]] Sampler2D distances;

struct Varying
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    // The covering triangle of fullscreen.slang and bloom.slang.
    const float2 uv = float2((index << 1) & 2, index & 2);

    Varying varying;
    varying.uv = uv;
    varying.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return varying;
}

// The distance in front of the eye a stored depth stands for; see
// `Reconstruction.distance`.
float distanceAt(float depth)
{
    return ao.depth_offset / (depth + ao.depth_scale);
}

// What the chain holds where nothing was drawn. Far enough that a tap there
// lies outside any radius, and small enough that its square, which the
// estimate takes, stays finite in single precision.
static const float background_distance = 1.0e18;

// The view-space point under `uv` at distance `d`. Row zero is the top of the
// target, and the camera's matrix carries the Vulkan flip, so the device
// coordinate the projection produced is up-positive at the top: `1 - 2 v`.
// A jittered frame drew each point `ao.jitter` away from where it is, in the
// framebuffer's coordinates, whose y runs the other way; both are undone.
float3 viewPoint(float2 uv, float d)
{
    return float3(
        (uv.x * 2.0 - 1.0 - ao.jitter.x) * d * ao.half_width,
        (1.0 - uv.y * 2.0 + ao.jitter.y) * d * ao.half_height,
        -d);
}

// Jimenez, "Next Generation Post Processing in Call of Duty: Advanced
// Warfare", SIGGRAPH 2014: interleaved gradient noise, a per-pixel angle that
// the blur after this averages out without the pattern of a small tiled
// texture.
float interleavedGradientNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Level zero of the chain: the distance at each half-resolution texel, from
// the one camera depth sample its centre falls on.
[shader("fragment")]
float4 distanceMain(Varying varying) : SV_Target
{
    const float stored = depth_map.SampleLevel(varying.uv, 0.0).r;
    const float d = stored >= 1.0 ? background_distance : distanceAt(stored);
    return float4(d, 0.0, 0.0, 1.0);
}

// One level below another, by the paper's rotated grid subsample (its
// table 1): one of the four texels above, alternating with the position, so
// every value in the chain is a distance something in the scene stands at.
// An average of a near and a far surface is a point on neither.
[shader("fragment")]
float4 downsampleMain(Varying varying) : SV_Target
{
    uint width;
    uint height;
    uint levels;
    distances.GetDimensions(0, width, height, levels);
    const int2 p = int2(varying.position.xy);
    const int2 above = int2(2 * p.x + ((p.y & 1) ^ 1), 2 * p.y + ((p.x & 1) ^ 1));
    const int2 last = int2(int(width), int(height)) - 1;
    return float4(distances.Load(int3(clamp(above, int2(0, 0), last), 0)).r, 0.0, 0.0, 1.0);
}

// How far out on the disk, in texels, a tap moves one level down: the
// paper's q' of equation 9, which it found equivalent anywhere from 2^3 to
// 2^5. As a power of two, so the level is the tap's distance's exponent less
// this.
static const int log_level_step = 3;

// The distance a tap reads, `pixels` out from the point at `uv`, from the
// level of the chain that spacing calls for (equation 10). `base` is level
// zero's extent and `levels` how many the chain has.
float tapDistance(float2 uv, float pixels, int2 base, int levels)
{
    const int level = clamp(int(floor(log2(max(pixels, 1.0)))) - log_level_step, 0, levels - 1);
    const int2 texel = int2(floor(uv * float2(base))) >> level;
    const int2 last = max(base >> level, int2(1, 1)) - 1;
    return distances.Load(int3(clamp(texel, int2(0, 0), last), level)).r;
}

static const uint slice_count = 2;
static const uint steps_per_side = 3;
static const float pi = 3.14159265359;
// XeGTAO.h's default falloff range; the rest of the radius has full weight.
static const float falloff_share = 0.615;

// Below this many pixels the whole disk sits inside the point's own texel and
// the samples would only read the point itself back.
static const float min_disk_pixels = 1.0;

[shader("fragment")]
float4 occlusionMain(Varying varying) : SV_Target
{
    uint width;
    uint height;
    uint levels;
    distances.GetDimensions(0, width, height, levels);
    const int2 base = int2(int(width), int(height));

    const float distance = distances.Load(int3(int2(varying.position.xy), 0)).r;
    // The background, unoccluded.
    if (distance >= background_distance) return float4(1.0, 1.0, 1.0, 1.0);
    const float3 centre = viewPoint(varying.uv, distance);

    // Flat: the normal of the depth itself rather than of the shading, which
    // is what the samples are compared against. Across one of these texels
    // `ddx` runs right (+x) and `ddy` down (-y), so their cross product in
    // this order faces the eye; the flip covers the triangle-pair edges where
    // a derivative straddles two surfaces.
    float3 normal = normalize(cross(ddy(centre), ddx(centre)));
    if (dot(normal, -centre) < 0.0) normal = -normal;

    const float disk = ao.radius * ao.pixels_per_unit / distance;
    if (disk < min_disk_pixels) return float4(1.0, 1.0, 1.0, 1.0);

    const float3 view = normalize(-centre);
    const float noise_slice = interleavedGradientNoise(varying.position.xy);
    const float noise_step = interleavedGradientNoise(varying.position.xy + float2(19.0, 47.0));
    const float falloff_range = ao.radius * falloff_share;
    // XeGTAO's minimum step keeps the rounded offset off the centre texel.
    const float min_step = 1.3 / disk;

    float visibility = 0.0;
    for (uint slice = 0; slice < slice_count; ++slice)
    {
        const float angle = (float(slice) + noise_slice) * pi / float(slice_count);
        const float3 direction = float3(cos(angle), sin(angle), 0.0);
        const float2 screen_direction = float2(direction.x, -direction.y);

        // Paper equation 8, XeGTAO_MainPass: project the normal into the plane
        // of this slice and the view, keeping its length as the slice weight.
        const float3 ortho = direction - dot(direction, view) * view;
        const float3 axis = normalize(cross(ortho, view));
        const float3 projected_normal = normal - axis * dot(normal, axis);
        const float projected_length = length(projected_normal);
        // A normal perpendicular to the slice gives zero cosine weight. The
        // slice still counts in the average; avoid dividing by its zero length.
        if (projected_length < 1.0e-6) continue;
        const float cos_normal = saturate(dot(projected_normal, view) / projected_length);
        const float n = sign(dot(ortho, projected_normal)) * acos(cos_normal);

        // Start at the normal's tangent horizons. Falloff blends each sample's
        // cosine back to this low horizon, as in XeGTAO, before taking the max.
        const float2 low_horizon = float2(cos(n + pi * 0.5), cos(n - pi * 0.5));
        float2 horizon = low_horizon;
        for (uint step = 0; step < steps_per_side; ++step)
        {
            const float step_noise = frac(noise_step + float(slice + step * steps_per_side) * 0.61803398875);
            float s = (float(step) + step_noise) / float(steps_per_side);
            // XeGTAO's default distribution power is two.
            s = s * s + min_step;
            const float pixels = s * disk;
            const float2 offset = round(screen_direction * pixels) * ao.texel;
            for (uint side = 0; side < 2; ++side)
            {
                const float2 uv = varying.uv + (side == 0 ? offset : -offset);
                if (any(uv < 0.0) || any(uv > 1.0)) continue;
                const float tap = tapDistance(uv, pixels, base, int(levels));
                if (tap >= background_distance) continue;
                const float3 delta = viewPoint(uv, tap) - centre;
                const float sample_distance = length(delta);
                if (sample_distance == 0.0) continue;
                const float weight = saturate((ao.radius - sample_distance) / falloff_range);
                const float sample_cos = dot(delta / sample_distance, view);
                horizon[side] = max(horizon[side], lerp(low_horizon[side], sample_cos, weight));
            }
        }

        // Paper equation 7, XeGTAO's iarc0 + iarc1: the analytic inner
        // integral on either side of the view vector, with signed horizons.
        const float h0 = -acos(clamp(horizon.y, -1.0, 1.0));
        const float h1 = acos(clamp(horizon.x, -1.0, 1.0));
        const float sin_normal = sin(n);
        const float arc0 = (cos_normal + 2.0 * h0 * sin_normal - cos(2.0 * h0 - n)) * 0.25;
        const float arc1 = (cos_normal + 2.0 * h1 * sin_normal - cos(2.0 * h1 - n)) * 0.25;
        visibility += projected_length * (arc0 + arc1);
    }

    // XeGTAO's FinalValuePower, with unit intensity leaving the integral as is.
    visibility = pow(saturate(visibility / float(slice_count)), ao.intensity);
    return float4(visibility, visibility, visibility, 1.0);
}

// A Gaussian of nine taps, the centre and four each side, normalized.
static const float blur_weights[5] = { 0.153170, 0.144893, 0.122649, 0.092902, 0.062970 };

// How much farther than the centre, as a share of its distance, a tap may lie
// and still be averaged in. Past it the tap is on another surface, and
// averaging across the edge is what bleeds a crease's darkness onto the wall
// in front of it.
static const float edge_share = 0.1;

[shader("fragment")]
float4 blurMain(Varying varying) : SV_Target
{
    uint width;
    uint height;
    uint levels;
    distances.GetDimensions(0, width, height, levels);
    const int2 last = int2(int(width), int(height)) - 1;
    const int2 pixel = int2(varying.position.xy);

    const float centre_distance = distances.Load(int3(pixel, 0)).r;
    float total = source.SampleLevel(varying.uv, 0.0).r * blur_weights[0];
    float weight = blur_weights[0];

    for (int i = 1; i < 5; ++i)
    {
        for (int side = -1; side <= 1; side += 2)
        {
            const float2 uv = varying.uv + ao.direction * ao.texel * float(i * side);
            const int2 tap = clamp(pixel + int2(ao.direction) * (i * side), int2(0, 0), last);
            const float tap_distance = distances.Load(int3(tap, 0)).r;
            const float similar = saturate(1.0 - abs(tap_distance - centre_distance) / (edge_share * centre_distance));
            const float w = blur_weights[i] * similar;
            total += source.SampleLevel(uv, 0.0).r * w;
            weight += w;
        }
    }

    const float visibility = total / weight;
    return float4(visibility, visibility, visibility, 1.0);
}

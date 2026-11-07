// Local fog (`lenore-gpu/src/3d/fog.zig`): each pixel marches its view ray
// through the level's fog volumes between the near plane and the surface, and
// writes the light scattered toward the eye (rgb) and the transmittance (a).
//
// Only the stretch of the ray inside some volume is marched, split into a
// fixed number of steps whose start is offset by an ordered pattern, so the
// stepping shows as the same 4x4 pattern the rest of the picture dithers by
// rather than as banding. Light at a step is the sun through the frame's
// shadow map, weighted by the phase function, plus a share of the ambient,
// each dimmed by the fog itself between the step and its source: a few short
// taps toward the sun and straight up, taken every few steps, so a fog is lit
// on top and dark in its depth and underside.

#include "include/frame3d.slang"
#include "include/bayer.slang"

[[vk::binding(0, 1)]] Sampler2D depth_map;
[[vk::binding(0, 2)]] Sampler2DShadow shadow_map;

struct FogPushConstants
{
    float4x4 inverse_view_projection;
    // rgb scattering albedo; w Henyey-Greenstein anisotropy.
    float4 scatter;
    // x volumes, y clock in seconds, z steps, w ambient share.
    float4 march;
    // xy the ordered pattern's start, in texels; z what the fog's own shadow
    // is multiplied by, zero leaving it unshadowed; w how far its taps reach,
    // in metres.
    float4 pattern;
};
[[vk::push_constant]] ConstantBuffer<FogPushConstants> fog;

struct Varying
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    const float2 uv = float2((index << 1) & 2, index & 2);
    Varying varying;
    varying.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    varying.uv = uv;
    return varying;
}

// Six rows a volume in the light block, as `lenore-scene`'s
// `fog_volume.Texels` packs them.
static const uint rows_per_volume = 6;

float4 volumeTexel(uint volume, uint row)
{
    return light.fog_volumes[volume * rows_per_volume + row];
}

// Into a volume's frame: the inverse of its turn about +Y, which takes +X
// toward -Z for a positive yaw.
float3 unturn(float3 v, float yaw)
{
    const float c = cos(yaw);
    const float s = sin(yaw);
    return float3(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
}

float3 unproject(float2 uv, float depth)
{
    const float4 world = mul(float4(uv * 2.0 - 1.0, depth, 1.0), fog.inverse_view_projection);
    return world.xyz / world.w;
}

// A spatial hash on integer cells (the primes of Teschner et al., "Optimized
// Spatial Hashing for Collision Detection of Deformable Objects", 2003, mixed
// with MurmurHash2's multiplier), to [0, 1).
float hash(int3 cell)
{
    uint h = (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u) ^ (uint(cell.z) * 83492791u);
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return float(h & 0xffffffu) / 16777216.0;
}

// Value noise: the hash at the cell's corners, blended by a smoothstep.
float valueNoise(float3 x)
{
    const int3 i = int3(floor(x));
    const float3 f = frac(x);
    const float3 u = f * f * (3.0 - 2.0 * f);
    const float lower = lerp(
        lerp(hash(i), hash(i + int3(1, 0, 0)), u.x),
        lerp(hash(i + int3(0, 1, 0)), hash(i + int3(1, 1, 0)), u.x), u.y);
    const float upper = lerp(
        lerp(hash(i + int3(0, 0, 1)), hash(i + int3(1, 0, 1)), u.x),
        lerp(hash(i + int3(0, 1, 1)), hash(i + int3(1, 1, 1)), u.x), u.y);
    return lerp(lower, upper, u.z);
}

// Two octaves; the second offset so the two lattices do not line up.
float wisps(float3 x)
{
    return 0.65 * valueNoise(x) + 0.35 * valueNoise(x * 2.03 + 17.1);
}

// Extinction per metre at `p` from one volume. Without `noisy` the noise is
// left out, for the self-shadow's taps: a soft shadow needs only the shape.
float volumeDensity(uint volume, float3 p, bool noisy)
{
    const float4 placed = volumeTexel(volume, 0);
    const float4 extent = volumeTexel(volume, 1);
    const float4 motion = volumeTexel(volume, 2);
    const float4 shape = volumeTexel(volume, 3);
    const float4 form = volumeTexel(volume, 4);
    const float radius = volumeTexel(volume, 5).x;
    const float2 source = form.zw;
    const float3 local = unturn(p - placed.xyz, placed.w);
    // The taper narrows the horizontal extents toward the top: a fan that
    // widens as it falls.
    const float height = saturate((local.y + extent.y) / (2.0 * extent.y));
    const float3 reach = extent.xyz * float3(lerp(1.0, form.x, height), 1.0, lerp(1.0, form.x, height));
    const float3 inside = reach - abs(local);
    if (any(inside < 0.0))
        return 0.0;
    // The soft border on every axis, a share of that axis's half extent.
    const float3 border = max(shape.x * reach, 1e-3);
    const float3 fade = smoothstep(0.0, 1.0, saturate(inside / border));
    float coverage = fade.x * fade.y * fade.z;
    if (noisy && shape.z > 0.0)
    {
        const float time = fog.march.y;
        // Each volume's own stretch of the noise, so two of them never repeat
        // each other's wisps.
        const float3 seed = float3(37.1, 11.7, 23.3) * float(volume + 1);
        const float3 drifted = (p - motion.xyz * time) / shape.w + seed;
        float wisp;
        if (motion.w > 0.0)
        {
            // Spreading from the centre as a flow map: the noise is pushed
            // outward for one period and then handed over to a second copy
            // half a period behind, so it never travels without bound. The
            // direction fades to nothing within a metre of the centre, where a
            // unit vector would flip sides and tear the noise along a line.
            const float2 outward = p.xz - source;
            const float2 away = outward / max(length(outward), 1.0);
            const float period = shape.w / motion.w;
            const float first_phase = frac(time / period);
            const float second_phase = frac(time / period + 0.5);
            const float3 push = float3(away.x, 0.0, away.y) * motion.w * period / shape.w;
            const float first_weight = 1.0 - abs(2.0 * first_phase - 1.0);
            wisp = first_weight * wisps(drifted - push * first_phase) +
                (1.0 - first_weight) * wisps(drifted - push * second_phase + 0.5);
        }
        else
            wisp = wisps(drifted);
        // Eaten from the border inward rather than dimmed: where the box
        // fades the noise cuts it off, so the outline is the noise's and not
        // the box's, and the inside keeps holes where the noise is lowest.
        coverage = smoothstep(0.0, 0.6, coverage - shape.z * (1.0 - wisp));
        // And thinned and thickened within, around a mean of one, so the
        // inside is uneven too.
        coverage *= 1.0 - shape.z + 2.0 * shape.z * wisp;
    }
    float amount = extent.w * coverage;
    if (shape.y > 0.0)
        amount *= exp2(-(local.y + extent.y) / shape.y);
    if (form.y > 0.0)
        amount *= exp2(-(local.z + extent.z) / form.y);
    if (radius > 0.0)
        amount *= exp2(-length(p.xz - source) / radius);
    return amount;
}

// Where the ray from `origin` along `direction` is inside one volume's box,
// clamped to [0, limit]; empty when the far end is not past the near.
float2 volumeSpan(uint volume, float3 origin, float3 direction, float limit)
{
    const float4 placed = volumeTexel(volume, 0);
    const float3 half_extent = volumeTexel(volume, 1).xyz;
    const float3 o = unturn(origin - placed.xyz, placed.w);
    const float3 d = unturn(direction, placed.w);
    // A ray parallel to a slab divides by a tiny number of the right sign
    // instead of zero, which keeps the slab's interval infinite.
    const float3 safe = float3(abs(d.x) > 1e-6 ? d.x : 1e-6, abs(d.y) > 1e-6 ? d.y : 1e-6, abs(d.z) > 1e-6 ? d.z : 1e-6);
    const float3 a = (-half_extent - o) / safe;
    const float3 b = (half_extent - o) / safe;
    const float3 near = min(a, b);
    const float3 far = max(a, b);
    return float2(max(max(near.x, near.y), max(near.z, 0.0)), min(min(far.x, far.y), min(far.z, limit)));
}

float densityAt(float3 p, uint count, bool noisy)
{
    float density = 0.0;
    for (uint volume = 0; volume < count; volume++)
        density += volumeDensity(volume, p, noisy);
    return density;
}

// The fog's optical depth from `p` along `direction` over `reach` metres, in
// `taps` midpoint samples.
float opticalDepth(float3 p, float3 direction, float reach, uint taps, uint count)
{
    const float step = reach / taps;
    float depth = 0.0;
    for (uint tap = 0; tap < taps; tap++)
        depth += densityAt(p + direction * ((tap + 0.5) * step), count, false);
    return depth * step;
}

// Taps toward the sun and toward the sky, for the fog's own shadow. Few,
// since they run at every step that has fog: enough for a lit top and a dark
// inside at the scale of a room, not for shadows between wisps.
static const uint sun_taps = 3;
static const uint sky_taps = 2;

// How many steps share one set of those taps. They were 15 of every 18
// density reads a step made with three volumes, and the shadow they measure
// changes over a room, not over one step, so the steps between reuse the last.
static const float shadow_every = 3.0;

// The sun's share at `p`, from the frame's map; outside it, lit.
float sunVisibility(float3 p)
{
    const float4 clip = mul(float4(p, 1.0), light.shadow_view_projection);
    const float3 ndc = clip.xyz / clip.w;
    const float2 uv = ndc.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z > 1.0)
        return 1.0;
    return shadow_map.SampleCmpLevelZero(uv, ndc.z - light.shadow.x);
}

// The nearest of the four depth texels a fog texel covers: the fog image is
// half the depth's extent each way. Reversed depth, so the nearest is the
// largest. The march then stops at a figure rather than passing it to the
// floor behind, and the output pass, which weighs each fog texel by its depth
// against the texel it lands on, takes the floor's fog from a neighbour.
// Clamped at the far edges, which an odd extent leaves half covered.
float coveredDepth(float2 position)
{
    uint width, height;
    depth_map.GetDimensions(width, height);
    const int2 last = int2(width, height) - 1;
    const int2 corner = int2(floor(position)) * 2;
    float nearest = 0.0;
    for (int y = 0; y < 2; y++)
    {
        for (int x = 0; x < 2; x++)
            nearest = max(nearest, depth_map.Load(int3(min(corner + int2(x, y), last), 0)).r);
    }
    return nearest;
}

// Henyey-Greenstein, scaled so that isotropic scattering is one rather than
// 1 / (4 pi): the albedo then reads as the share of the light scattered.
float phase(float cosine, float g)
{
    const float g2 = g * g;
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cosine, 1e-4), 1.5);
}

[shader("fragment")]
float4 fragmentMain(Varying varying) : SV_Target
{
    const uint count = uint(fog.march.x);
    if (count == 0)
        return float4(0.0, 0.0, 0.0, 1.0);

    // Reversed depth: the near plane is one, the surface what the map holds.
    const float3 start = unproject(varying.uv, 1.0);
    const float3 end = unproject(varying.uv, coveredDepth(varying.position.xy));
    const float3 ray = end - start;
    const float length_to_surface = length(ray);
    if (!(length_to_surface > 0.0))
        return float4(0.0, 0.0, 0.0, 1.0);
    const float3 direction = ray / length_to_surface;

    float first = length_to_surface;
    float last = 0.0;
    for (uint volume = 0; volume < count; volume++)
    {
        const float2 span = volumeSpan(volume, start, direction, length_to_surface);
        if (span.y > span.x)
        {
            first = min(first, span.x);
            last = max(last, span.y);
        }
    }
    if (!(last > first))
        return float4(0.0, 0.0, 0.0, 1.0);

    const float steps = max(fog.march.z, 1.0);
    const float step_length = (last - first) / steps;
    const float offset = bayerThreshold(floor(varying.position.xy) + fog.pattern.xy);
    // Light travels along -toward and leaves toward the eye along -direction,
    // so the angle between them has the cosine dot(toward, direction).
    const float forward = phase(dot(light.toward.xyz, direction), fog.scatter.w);
    const float3 ambient = (light.ambient_sky.rgb + light.ambient_ground.rgb) * 0.5 * fog.march.w;
    const bool sun = light.toward.w > 0.0;

    const float self_shadow = fog.pattern.z;
    const float reach = max(fog.pattern.w, 0.01);

    float transmittance = 1.0;
    float3 scattered = float3(0.0, 0.0, 0.0);
    float sun_through = 1.0;
    float sky_through = 1.0;
    // Steps since the taps were last taken, counting empty ones; starting
    // full makes the first step with fog take them.
    float since_taps = shadow_every;
    for (float index = 0.0; index < steps; index += 1.0)
    {
        const float3 p = start + direction * (first + (index + offset) * step_length);
        const float density = densityAt(p, count, true);
        if (density <= 0.0)
        {
            since_taps += 1.0;
            continue;
        }
        if (self_shadow > 0.0 && since_taps >= shadow_every)
        {
            if (sun)
                sun_through = exp(-self_shadow * opticalDepth(p, light.toward.xyz, reach, sun_taps, count));
            sky_through = exp(-self_shadow * opticalDepth(p, float3(0.0, 1.0, 0.0), reach, sky_taps, count));
            since_taps = 0.0;
        }
        since_taps += 1.0;
        const float3 incoming = (sun ? light.direct.rgb * sunVisibility(p) * forward * sun_through : float3(0.0, 0.0, 0.0)) + ambient * sky_through;
        const float absorbed = 1.0 - exp(-density * step_length);
        scattered += transmittance * absorbed * fog.scatter.rgb * incoming;
        transmittance *= 1.0 - absorbed;
    }
    return float4(scattered, transmittance);
}

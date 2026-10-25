// The probe field's light at half the target's resolution, between the depth
// prepass and the shaded pass. The main pass reads it back at full resolution
// through `probeLightAt` in scene.slang, guided by distance, instead of
// looking up eight probes for every pixel itself.
//
// Each texel reconstructs the surface the prepass stored at the full-resolution
// pixel at its top left, takes the surface's normal from the nearer neighbour
// on each axis, and looks the field up as the main pass would. The normal is
// the depth's own: a normal map does not reach indirect light here, which the
// field's second-order harmonics would blur away in any case.

// Declared before the include, which reads them by name. In this pass's own
// set, at the slots they have in the scene set, so one write serves both.
[[vk::binding(7, 1)]] StructuredBuffer<uint2> probe_sh;
[[vk::binding(8, 1)]] StructuredBuffer<float2> probe_moments;
// The field the scene reads: four half floats per coefficient, rgb then the
// fourth lane, packed two to a word by probes.slang's blend.
float4 probeCoefficient(uint slot)
{
    const uint2 packed = probe_sh[slot];
    return float4(f16tof32(packed.x), f16tof32(packed.x >> 16), f16tof32(packed.y), f16tof32(packed.y >> 16));
}
#include "include/probe_field.slang"
#include "include/lights_block.slang"

// The camera depth the prepass stored, read texel by texel.
[[vk::binding(0, 1)]] Sampler2D depth_map;

// Mirrors `probe_light.PushConstants`.
struct ProbeLightPush
{
    // The inverse of the camera block's matrix, jitter and Vulkan flip
    // included, so a stored depth goes back to the point that wrote it.
    float4x4 inverse_view_projection;
    float4 eye;
    // The full-resolution target's size in pixels.
    float2 extent;
    float2 padding;
};

[[vk::push_constant]]
ConstantBuffer<ProbeLightPush> probe_light;

struct Varying
{
    float4 position : SV_Position;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    // The covering triangle of fullscreen.slang and bloom.slang.
    const float2 uv = float2((index << 1) & 2, index & 2);

    Varying varying;
    varying.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return varying;
}

struct ProbeLightOutput
{
    // The field's irradiance over pi in rgb, the share of the environment it
    // sees along the reflection in a.
    float4 irradiance : SV_Target0;
    // What arrives along the reflection over pi in rgb, the distance from the
    // eye in a, which is what the main pass's upsampling compares.
    float4 along : SV_Target1;
};

// The point the prepass stored at a full-resolution pixel, and its depth.
float3 storedPoint(int2 pixel, out float depth)
{
    const int2 last = int2(probe_light.extent) - 1;
    const int2 at = clamp(pixel, int2(0, 0), last);
    depth = depth_map.Load(int3(at, 0)).r;
    const float2 ndc = (float2(at) + 0.5) / probe_light.extent * 2.0 - 1.0;
    const float4 world = mul(float4(ndc, depth, 1.0), probe_light.inverse_view_projection);
    return world.xyz / world.w;
}

// Away from the eye, so the nearer of two neighbours is the one on the same
// surface.
float distanceTo(float3 p)
{
    return length(p - probe_light.eye.xyz);
}

struct ProbeSurface
{
    float3 position;
    float3 normal;
    float3 to_eye;
    float depth;
    float distance;
};

ProbeSurface probeSurface(int2 pixel)
{
    ProbeSurface surface = (ProbeSurface)0;
    float depth;
    const float3 centre = storedPoint(pixel, depth);
    surface.position = centre;
    surface.depth = depth;
    if (depth >= 1.0) return surface;
    float unused;
    const float3 right = storedPoint(pixel + int2(2, 0), unused);
    const float3 left = storedPoint(pixel - int2(2, 0), unused);
    const float3 below = storedPoint(pixel + int2(0, 2), unused);
    const float3 above = storedPoint(pixel - int2(0, 2), unused);
    const float own = distanceTo(centre);
    // Across an edge one neighbour lies on another surface, and the normal
    // taken from it would be that surface's slope between the two. At the
    // target's border one neighbour is clamped onto the centre itself and
    // spans nothing, so the other side is taken there.
    const float3 to_right = right - centre;
    const float3 to_left = centre - left;
    const float3 to_below = below - centre;
    const float3 to_above = centre - above;
    const bool right_nearer = abs(distanceTo(right) - own) < abs(distanceTo(left) - own);
    const bool below_nearer = abs(distanceTo(below) - own) < abs(distanceTo(above) - own);
    const float3 dx = (right_nearer && dot(to_right, to_right) > 0.0) || dot(to_left, to_left) == 0.0 ? to_right : to_left;
    const float3 dy = (below_nearer && dot(to_below, to_below) > 0.0) || dot(to_above, to_above) == 0.0 ? to_below : to_above;
    const float3 to_eye = normalize(probe_light.eye.xyz - centre);
    // A not-a-number here would reach the temporal history and spread from
    // frame to frame, so a degenerate pair faces the eye instead.
    const float3 across = cross(dy, dx);
    const float span = dot(across, across);
    float3 normal = span > 1.0e-20 ? across * rsqrt(span) : to_eye;
    if (dot(normal, to_eye) < 0.0) normal = -normal;
    surface.normal = normal;
    surface.to_eye = to_eye;
    surface.distance = own;
    return surface;
}

[shader("fragment")]
ProbeLightOutput probeLightMain(Varying varying)
{
    probe_test = lights.debug.y;
    const int2 pixel = int2(varying.position.xy) * 2;
    const ProbeSurface surface = probeSurface(pixel);
    const float depth = surface.depth;
    const float3 centre = surface.position;
    ProbeLightOutput output;
    // The background: nothing is shaded there, and its distance matches no
    // surface the main pass draws.
    if (depth >= 1.0)
    {
        output.irradiance = float4(0.0, 0.0, 0.0, 1.0);
        output.along = float4(0.0, 0.0, 0.0, 1.0e18);
        return output;
    }

    const float3 normal = surface.normal;
    const float3 to_eye = surface.to_eye;
    const float own = surface.distance;
    const float3 reflection = normalize(reflect(-to_eye, normal));

    const float pi = 3.14159265358979;
    const float3 open = hemisphereIrradiance(lights.ambient.sky, lights.ambient.ground, normal);
    const float3 open_along = hemisphereIrradiance(lights.ambient.sky, lights.ambient.ground, reflection);
    const ProbeLookup lookup = sampleProbeReflection(lights.probe_grid, centre, normal, to_eye, reflection, open * pi, open_along * pi);
    output.irradiance = float4(lookup.irradiance * (1.0 / pi), lookup.visible);
    output.along = float4(lookup.along * (1.0 / pi), own);
    return output;
}

struct ProbeInspection
{
    uint2 pixel;
    float depth;
    uint background;
    float3 position;
    float weight_sum;
    float3 normal;
    float fade_share;
    float3 to_eye;
    uint probe_test;
    float3 biased;
    uint3 cell_base;
    float3 fraction;
    float3 open;
    float3 irradiance;
    float3 final_irradiance;
    ProbeCorner corners[8];
};

[[vk::binding(9, 1)]] RWStructuredBuffer<ProbeInspection> inspection;

[shader("compute")]
[numthreads(1, 1, 1)]
void probeInspectMain()
{
    probe_test = lights.debug.y;
    ProbeInspection result = (ProbeInspection)0;
    result.pixel = uint2(probe_light.extent) / 2;
    const ProbeSurface surface = probeSurface(int2(result.pixel));
    result.depth = surface.depth;
    result.background = surface.depth >= 1.0 ? 1 : 0;
    if (result.background != 0)
    {
        inspection[0] = result;
        return;
    }
    result.position = surface.position;
    result.normal = surface.normal;
    result.to_eye = surface.to_eye;
    result.probe_test = probe_test;
    const ProbeCoordinates coordinates = probeCoordinates(lights.probe_grid, surface.position, surface.normal, surface.to_eye);
    result.biased = coordinates.biased;
    result.cell_base = coordinates.base;
    result.fraction = coordinates.fraction;
    const float3 reflection = normalize(reflect(-surface.to_eye, surface.normal));
    for (uint corner = 0; corner < 8; ++corner)
    {
        result.corners[corner] = probeCorner(lights.probe_grid, surface.position, surface.normal, reflection, coordinates, corner);
        result.weight_sum += result.corners[corner].weight;
    }
    const float pi = 3.14159265358979;
    result.fade_share = probeFadeShare(lights.probe_grid, surface.position);
    result.open = hemisphereIrradiance(lights.ambient.sky, lights.ambient.ground, surface.normal);
    const float3 open_along = hemisphereIrradiance(lights.ambient.sky, lights.ambient.ground, reflection);
    result.irradiance = lookUpProbes(lights.probe_grid, surface.position, surface.normal, surface.to_eye, reflection).irradiance;
    const ProbeLookup lookup = sampleProbeReflection(lights.probe_grid, surface.position, surface.normal, surface.to_eye, reflection, result.open * pi, open_along * pi);
    result.final_irradiance = lookup.irradiance * (1.0 / pi);
    inspection[0] = result;
}

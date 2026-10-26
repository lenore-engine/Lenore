#pragma once
// The low cloud layer as both the background and the surfaces read it: the
// map, the shell it fills and its extinction at a point. The background
// marches the view ray through it; a surface marches toward each
// directional light for the cloud's shadow. Needs the light block included
// first, for `Clouds`.

// The weather map, the two noise volumes and the flow (`uniforms.Clouds` and
// `lenore-scene`'s `clouds` for what their channels hold).
[[vk::binding(12, 1)]] Sampler2D cloud_map;
[[vk::binding(13, 1)]] Sampler3D cloud_shape;
[[vk::binding(14, 1)]] Sampler3D cloud_detail;
[[vk::binding(15, 1)]] Sampler3D cloud_flow;

// Past this distance the layer fades out, and is gone at the second. The map
// has no mip chain, so further away its texels are below a pixel and shimmer;
// at these distances the haze has taken most of a cloud's blue.
static const float cloud_fade_from = 50000.0;
static const float cloud_fade_to = 80000.0;

#include "shell.slang"

float cloudRemap(float value, float low, float high, float new_low, float new_high)
{
    return new_low + (value - low) / (high - low) * (new_high - new_low);
}

// How much of a column the kind of cloud fills at `up`, the height within
// the layer from zero at its base to one at its top: a flat layer the lowest
// third, a heap the whole slab, and either only as high as its cover allows,
// so a heap is tallest at its densest middle and domed rather than a column
// with a flat lid. Each comes in over the bottom 7 % and rounds off over the
// upper 40 % of its own height.
float cloudProfile(float up, float kind, float coverage)
{
    const float top = lerp(0.3, 1.0, kind) * lerp(0.25, 1.0, coverage);
    return saturate(up / 0.07) * saturate((top - up) / (0.4 * top));
}

// Extinction per metre at a point of the layer, after Guerrilla's recipe
// (Schneider, SIGGRAPH 2015): the shape volume's Perlin-Worley eroded by its
// own Worley fBm is the low-resolution cloud, times the height profile; the
// cover then cuts it, keeping only what is dense enough where the map is
// thin; the detail volume erodes the edges, wispy toward the base and
// billowing higher up. `detailed` adds the last step, which only samples
// already in a cloud along the view ray pay for.
//
// The map is read in the wind's frame: stretched `stretch` times along the
// wind, so heaps are longer than wide in a common direction, and from
// `shear` metres further upwind at the top than at the base, so tops lean
// downwind as wind shear leans them.
//
// A ragged cloud (the map's blue, `wisps` of them) trails threads downwind:
// a second lookup of the map and the shape is taken from up to `wisp_reach`
// metres upwind, by the map's alpha read 7 tiles along the wind and 0.75
// across (64 cells: threads about 2 km long and 230 m wide, repeating every
// 15 km across), and bent sideways by the curl. The thread only adds to the
// cloud: the larger coverage wins, so the upwind edge, which a shifted
// lookup would bite into, stays whole. The further a thread reaches, the
// thinner it is, down to a third, so threads read as veils off a heap. The
// detail is read where the point is, not along the thread, so it breaks a
// thread into fragments rather than drawing the detail out into hatching
// finer than the march's 4x4 blocks. A ragged edge is eroded harder too.
float2 cloudMapPoint(Clouds layer, float2 moved)
{
    const float2 across_wind = float2(-layer.wind.y, layer.wind.x);
    const float along = dot(moved, layer.wind);
    return layer.wind * (along / layer.stretch) + across_wind * dot(moved, across_wind);
}

float cloudCoverage(Clouds layer, float4 weather)
{
    return saturate((weather.r - (1.0 - layer.cover)) / max(layer.cover, 1.0e-3));
}

float cloudExtinction(Clouds layer, float2 world, float height, bool detailed)
{
    const float up = (height - layer.base) / layer.thickness;
    if (up <= 0.0 || up >= 1.0) return 0.0;
    const float2 here = world - layer.offset - layer.wind * (layer.shear * up);
    const float4 weather = cloud_map.SampleLevel(cloudMapPoint(layer, here) / layer.period, 0.0);

    // Zero at the edge of where the map allows cloud and one at its densest;
    // red is spread uniformly, so `cover` of the sky is above the threshold.
    float coverage = cloudCoverage(layer, weather);
    float kind = weather.g;
    float2 moved = here;
    // Blue is a field slower than the heaps, so it holds for the thread too.
    const float ragged = layer.wisps > 0.0 ? saturate((weather.b - (1.0 - layer.wisps)) / layer.wisps) : 0.0;
    float3 curl = 0.0;
    if (ragged > 0.0)
    {
        const float2 across_wind = float2(-layer.wind.y, layer.wind.x);
        const float2 streak_at = float2(dot(here, layer.wind) / (7.0 * layer.period), dot(here, across_wind) / (0.75 * layer.period));
        const float streak = cloud_map.SampleLevel(streak_at, 0.0).a;
        curl = cloud_flow.SampleLevel(float3(here, height) / (0.5 * layer.shape_period), 0.0).xyz * 2.0 - 1.0;
        const float reach = ragged * layer.wisp_reach;
        const float2 threaded = here - layer.wind * (reach * streak) + curl.xy * (reach / 3.0);
        const float4 thread = cloud_map.SampleLevel(cloudMapPoint(layer, threaded) / layer.period, 0.0);
        const float thread_coverage = cloudCoverage(layer, thread) * lerp(1.0, 1.0 / 3.0, streak);
        // Which lookup the shape follows, eased over a tenth of coverage so
        // the switch draws no seam.
        const float onto_thread = smoothstep(0.0, 0.1, thread_coverage - coverage);
        moved = lerp(here, threaded, onto_thread);
        kind = lerp(kind, thread.g, onto_thread);
        coverage = max(coverage, thread_coverage);
    }
    if (coverage <= 0.0) return 0.0;
    const float profile = cloudProfile(up, kind, coverage);
    if (profile <= 0.0) return 0.0;

    const float4 shape = cloud_shape.SampleLevel(float3(moved, height) / layer.shape_period, 0.0);
    const float low = shape.g * 0.625 + shape.b * 0.25 + shape.a * 0.125;
    float cloud = saturate(cloudRemap(shape.r, low - 1.0, 1.0, 0.0, 1.0)) * profile;
    cloud = saturate(cloudRemap(cloud, 1.0 - coverage, 1.0, 0.0, 1.0)) * coverage;
    if (cloud <= 0.0) return 0.0;

    if (detailed)
    {
        float3 detail_at = float3(here, height);
        if (ragged > 0.0)
        {
            const float3 fine = cloud_flow.SampleLevel(detail_at / (0.125 * layer.shape_period), 0.0).xyz * 2.0 - 1.0;
            detail_at += (curl + fine) * (0.05 * ragged * layer.wisp_reach);
        }
        const float4 detail = cloud_detail.SampleLevel(detail_at / layer.detail_period, 0.0);
        const float high = detail.r * 0.625 + detail.g * 0.25 + detail.b * 0.125;
        const float erosion = lerp(high, 1.0 - high, saturate(up * 10.0));
        cloud = saturate(cloudRemap(cloud, erosion * lerp(0.35, 0.6, ragged), 1.0, 0.0, 1.0));
    }
    return layer.density * cloud;
}

// Steps toward a light for a surface's shadow. The surface sees the cloud's
// coarse shape only: the detail channels are left out, which is what keeps
// the shadow's edge from crawling with the map's finest texels.
static const uint cloud_shadow_steps = 6;

// The share of a directional light that comes through the layer to a point
// at `world`, toward `to_light` (unit). One where there is no layer or the
// light is below the point's horizon. Past `cloud_fade_to` along the ray the
// layer is left out, as it is drawn.
float cloudOpticalDepth(Clouds layer, float3 world, float3 to_light, uint steps)
{
    if (layer.period <= 0.0 || to_light.y <= 0.0) return 0.0;
    const float radius = layer.planet_radius;
    const float h = world.y;
    const float top_altitude = layer.base + layer.thickness;
    if (h >= top_altitude) return 0.0;
    const float enter = h < layer.base ? shellRoots(radius, h, to_light.y, layer.base).y : 0.0;
    const float leave = min(shellRoots(radius, h, to_light.y, top_altitude).y, cloud_fade_to);
    if (enter < 0.0 || leave <= enter) return 0.0;

    const float step = (leave - enter) / float(steps);
    float depth = 0.0;
    for (uint i = 0; i < steps; ++i)
    {
        const float3 p = float3(0.0, h, 0.0) + to_light * (enter + (float(i) + 0.5) * step);
        depth += cloudExtinction(layer, world.xz + p.xz, cloudHeight(radius, p), false) * step;
    }
    return depth;
}

// Water droplets' forward scattering asymmetry, for the two-stream transport.
static const float cloud_water_g = 0.85;
static const float cloud_shadow_side = 12800.0;
static const float cloud_shadow_texel = 25.0;

float2 cloudTransmission(float tau)
{
    const float beam = exp(-tau);
    const float total = 1.0 / (1.0 + 0.75 * (1.0 - cloud_water_g) * tau);
    return float2(beam, max(total - beam, 0.0));
}

float2 cloudShadowKey(Clouds layer, float3 world, float3 to_light)
{
    return world.xz + to_light.xz * (layer.base - world.y) / to_light.y;
}

float2 cloudShadowOrigin(Clouds layer, float3 eye, float3 to_light)
{
    const float2 centre = cloudShadowKey(layer, eye, to_light);
    return floor(centre / cloud_shadow_texel) * cloud_shadow_texel - cloud_shadow_side * 0.5;
}

float cloudShadow(Clouds layer, float3 world, float3 to_light)
{
    return exp(-cloudOpticalDepth(layer, world, to_light, cloud_shadow_steps));
}

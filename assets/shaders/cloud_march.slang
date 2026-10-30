// The low cloud layer, marched at a sixteenth of the pixels a frame and
// carried between frames by reprojection, before the main pass. The
// background then reads one texel per pixel and composites it.
//
// After Guerrilla's clouds in Horizon Zero Dawn (Schneider, SIGGRAPH 2015,
// "The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn"): each frame
// marches one pixel of every 4x4 block and reprojects the previous frame for
// the other fifteen. Two draws:
//
// - `marchMain`, one texel per block, writes what the cloud adds to the sky
//   behind it and the sky's transmittance, and in a second target how far
//   along the ray the cloud is;
// - `resolveMain`, one texel per pixel, takes the march where this frame
//   marched it and last frame's result moved by the camera and the wind
//   elsewhere, and writes it twice: once for the background, once as next
//   frame's history.
//
// What is stored is already composited with the air in front of the cloud,
// so the background's whole share is `sky * a + rgb`.

// Mirrors `uniforms.Camera`, as scene.slang and sky.slang do.
struct CameraUbo
{
    float4x4 view_projection;
    float4 position;
    float4 ray_right;
    float4 ray_up;
    float4 ray_front;
    float4x4 previous_view_projection;
    uint4 motion;
    float4 jitter;
};

[[vk::binding(0, 0)]] ConstantBuffer<CameraUbo> camera;

// The environment, for the sky over the layer and the air in front of it.
[[vk::binding(2, 1)]] SamplerCube ggx_environment;

#include "include/lights_block.slang"

#include "include/clouds.slang"
#include "include/cloud_fog.slang"

// The pass's own set: the march's two targets, last frame's result and the
// camera depth.
[[vk::binding(0, 2)]] Sampler2D marched;
[[vk::binding(1, 2)]] Sampler2D marched_distance;
[[vk::binding(2, 2)]] Sampler2D history;
// The camera depth after the prepass. The clear is the far plane and the
// background is drawn there, so 1 is sky and anything nearer hides it.
[[vk::binding(3, 2)]] Sampler2D scene_depth;

// Mirrors `clouds.PushConstants` in lenore-gpu.
struct CloudPushConstants
{
    // The render target's size in pixels, which the resolve covers.
    uint2 extent;
    // Which pixel of each 4x4 block the march takes this frame.
    uint2 refresh;
    // The march's size in texels, one per block.
    float2 march_size;
    // How far the layer moved over the ground since last frame, in metres
    // along x and z.
    float2 shift;
    // Zero where last frame left nothing to reproject: the first frame, the
    // first after a resize and the first after the layer was off.
    uint history_valid;
    uint padding;
};

[[vk::push_constant]]
ConstantBuffer<CloudPushConstants> push;

// No cloud and the sky seen whole: what a block with no sky within its margin holds.
static const float4 no_cloud = float4(0.0, 0.0, 0.0, 1.0);

bool skyAt(int2 texel)
{
    return scene_depth.Load(int3(clamp(texel, int2(0), int2(push.extent) - 1), 0)).r >= 1.0;
}

bool skyInBlock(int2 corner)
{
    for (int y = 0; y < 4; y += 2)
    {
        for (int x = 0; x < 4; x += 2)
        {
            const int2 texel = corner + int2(x, y);
            if (all(texel >= 0) && all(texel + 1 < int2(push.extent)))
            {
                // The boundary between four texel centres selects the 2x2 group.
                const float2 uv = (float2(texel) + 1.0) / float2(push.extent);
                if (any(scene_depth.GatherRed(uv) >= 1.0)) return true;
            }
            else
            {
                // Keep skyAt's clamping independent of the sampler's address mode.
                if (skyAt(texel)) return true;
                if (skyAt(texel + int2(1, 0))) return true;
                if (skyAt(texel + int2(0, 1))) return true;
                if (skyAt(texel + int2(1, 1))) return true;
            }
        }
    }
    return false;
}

static const float pi = 3.14159265358979;

// Steps along the view ray through the shell, and toward the sun from each
// sample that is in a cloud: Guerrilla's 64 to 128 and 6 (SIGGRAPH 2015), at
// the low end. Fewer where the shell is short, so a step is never much under
// `cloud_least_step`: overhead the slab is 1.2 km and needs no 64. The start
// is jittered and turned every frame, so the frames between marches of one
// pixel average what lies between steps.
static const uint cloud_steps = 64;
static const float cloud_least_step = 60.0;

// Octaves of the multiple scattering below. Three, as first written, left
// the sides away from the sun grey where photographs of fair-weather cumulus
// are white: at an optical depth of ten toward the sun the fourth to sixth
// octaves carry most of what arrives. Each costs an exponential and nothing
// fetched.
static const uint cloud_octaves = 6;
static const uint cloud_light_steps = 6;

// How far along the ray the march looks past where it enters the layer.
// Toward the horizon the shell is tens of kilometres long and 64 steps over
// all of it are too coarse for a heap; what lies past this is lost in haze.
static const float cloud_reach = 30000.0;

// The share of a freshly marched pixel that replaces what was reprojected
// there. One is Guerrilla's outright replacement; a march then stands alone
// for sixteen frames, and its jittered start reads as a fixed grain. A half
// averages about two marches at the cost of a pixel taking two refreshes,
// 32 frames, to follow a change the reprojection does not carry. Not yet
// judged on a device.
static const float refresh_weight = 0.5;

// Henyey and Greenstein's phase function, per steradian.
float henyeyGreenstein(float cosine, float g)
{
    const float denominator = 1.0 + g * g - 2.0 * g * cosine;
    return (1.0 - g * g) / (4.0 * pi * denominator * sqrt(denominator));
}

// Interleaved gradient noise (Jimenez, "Next Generation Post Processing in
// Call of Duty: Advanced Warfare", SIGGRAPH 2014), in [0, 1).
float interleavedGradient(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// The layer along one view ray. Returns the light the cloud sends toward the
// eye in rgb and its transmittance in a, and the mean distance to what it is
// made of through `distance`, for the haze in front of it and for the
// reprojection.
float4 cloudLayer(Clouds layer, float3 eye, float3 direction, float2 pixel, out float distance)
{
    distance = 0.0;
    const float radius = layer.planet_radius;
    const float h = eye.y;
    const float top_altitude = layer.base + layer.thickness;

    // Below the layer the ray enters through the lower sphere and leaves
    // through the upper; inside it starts at the eye and leaves through
    // whichever it meets first. Above the layer nothing is drawn yet: no
    // place in the game puts an eye there.
    float enter;
    float leave;
    if (h < layer.base)
    {
        enter = shellRoots(radius, h, direction.y, layer.base).y;
        leave = shellRoots(radius, h, direction.y, top_altitude).y;
        // A ray that meets the ground first never reaches the layer.
        const float2 ground = shellRoots(radius, h, direction.y, 0.0);
        if (ground.x > 0.0) return float4(0.0, 0.0, 0.0, 1.0);
    }
    else if (h < top_altitude)
    {
        enter = 0.0;
        const float2 below = shellRoots(radius, h, direction.y, layer.base);
        leave = below.x > 0.0 ? below.x : shellRoots(radius, h, direction.y, top_altitude).y;
    }
    else
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    if (enter < 0.0 || leave <= enter || enter >= cloud_fade_to) return float4(0.0, 0.0, 0.0, 1.0);
    leave = min(min(leave, enter + cloud_reach), cloud_fade_to);
    const float fade = 1.0 - smoothstep(cloud_fade_from, cloud_fade_to, enter);

    const uint steps = clamp(uint((leave - enter) / cloud_least_step), 16u, cloud_steps);
    const float step = (leave - enter) / float(steps);
    const float start = interleavedGradient(pixel + 5.588238 * float(layer.frame % 64u));

    // The sky above the layer as one radiance, the environment's coarsest
    // level straight up. Only the sky: Hillaire's clouds in Frostbite (2016
    // course notes, 5.5.1) take their ambient from the sky alone, weighted by
    // a gradient up the layer, and the ground's light is left out. Theirs runs
    // from nothing at the base; here from half, since a base at nothing came
    // out darker than photographs of cumulus undersides, which the sky round
    // the horizon and the ground below still light.
    const float3 sky_above = ggx_environment.SampleLevel(float3(0.0, 1.0, 0.0), 16.0).rgb;

    const float3 to_sun = normalize(layer.toward_sun);
    const float cosine = dot(direction, to_sun);

    float3 light = 0.0;
    float transmittance = 1.0;
    float weighted = 0.0;
    for (uint i = 0; i < steps; ++i)
    {
        const float t = enter + (float(i) + start) * step;
        const float3 p = float3(0.0, h, 0.0) + direction * t;
        const float height = cloudHeight(radius, p);
        const float2 world = eye.xz + p.xz;
        // Empty air returns before the detail volume, so it costs the map
        // and at most the shape volume.
        const float extinction = cloudExtinction(layer, world, height, true) * fade;
        if (extinction <= 0.0) continue;

        // Optical depth toward the sun, over steps that double from 30 m, so
        // the first resolve the edge of a heap and the last reach across the
        // layer (about 1.9 km in all).
        float depth = 0.0;
        float along = 0.0;
        float light_step = 30.0;
        for (uint j = 0; j < cloud_light_steps; ++j)
        {
            const float3 q = p + to_sun * (along + 0.5 * light_step);
            depth += cloudExtinction(layer, eye.xz + q.xz, cloudHeight(radius, q), false) * light_step;
            along += light_step;
            light_step *= 2.0;
        }

        // Multiple scattering as octaves (Wrenninge, "Oz: The Great and
        // Volumetric", SIGGRAPH 2013 Talks; Hillaire 2016 uses the same):
        // each octave halves the scattering, the extinction and the phase's
        // eccentricity, which lets light deeper into the cloud and spreads
        // it. The phase is two lobes, the strong forward one that gives the
        // silver lining and a weaker backward one for the side facing the
        // sun.
        float sunlit = 0.0;
        float share = 1.0;
        for (uint k = 0; k < cloud_octaves; ++k)
        {
            const float phase = lerp(henyeyGreenstein(cosine, 0.8 * share), henyeyGreenstein(cosine, -0.3 * share), 0.3);
            sunlit += share * phase * exp(-depth * share);
            share *= 0.5;
        }
        const float up = saturate((height - layer.base) / layer.thickness);
        const float3 source = layer.sun * sunlit + sky_above * lerp(0.5, 1.0, up);

        // Integrated over the step as Hillaire does, which keeps a dense
        // step from scattering more than it lets through. Scattering albedo
        // one: a cloud absorbs nearly nothing.
        const float through = exp(-extinction * step);
        light += transmittance * source * (1.0 - through);
        weighted += t * transmittance * (1.0 - through);
        transmittance *= through;
        if (transmittance < 0.01) break;
    }
    const float opacity = 1.0 - transmittance;
    distance = opacity > 0.0 ? weighted / opacity : 0.0;
    return float4(light, transmittance);
}

// The view ray through a pixel's centre, unnormalized.
float3 rayThrough(float2 pixel)
{
    const float2 device = pixel / float2(push.extent) * 2.0 - 1.0;
    return camera.ray_front.xyz + camera.ray_right.xyz * device.x + camera.ray_up.xyz * device.y;
}

struct Varying
{
    float4 position : SV_Position;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    // Far plane for the resolve's sky-only depth test. The march has no
    // depth attachment, so its coverage is unchanged.
    const float2 uv = float2((index << 1) & 2, index & 2);
    Varying varying;
    varying.position = float4(uv * 2.0 - 1.0, 1.0, 1.0);
    return varying;
}

struct Marched
{
    // The cloud's light seen through the air in front of it, plus that air's
    // own light where the cloud hides the sky, in rgb; the sky's
    // transmittance in a.
    float4 cloud : SV_Target0;
    // The mean distance to the cloud in kilometres in r, zero where the ray
    // meets none. Kilometres because the march reaches past 65504 m, a half
    // float's largest value.
    float4 distance : SV_Target1;
};

[shader("fragment")]
Marched marchMain(Varying varying)
{
    // March every block within one block of sky so the resolve reads real
    // marches throughout its 3x3 clamp and 2x2 bilinear filter footprints.
    // Neither reads farther, so one block of margin is enough.
    // Test this block's sixteen pixels first for an early exit in open sky.
    const int2 corner = int2(floor(varying.position.xy)) * 4;
    bool sky = skyInBlock(corner);
    for (int y = -1; y <= 1 && !sky; ++y)
    {
        for (int x = -1; x <= 1 && !sky; ++x)
        {
            if (x == 0 && y == 0) continue;
            sky = skyInBlock(corner + int2(x, y) * 4);
        }
    }
    if (!sky)
    {
        Marched hidden;
        hidden.cloud = no_cloud;
        hidden.distance = float4(0.0);
        return hidden;
    }

    const float2 pixel = floor(varying.position.xy) * 4.0 + float2(push.refresh) + 0.5;
    const float3 direction = normalize(rayThrough(pixel));
    const Clouds layer = lights.clouds;

    float distance;
    const float4 cloud = cloudLayer(layer, camera.position.xyz, direction, pixel, distance);

    // The air in front of the cloud is taken as the share of the sky's own
    // light that the haze to the cloud's distance would scatter. That is
    // nearest the truth where the sky's light comes mostly from the near
    // air, as it does along the horizon where the layer is far; overhead it
    // brightens a near cloud a little. The sky here is the background's
    // without the discs and halos, which the cloud hides rather than
    // scatters. The fog is seen the same way: it takes the colour of the sky
    // behind the cloud, so a far heap fades into the horizon it stands on.
    const float3 air = ggx_environment.SampleLevel(direction, 0.0).rgb + lights.ambient.reflected * ambientRadiance(direction);
    const float eye_height = camera.position.y;
    const float cloud_height = cloudHeight(layer.planet_radius, float3(0.0, eye_height, 0.0) + direction * distance);
    const float3 haze = exp(-(layer.haze * distance + fogDepth(layer, eye_height, cloud_height, distance)));

    Marched marched_out;
    marched_out.cloud = float4(cloud.rgb * haze + air * (1.0 - haze) * (1.0 - cloud.a), cloud.a);
    marched_out.distance = float4(distance * 1.0e-3, 0.0, 0.0, 0.0);
    return marched_out;
}

struct Resolved
{
    // What the background reads.
    float4 layer : SV_Target0;
    // The same value, kept for the next frame.
    float4 history : SV_Target1;
};

// Hidden pixels keep the negative-alpha clear marker, so disocclusions use
// the march rather than stale history. Early tests skip shading and both
// colour writes for hidden pixels without a depth fetch.
[shader("fragment")]
[earlydepthstencil]
Resolved resolveMain(Varying varying)
{
    const uint2 pixel = uint2(varying.position.xy);
    const int2 block = int2(pixel / 4u);
    const bool refreshed = all(pixel % 4u == push.refresh);
    const int2 last_block = int2(push.march_size) - 1;

    // The march's texels around this pixel's block: the range last frame's
    // value is held to, so a change the reprojection does not carry (the
    // cover set from the console, the sun moving) is followed within a
    // block's width rather than waiting for this pixel's turn.
    float4 low = 1.0e9;
    float4 high = -1.0e9;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const float4 around = marched.Load(int3(clamp(block + int2(x, y), 0, last_block), 0));
            low = min(low, around);
            high = max(high, around);
        }
    }

    float4 previous = 0.0;
    bool history_usable = false;
    if (push.history_valid != 0u)
    {
        // Where this pixel's cloud was last frame: the point at the marched
        // distance, moved back against the wind, through last frame's camera.
        // With no cloud marched in the block the direction alone, at w = 0,
        // as the temporal resolve treats the sky. Both are a sub-pixel
        // correction a frame on any cloud a kilometre or more away, so the
        // block's distance stands in for the pixel's own.
        const float3 direction = normalize(rayThrough(float2(pixel) + 0.5));
        const float kilometres = marched_distance.Load(int3(block, 0)).r;
        const float4 clip = kilometres > 0.0
            ? mul(float4(camera.position.xyz + direction * (kilometres * 1000.0) - float3(push.shift.x, 0.0, push.shift.y), 1.0), camera.previous_view_projection)
            : mul(float4(direction, 0.0), camera.previous_view_projection);
        if (clip.w > 0.0)
        {
            const float2 uv = clip.xy / clip.w * 0.5 + 0.5;
            if (all(uv >= 0.0) && all(uv <= 1.0))
            {
                const float4 sampled = history.SampleLevel(uv, 0.0);
                // Bilinear mixing with the -1024 marker also rejects the sky boundary.
                history_usable = sampled.a >= 0.0;
                if (history_usable) previous = clamp(sampled, low, high);
            }
        }
    }

    float4 value;
    if (refreshed)
    {
        const float4 fresh = marched.Load(int3(block, 0));
        value = history_usable ? lerp(previous, fresh, refresh_weight) : fresh;
    }
    else if (history_usable)
    {
        value = previous;
    }
    else
    {
        // Nothing to carry over: the march's texels filtered at this pixel.
        // A texel stands at its block's marched pixel, `refresh` from the
        // block's corner.
        const float2 at = (float2(pixel) - float2(push.refresh)) / 4.0 + 0.5;
        value = marched.SampleLevel(at / push.march_size, 0.0);
    }

    Resolved resolved;
    resolved.layer = value;
    resolved.history = value;
    return resolved;
}

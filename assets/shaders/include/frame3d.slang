// The 3D frame's set 0, as `lenore-gpu/src/3d/uniforms.zig` and
// `frame_set.zig` lay it out: the camera, the instances, the frame's light and
// the joints. Every frame3d shader includes this and nothing from the stage-6
// set, so no feature of the old frame reaches the new one through an include.
//
// Each block is whole sixteen-byte rows, so std140 and std430 agree on it.

#include "bayer.slang"

struct Camera
{
    float4x4 view_projection;
    // xyz the eye; w the clock in seconds, folded into an hour.
    float4 position;
    // The view ray for device (x, y): front + right * x + up * y.
    float4 ray_right;
    float4 ray_up;
    float4 ray_front;
};

struct Instance
{
    float4x4 model;
    // Where this instance's joints begin in `joints`.
    uint joint_base;
    // Scalars, not a uint3, which would move the fields after it.
    uint material_index;
    uint padding_0;
    uint padding_1;
    // Carried for the stage-6 frame's motion; not read here.
    float4x4 previous_model;
};

struct Light
{
    // xyz toward the light that shades and casts the shadow; w one when it
    // shines and the shadow map holds its view.
    float4 toward;
    float4 direct;
    float4 ambient_sky;
    float4 ambient_ground;
    float4 zenith;
    float4 horizon;
    // rgb the fog's colour; w extinction per metre at the reference height.
    float4 fog;
    // x reference height, y scale height, z farthest distance, metres.
    float4 fog_shape;
    float4 sun_toward;
    // w the earthshine on the moon's unlit part.
    float4 moon_toward;
    // rgb radiance; w the cosine of the sun's angular radius, the sine of
    // the moon's.
    float4 sun_disc;
    float4 moon_disc;
    // The low cloud layer, which the sky draws and whose shadow falls on the
    // surfaces and the fog: x coverage, y opacity, z noise scale in metres, w
    // wind in m/s.
    float4 clouds;
    float4x4 shadow_view_projection;
    // x depth bias in the map's depth, y the most the normal offset moves a
    // point, in metres.
    float4 shadow;
    // xyz north in the moon's facing plane, w the moon map's mean albedo.
    float4 moon_north;
    // World rays to the star cube's frame.
    float4 star_rotation[3];
    // rgb zenith transmittance; w the stars' gain, zero drawing none.
    float4 star_air;
    // x the bands the direct light is cut into, below two leaving it smooth;
    // y the width of the dithered step between two bands, in texels, zero
    // leaving it hard; zw where the ordered pattern starts, in texels.
    float4 toon;
    // World space to the overhead map's clip space: the casters seen from
    // straight above, in forward depth.
    float4x4 overhead_view_projection;
    // w one when the overhead map holds a bake.
    float4 overhead;
    // The application's rows, for its own shaders; the engine's read none.
    float4 application[16];
    // The fog shader's volumes: four rows each for the engine's
    // (`lenore-scene`'s `fog_volume.Texels`), as it packs them for an
    // application's own.
    float4 fog_volumes[96];
};

[[vk::binding(0, 0)]] ConstantBuffer<Camera> camera;
[[vk::binding(1, 0)]] StructuredBuffer<Instance> instances;
[[vk::binding(2, 0)]] ConstantBuffer<Light> light;
[[vk::binding(3, 0)]] StructuredBuffer<float4x4> joints;

float cloudHash(float2 cell)
{
    uint2 bits = uint2(int2(cell));
    uint h = bits.x * 1597334677u ^ bits.y * 3812015801u;
    h = (h ^ (h >> 16)) * 2246822519u;
    h = (h ^ (h >> 13)) * 3266489917u;
    return float((h ^ (h >> 16)) >> 8) * (1.0 / 16777216.0);
}

float cloudNoise(float2 p)
{
    const float2 cell = floor(p);
    const float2 f = frac(p);
    const float2 w = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(cloudHash(cell), cloudHash(cell + float2(1, 0)), w.x),
        lerp(cloudHash(cell + float2(0, 1)), cloudHash(cell + float2(1, 1)), w.x), w.y);
}

// Metres above the world's origin the cloud layer lies at.
static const float cloud_base = 1500.0;

// How much of the layer covers the sky at `p` on its plane, in world metres:
// zero clear, one as opaque as the layer gets.
float cloudCover(float2 p)
{
    // Subtracting the wind translates a fixed noise feature along +x.
    p.x -= camera.position.w * light.clouds.w;
    p /= max(light.clouds.z, 1.0);
    const float noise = (2.0 * cloudNoise(p) + cloudNoise(p * 2.0)) / 3.0;
    const float threshold = lerp(1.12, -0.12, saturate(light.clouds.x));
    return smoothstep(threshold, threshold + 0.12, noise) * saturate(light.clouds.y);
}

// The share of the sun the cloud layer lets through to `position`: the cover
// where the ray toward the sun crosses the layer, so a shadow and the cloud
// the sky draws are the same field. One with no layer or no sun above it.
float cloudShadow(float3 position)
{
    if (light.clouds.x <= 0.0 || light.clouds.y <= 0.0 || light.toward.y <= 0.02)
        return 1.0;
    const float2 crossing = position.xz + light.toward.xz * ((cloud_base - position.y) / light.toward.y);
    return 1.0 - cloudCover(crossing);
}

// How much of the shadowing light reaches `position`, by `map`, the shadow
// map's set: one hardware comparison, which filters the four nearest texels
// bilinearly. The point is moved along the normal before it is projected,
// more the more the light grazes the surface (the normal-offset recipe: a
// texel's footprint stretches along a grazed surface), and its depth pulled
// toward the light, so a surface does not shadow itself. Outside the map, lit.
float visibility(Sampler2DShadow map, float3 position, float3 normal, float facing)
{
    const float3 offset = position + normal * (light.shadow.y * saturate(1.0 - facing));
    const float4 clip = mul(float4(offset, 1.0), light.shadow_view_projection);
    const float3 ndc = clip.xyz / clip.w;
    const float2 uv = ndc.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z > 1.0)
        return 1.0;
    return map.SampleCmpLevelZero(uv, ndc.z - light.shadow.x);
}

// N bands over [0, 1]: the lowest is unlit, the highest full, the rest evenly
// between, each covering an equal share of the input. The shadow map's
// filtered edge falls into one band or the next, so a shadow's edge is as
// hard as a band's.
//
// Within half the dither width of a step, measured in texels across the
// screen, the ordered pattern picks the band on either side, more of the
// upper one the higher the input. The width is taken in texels, not in
// bands: where the light changes slowly across a surface, a ground a few
// degrees off level, a width in bands would spread the pattern over metres.
// So a flat face lit evenly, whose light does not change across it, takes
// the nearer band whole.
//
// Where `fading` says the light is changing over time instead, the width is
// a whole band. A face the clouds' shadow is passing over changes from frame
// to frame, and taking the nearer band would make it jump a whole band at
// once; patterned, it moves from one band to the next by the pattern filling
// in.
float toon(float amount, float2 cell, bool fading)
{
    const float bands = light.toon.x;
    if (bands < 2.0)
        return amount;
    const float position = amount * bands;
    const float spread = fading ? 1.0 : min(light.toon.y * fwidth(position), 1.0);
    const float jitter = (bayerThreshold(cell + light.toon.zw) - 0.5) * spread;
    return clamp(floor(position + jitter) / (bands - 1.0), 0.0, 1.0);
}

// Linear fog toward `light.fog` over the optical depth between the eye and
// `position`, through a density that falls exponentially with height:
// rho(y) = density * exp(-(y - y0) / H). The integral along the segment is
// the density at the eye times the segment's length times the mean of the
// exponential over the height it crosses; for a level segment that mean is
// one, which the branch keeps from dividing by nothing.
float3 applyFog(float3 colour, float3 position)
{
    const float density = light.fog.w;
    if (density <= 0.0)
        return colour;
    const float3 eye = camera.position.xyz;
    const float distance = min(length(position - eye), light.fog_shape.z);
    const float scale = max(light.fog_shape.y, 1.0);
    // Below the reference height the density is held at the reference's, so
    // a deep valley does not fill with fog without bound.
    const float eye_height = max(eye.y - light.fog_shape.x, 0.0);
    const float rise = position.y - eye.y;
    const float at_eye = density * exp(-eye_height / scale);
    const float k = rise / scale;
    const float mean = abs(k) < 1e-3 ? 1.0 - 0.5 * k : (1.0 - exp(-k)) / k;
    const float depth = at_eye * distance * max(mean, 0.0);
    const float kept = exp(-depth);
    return colour * kept + light.fog.rgb * (1.0 - kept);
}

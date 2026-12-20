// The frame's lights block at the frame set's slot 2: every light, the local
// shadow layers, the ambient and the probe grid. Included by scene.slang,
// which shades surfaces by all of it, and sky.slang, which draws the ambient
// and the directional lights behind them; one declaration, so the two read one
// buffer at the same offsets.

#include "lights.slang"
#include "probe_grid.slang"

// Mirrors `uniforms.max_lights`. The array bounds the loop; `count.x` is how
// much of it holds a light, and the rest is not written by anyone.
static const uint max_lights = 16;

// Mirrors `uniforms.max_shadow_layers` and `uniforms.no_shadow_layer`.
static const uint max_shadow_layers = 24;
static const uint no_shadow_layer = 0xffffffff;

// Mirrors `uniforms.LocalShadow`.
struct LocalShadow
{
    // Zero switches every local lookup off.
    float strength;
    // In texels of the light's layer at the fragment's distance.
    float normal_offset_texels;
    // World units; zero is a point light's hard edge.
    float source_radius;
    float padding;
};

// Mirrors `uniforms.Ambient`: radiance from above and from below.
struct Ambient
{
    float3 sky;
    float reflected;
    float3 ground;
    float padding_1;
};

// Mirrors `uniforms.Halo`.
struct Halo
{
    float narrow;
    float narrow_degrees;
    float wide;
    float wide_degrees;
};

// Mirrors `uniforms.Clouds`; what each field means is said there.
struct Clouds
{
    float2 offset;
    float period;
    float cover;
    float base;
    float thickness;
    float density;
    float shape_period;
    float3 sun;
    float planet_radius;
    float3 toward_sun;
    uint frame;
    float3 haze;
    float detail_period;
    float wisps;
    float wisp_reach;
    float fog_density;
    float fog_height;
    float2 wind;
    float stretch;
    float shear;
    uint steps;
    uint least_steps;
    uint light_steps;
    uint padding;
};

// Mirrors uniforms.HighClouds.
struct HighClouds
{
    float2 offset;
    float period;
    float cover;
    float altitude;
    float cirrus_depth;
    float sheet_depth;
    float sheet;
    float2 wind;
    float macro_period;
    float planet_radius;
    float3 sun;
    float padding_sun;
    float3 haze;
    float padding_haze;
    float2 fibre_period;
    float fibre_contrast;
    float padding_fibres;
    float4 bend[18];
    float3 toward_sun;
    float padding_direction;
};

static const uint max_occluders = 32;

struct OccluderBox
{
    float3 min;
    float padding_min;
    float3 max;
    float padding_max;
};

struct BoxOcclusionParams
{
    uint count;
    float radius;
    uint2 padding;
};

// Mirrors uniforms.Moon.
struct Moon
{
    float3 toward_moon;
    uint light_index;
    float3 toward_sun;
    float earthshine;
    float3 north;
    float albedo_mean;
    float3 radiance;
    float sin_radius;
};

struct Stars
{
    float4 to_sky[3];
    float3 zenith_transmittance;
    float gain;
    float map_gain;
    float sigma_pixels;
    uint cells_per_face;
    uint count;
};

struct LightsUbo
{
    uint4 count; // x = live lights, yzw are the array's alignment
    Light lights[max_lights];
    LocalShadow local_shadow;
    // World space to each local layer's clip space, from `LocalShadowFit`.
    float4x4 shadow_view_projection[max_shadow_layers];
    Ambient ambient;
    // Where the probes stand; `enabled` zero is no field.
    ProbeGridParams probe_grid;
    // Mirrors `uniforms.Debug`: x is the `DebugView`, zero the shaded frame;
    // y is the temporary `probe_test` bits. The engine packs the sun's
    // screen-space visibility blend per frame as float bits in z. w is padding.
    uint4 debug;
    Halo halo;
    Clouds clouds;
    HighClouds high_clouds;
    BoxOcclusionParams box_occlusion;
    OccluderBox occluders[max_occluders];
    Stars stars;
    Moon moon;
};

[[vk::binding(2, 0)]] ConstantBuffer<LightsUbo> lights;

// The ambient's radiance along `direction`: ground straight down, sky straight
// up, linear in the direction's height between.
float3 ambientRadiance(float3 direction)
{
    return lerp(lights.ambient.ground, lights.ambient.sky, direction.y * 0.5 + 0.5);
}

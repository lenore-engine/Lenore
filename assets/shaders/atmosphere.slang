// The physical sky into the environment cube: one thread a texel of level zero,
// marching the atmosphere along the texel's direction. `pass/atmosphere.zig`
// dispatches it when the sun moves and blits the mips after it; the transport
// itself is `include/atmosphere.slang`.

[[vk::binding(0, 0)]]
Sampler2D transmittance_lut;

[[vk::binding(1, 0)]]
Sampler2D multiple_lut;

#include "include/atmosphere.slang"

[[vk::binding(2, 0)]]
StructuredBuffer<Atmosphere> model;

// Level zero's six faces as an array, written once per texel. The format is
// stated rather than left to the image, so the device needs no support for
// storage images written without one.
[[vk::binding(3, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2DArray<float4> sky_cube;

// Mirrors `atmosphere.Push`: toward the sun and its irradiance above the
// atmosphere, which the march is linear in, and the airglow's zenith
// radiance, which is not scaled by the sun.
struct Push
{
    float3 toward_sun;
    float top;
    float3 toward_moon;
    float moon_top;
    float3 airglow;
    float pad;
};

[[vk::push_constant]]
ConstantBuffer<Push> push;

// `atmosphere.extent`.
static const float extent = 128.0;

[shader("compute")]
[numthreads(8, 8, 1)]
void atmosphereMain(uint3 id : SV_DispatchThreadID)
{
    const float3 direction = cubeDirection(id.z, (float2(id.xy) + 0.5) / extent);
    float3 radiance = integrate(model[0], direction, push.toward_sun) * push.top;
    if (push.moon_top > 0.0)
        radiance += integrate(model[0], direction, push.toward_moon) * push.moon_top;
    sky_cube[id] = float4(radiance + airglow(model[0], direction) * push.airglow, 1.0);
}

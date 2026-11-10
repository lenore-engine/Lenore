// The 3D frame's output (`lenore-gpu/src/3d/output.zig`): each texel's
// display colour from the frame's targets, composed by a style file
// (`lenore`'s `build.zig`, `style`): `compose.slang` gives
// `compose(Composition)`. It may read `output` and `style_texture`, declared
// here, and call the helpers of `include/tonemap.slang` and
// `include/bayer.slang`. The engine's own tone-maps the surfaces and lays the
// fog over them, then the glaze over both.

#include "include/bayer.slang"
#include "include/fog_target.slang"
#include "include/tonemap.slang"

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

[[vk::binding(0, 0)]] Sampler2D hdr;
// The style's own texture (`Engine.setStyleTexture`), black until one is set.
[[vk::binding(1, 0)]] Sampler2D style_texture;
// The fog pass's light (rgb) and transmittance (a), at half the colour's
// extent each way (`targets.fogExtent`).
[[vk::binding(2, 0)]] Sampler2D fog;
// The display colour at the render extent, written by `resolveMain` under
// enlargement.
[[vk::binding(3, 0)]] Sampler2D resolved;
// The frame's depth, reversed, at the colour's extent: what tells a fog texel
// marched to the same surface as a colour texel from one marched past it.
[[vk::binding(4, 0)]] Sampler2D depth;
// The application's translucent draws (`lenore-gpu/src/3d/glaze.zig`): rgb
// light multiplied by its coverage, a the coverage, at the colour's extent.
[[vk::binding(5, 0)]] Sampler2D glaze;
// What the style's surfaces said of each texel beside its light
// (`style/surface.slang`), zero where no surface stands.
[[vk::binding(6, 0)]] Sampler2D style_target;

struct OutputPushConstants
{
    // x the exposure.
    float4 exposure;
    // Whole-pixel enlargement: output pixels per texel, the margin in texels,
    // then the shift in texels, x right and y down. A zero scale stretches the
    // target over the image instead.
    float4 pixel;
    // xy where the ordered pattern starts, in texels, so noise laid on the
    // texels stays on the world as the view pans. z the output pixels a
    // texel is shown over when the picture is enlarged about its middle past
    // the whole scale, zero for the scale. w not read.
    float4 pattern;
    // The style's own rows, as the application packs them.
    float4 compose[4];
};
[[vk::push_constant]] ConstantBuffer<OutputPushConstants> output;

// One texel as a style's `compose` takes it.
struct Composition
{
    // The surfaces' light, in the colour target's scale.
    float3 radiance;
    // The fog's light (rgb) and transmittance (a) in front of the surface,
    // brought back to the colour's extent.
    float4 fog;
    // The glaze: light multiplied by its coverage, and the coverage.
    float4 glaze;
    // What the surfaces' style said of the texel.
    float4 style;
    // The texel, for noise that keeps to the texel grid; patterns start at
    // `output.pattern.xy` from it.
    float2 cell;
};

#include "compose.slang"

// One texel's display colour. `cell` is the texel, for noise that keeps to
// the texel grid.
float3 shade(float2 uv, float2 cell)
{
    float width, height;
    hdr.GetDimensions(width, height);
    const int2 texel = int2(min(floor(uv * float2(width, height)), float2(width, height) - 1.0));
    Composition composition;
    composition.radiance = hdr.SampleLevel(uv, 0.0).rgb;
    composition.fog = fogAt(fog, depth, texel);
    composition.glaze = glaze.Load(int3(texel, 0));
    composition.style = style_target.Load(int3(texel, 0));
    composition.cell = cell;
    return compose(composition);
}

// Under enlargement, every texel once at the render extent into the
// targets' display image, which the enlarging draw then only reads: each
// texel covers scale x scale output pixels, and the composition would
// otherwise run for every one of them.
[shader("fragment")]
float4 resolveMain(Varying varying) : SV_Target
{
    float width, height;
    hdr.GetDimensions(width, height);
    const float2 cell = floor(varying.position.xy);
    return float4(shade((cell + 0.5) / float2(width, height), cell), 1.0);
}

[shader("fragment")]
float4 fragmentMain(Varying varying) : SV_Target
{
    if (output.pixel.x > 0.0)
    {
        // The centre of one texel, where a tap weighs that texel alone.
        float width, height;
        resolved.GetDimensions(width, height);
        // The image's middle stays on the same texel whatever the zoom.
        const float zoom = output.pattern.z > 0.0 ? output.pattern.z : output.pixel.x;
        const float2 middle = (float2(width, height) - 2.0 * output.pixel.y) * output.pixel.x * 0.5;
        const float2 texel = floor((varying.position.xy - middle) / zoom + middle / output.pixel.x + output.pixel.y + output.pixel.zw);
        return float4(resolved.SampleLevel((texel + 0.5) / float2(width, height), 0.0).rgb, 1.0);
    }
    return float4(shade(varying.uv, floor(varying.position.xy)), 1.0);
}

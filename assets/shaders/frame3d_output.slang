// ACES matrices and fit: BakingLab/ACES.hlsl, Stephen Hill / MJP (MIT).
// https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
// Copyright (c) 2016 MJP
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "include/bayer.slang"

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
// `lenore-scene`'s `palette.Texels`: OKLab on the first row, the display
// colour on the second, one colour per column.
[[vk::binding(1, 0)]] Sampler2D palette;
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

struct OutputPushConstants
{
    float exposure;
    float vibrance;
    float saturation;
    float contrast;
    // Whole-pixel enlargement: output pixels per texel, the margin in texels,
    // then the shift in texels, x right and y down. A zero scale stretches the
    // target over the image instead.
    float4 pixel;
    // x the palette's colours, zero leaving the colour as it is; y what the
    // chroma axes, a and b, are scaled by before distances are taken, one
    // being OKLab as it is; z one when the fog's colour is mapped too; w how
    // near the boundary between the two nearest colours the pattern mixes
    // them, as a share of the way between them either side of the midpoint.
    float4 palette;
    // xy where the ordered pattern starts, in texels, so noise laid on the
    // texels stays on the world as the view pans. zw not read.
    float4 pattern;
};
[[vk::push_constant]] ConstantBuffer<OutputPushConstants> output;

// Mellow's GLSL constructor lists columns. These Slang constructors list rows,
// transposed from those lists, and mul(matrix, colour) multiplies a column
// vector on the right, as BakingLab does. -matrix-layout-row-major controls
// storage, not this algebra (Slang User Guide, "Two conventions of matrix
// transform math"). These constants do not cross the host/shader boundary.
static const float3x3 ACESInputMat = float3x3(
    0.59719, 0.35458, 0.04823,
    0.07600, 0.90834, 0.01566,
    0.02840, 0.13383, 0.83777);
static const float3x3 ACESOutputMat = float3x3(
    1.60475, -0.53108, -0.07367,
    -0.10208, 1.10813, -0.00605,
    -0.00327, -0.07276, 1.07602);

float3 RRTAndODTFit(float3 v)
{
    return (v * (v + 0.0245786) - 0.000090537) /
        (v * (0.983729 * v + 0.4329510) + 0.238081);
}

float3 aces(float3 colour)
{
    colour = mul(ACESInputMat, colour);
    colour = RRTAndODTFit(colour);
    return saturate(mul(ACESOutputMat, colour));
}

float encodeChannel(float linear_value)
{
    return linear_value <= 0.0031308
        ? linear_value * 12.92
        : 1.055 * pow(linear_value, 1.0 / 2.4) - 0.055;
}

float3 encodeSrgb(float3 linear_value)
{
    return float3(
        encodeChannel(linear_value.x),
        encodeChannel(linear_value.y),
        encodeChannel(linear_value.z));
}

// Grading and dither after Mellow (TheCMK, MIT; https://modrinth.com/shader/mellow),
// as BalancedGlow carries it: program/final.fsh applies them to the
// display-encoded colour, lib/tonemap.glsl with Rec. 601 luma weights.
float luma(float3 colour)
{
    return dot(colour, float3(0.299, 0.587, 0.114));
}

float3 applyVibrance(float3 colour, float intensity)
{
    const float low = min(colour.r, min(colour.g, colour.b));
    const float high = max(colour.r, max(colour.g, colour.b));
    // Weighted toward dull midtones: saturated and bright pixels move least.
    const float weight = (1.0 - saturate(high - low)) * saturate(1.0 - high) * luma(colour) * 5.0;
    return lerp(colour, lerp((low + high).xxx * 0.5, colour, intensity), weight);
}

float3 grade(float3 colour)
{
    colour = applyVibrance(colour, output.vibrance);
    colour = lerp(luma(colour).xxx, colour, output.saturation);
    return (colour - 0.5) * output.contrast + 0.5;
}

// Interleaved gradient noise (Jimenez 2014), half a step of the 8-bit target
// either way, so dark gradients do not band.
float gradientNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Display colour to OKLab, the forward of `lenore-scene`'s `palette.oklab`
// (Ottosson, "Converting from linear sRGB to Oklab") after the sRGB decode.
float decodeChannel(float encoded)
{
    return encoded <= 0.04045 ? encoded / 12.92 : pow((encoded + 0.055) / 1.055, 2.4);
}

float3 oklab(float3 display)
{
    const float3 c = float3(decodeChannel(display.r), decodeChannel(display.g), decodeChannel(display.b));
    const float l = pow(0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b, 1.0 / 3.0);
    const float m = pow(0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b, 1.0 / 3.0);
    const float s = pow(0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b, 1.0 / 3.0);
    return float3(
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s);
}

// The nearest palette colour in OKLab, or near the boundary between the two
// nearest the one the ordered pattern picks for `cell`: the second as often
// as the colour is near it, reaching half at the midpoint. The rest of the
// way a colour takes the nearer, so an even face stays one flat colour, and
// one whose light changes over time crosses to the next by the pattern
// filling in rather than all at once.
float3 mapToPalette(float3 display, float2 cell)
{
    const uint count = uint(output.palette.x);
    float width, height;
    palette.GetDimensions(width, height);
    // Muted colours differ on a and b by hundredths and on L by tenths, so
    // plain OKLab picks almost by lightness alone and a muted picture comes
    // out in whichever hue the palette has most of at each lightness.
    // Scaling a and b weighs hue against lightness.
    const float3 metric = float3(1.0, output.palette.y, output.palette.y);
    const float3 lab = oklab(saturate(display)) * metric;
    uint nearest = 0;
    uint second = 0;
    float nearest_distance = 1e30;
    float second_distance = 1e30;
    for (uint index = 0; index < count; index++)
    {
        const float3 offset = palette.SampleLevel(float2((index + 0.5) / width, 0.25), 0.0).xyz * metric - lab;
        const float distance = dot(offset, offset);
        if (distance < nearest_distance)
        {
            second = nearest;
            second_distance = nearest_distance;
            nearest = index;
            nearest_distance = distance;
        }
        else if (distance < second_distance)
        {
            second = index;
            second_distance = distance;
        }
    }
    const float band = output.palette.w;
    if (band > 0.0 && count > 1)
    {
        // How far toward the second the colour stands: zero on the nearest,
        // one half at the midpoint.
        const float near = sqrt(nearest_distance);
        const float toward = near / max(near + sqrt(second_distance), 1e-6);
        const float share = saturate((toward - 0.5 + band) / (2.0 * band));
        if (bayerThreshold(cell) < share)
            nearest = second;
    }
    return palette.SampleLevel(float2((nearest + 0.5) / width, 0.75), 0.0).rgb;
}

float3 display(float3 radiance)
{
    return grade(encodeSrgb(aces(radiance * output.exposure)));
}

// How far apart, as a share of the nearer depth, two depths may be and still
// belong to one surface. A floor seen at a slant changes by a few thousandths
// over the four texels a fog texel covers; a figure standing a metre off it
// changes by a few hundredths (Rogue, an orthographic camera reaching 80 m).
static const float same_surface = 0.01;

// The depth the fog pass marched fog texel `texel` to: the nearest of the four
// colour texels it covers, by the rule `frame3d_fog.slang` follows.
float fogDepth(int2 texel)
{
    uint width, height;
    depth.GetDimensions(width, height);
    const int2 last = int2(width, height) - 1;
    const int2 corner = texel * 2;
    float nearest = 0.0;
    for (int y = 0; y < 2; y++)
    {
        for (int x = 0; x < 2; x++)
            nearest = max(nearest, depth.Load(int3(min(corner + int2(x, y), last), 0)).r);
    }
    return nearest;
}

// The fog at colour texel `cell`, from the four fog texels around it. Where
// all four were marched to this texel's surface they blend bilinearly, which
// keeps the veil smooth; across an edge the one marched nearest to this
// texel's depth is taken alone, so a figure in the fog keeps the fog in front
// of it and the floor beside it keeps the fog that reaches the floor.
float4 fogAt(int2 cell)
{
    uint width, height;
    fog.GetDimensions(width, height);
    const int2 last = int2(width, height) - 1;
    // This texel's centre among the fog texels' centres.
    const float2 at = (float2(cell) + 0.5) * 0.5 - 0.5;
    const int2 base = int2(floor(at));
    const float2 f = at - float2(base);
    const float here = depth.Load(int3(cell, 0)).r;

    float4 blended = float4(0.0, 0.0, 0.0, 0.0);
    float4 closest = float4(0.0, 0.0, 0.0, 1.0);
    float closest_gap = 1e30;
    float widest_gap = 0.0;
    for (int y = 0; y < 2; y++)
    {
        for (int x = 0; x < 2; x++)
        {
            const int2 texel = clamp(base + int2(x, y), int2(0, 0), last);
            const float4 value = fog.Load(int3(texel, 0));
            const float weight = (x == 0 ? 1.0 - f.x : f.x) * (y == 0 ? 1.0 - f.y : f.y);
            const float gap = abs(fogDepth(texel) - here);
            blended += value * weight;
            widest_gap = max(widest_gap, gap);
            if (gap < closest_gap)
            {
                closest_gap = gap;
                closest = value;
            }
        }
    }
    return widest_gap <= same_surface * max(here, 1e-4) ? blended : closest;
}

// One texel's display colour: the surfaces take the palette; the fog's
// opacity does not, and neither does the glaze, laid over both the same way.
// Each is the surfaces' scale of light, tone-mapped as they are. It is laid over them afterwards in display colour,
// smooth, as a painter glazes atmosphere over a drawing: its gradient is
// what tells how deep a thing stands in it, and a palette would cut that
// gradient into steps. Its colour may take the palette on its own, which
// turns its light and shade into a few flat tones while the veil stays
// smooth. `cell` is the texel, for noise that keeps to the texel grid.
float3 shade(float2 uv, float2 cell)
{
    float3 surface = display(hdr.SampleLevel(uv, 0.0).rgb);
    if (output.palette.x >= 1.0)
        surface = mapToPalette(surface, cell + output.pattern.xy);
    // Half an 8-bit step of noise, so a long shallow gradient does not band.
    const float noise = (gradientNoise(cell + output.pattern.xy * 4.0) - 0.5) / 255.0;
    float width, height;
    hdr.GetDimensions(width, height);
    const float4 haze = fogAt(int2(min(floor(uv * float2(width, height)), float2(width, height) - 1.0)));
    const float opacity = 1.0 - haze.a;
    if (opacity > 1e-4)
    {
        // The light the fog sends back per unit of its opacity: its colour.
        float3 tint = display(haze.rgb / opacity);
        if (output.palette.x >= 1.0 && output.palette.z > 0.5)
            tint = mapToPalette(tint, cell + output.pattern.xy);
        surface = lerp(surface, tint, opacity);
    }
    const float4 laid = glaze.Load(int3(int2(min(floor(uv * float2(width, height)), float2(width, height) - 1.0)), 0));
    if (laid.a > 1e-4)
        surface = lerp(surface, display(laid.rgb / laid.a), saturate(laid.a));
    return surface + noise;
}

// Under enlargement, every texel once at the render extent into the
// targets' display image, which the enlarging draw then only reads: each
// texel covers scale x scale output pixels, and the palette search would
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
        const float2 texel = floor(varying.position.xy / output.pixel.x + output.pixel.y + output.pixel.zw);
        return float4(resolved.SampleLevel((texel + 0.5) / float2(width, height), 0.0).rgb, 1.0);
    }
    return float4(shade(varying.uv, floor(varying.position.xy)), 1.0);
}

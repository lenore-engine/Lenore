#include "include/fullscreen.slang"
#include "include/tonemap.slang"

// The HDR scene target, written by the main pass and read here.
[[vk::binding(0, 0)]]
Sampler2D scene;

// The finest level of the bloom chain, at half this pass's resolution. Read by
// one of the two fragment entry points below; the other does not name it, which
// is what makes a recording with no chain behind it a different pipeline rather
// than a multiplication by zero.
[[vk::binding(1, 0)]]
Sampler2D bloom_chain;

// `overlay_glow.Tape`, whose layout it mirrors.
struct OverlayTape
{
    float curve;
    float chroma;
    float noise;
    float time;
    float tear;
};

// `overlay_glow.Block`: the tape, then the overlay composite's dark rows, one
// in every `scanline_period` pixels, each kept to `1 - scanline_depth` of its
// light. A period below two draws none.
struct OverlayBlock
{
    OverlayTape tape;
    float scanline_period;
    float scanline_depth;
};

struct PostPushConstants
{
    float exposure;

    // What the chain's finest level is multiplied by. It carries the intensity
    // and the reciprocal of the series the chain's upsample generates, so that
    // a window admitting one level fewer does not dim the glow.
    float bloom;

    // `post.Tone`: 0 PBR Neutral, 1 ACES. Read by the two present entry points.
    uint tone;
    float reserved;

    // The overlay composite's block. At offset 16, where an application's
    // bytes start (`post.application_offset`); every other entry point leaves
    // them to the application and does not read them.
    OverlayBlock overlay;
};

[[vk::push_constant]]
ConstantBuffer<PostPushConstants> post;

// KhronosGroup/ToneMapping, PBR_Neutral specification, with the toe taken
// per channel (`post.toneMap` says why).
float3 toneMapPbrNeutral(float3 colour)
{
    colour = select(colour < 0.08, 6.25 * colour * colour, colour - 0.04);

    const float start_compression = 0.8 - 0.04;
    const float peak = max(colour.r, max(colour.g, colour.b));
    if (peak < start_compression)
        return colour;

    const float distance_to_white = 1.0 - start_compression;
    const float compressed_peak = 1.0 - distance_to_white * distance_to_white /
        (peak + distance_to_white - start_compression);
    colour *= compressed_peak / peak;

    const float desaturation = 1.0 - 1.0 / (0.15 * (peak - compressed_peak) + 1.0);
    return lerp(colour, float3(compressed_peak), desaturation);
}

// Interleaved gradient noise (Jimenez, "Next Generation Post Processing in
// Call of Duty: Advanced Warfare", SIGGRAPH 2014), in [0, 1).
float interleavedGradient(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// The step of the eight-bit formats the swapchain offers (`display_formats`).
static const float display_step = 1.0 / 255.0;

// The operator's input is non-negative linear radiance, so the clamp is where
// the two entry points below meet rather than something either repeats.
//
// Less than half a step of noise either way goes on last, in display colour,
// where the target rounds: a slow gradient, a sky's, then has no edges between
// steps, and a colour that falls on a step, black and white among them, stays
// on it. The noise keeps to the pixel, so a still picture is still.
float4 present(float3 radiance, float2 pixel)
{
    const float3 exposed = max(radiance, 0.0);
    const float3 mapped = post.tone == 1 ? aces(exposed) : toneMapPbrNeutral(exposed);
    return float4(encodeSrgb(mapped) + (interleavedGradient(pixel) - 0.5) * display_step, 1.0);
}

[shader("fragment")]
float4 fragmentMain(Varying varying) : SV_Target
{
    return present(scene.Sample(varying.uv).rgb * post.exposure, varying.position.xy);
}

// The same, with the bloom chain composited in.
//
// Added before the operator and not after. The core of a bright emitter and the
// glow around it are then compressed by one curve, which is what leaves the
// core white and lets the tail keep its hue; adding afterwards would lay a flat
// wash of the emitter's colour over an already mapped picture.
//
// The chain is not exposed again. Its first step multiplied by this same value,
// which is what puts the threshold it applied in the units that will be
// displayed as white.
[shader("fragment")]
float4 bloomFragmentMain(Varying varying) : SV_Target
{
    const float3 radiance = scene.Sample(varying.uv).rgb * post.exposure;
    const float3 glow = bloom_chain.Sample(varying.uv).rgb * post.bloom;
    return present(radiance + glow, varying.position.xy);
}

// How much light a row keeps under the scanlines. The last row of each period
// is the dark one, so a period's first row is lit and the pattern starts at the
// top edge with light. `position.y` lies inside the pixel's row, at its
// centre or its edge, so its floor is the row either way.
//
// Over the sum and not the picture alone: the glow is striped with what it
// comes from, as a screen's would be, and the coverage is left as it was, so a
// dark row of a panel is darker and not more transparent.
float scanline(float y)
{
    if (post.overlay.scanline_period < 2.0)
        return 1.0;
    const float row = fmod(floor(y), post.overlay.scanline_period);
    return row >= post.overlay.scanline_period - 1.0 ? 1.0 - post.overlay.scanline_depth : 1.0;
}

// The bloom chain laid over a two-dimensional application's picture, which is
// display colour already and premultiplied: no exposure, no operator and no
// encoding, because nothing under it is radiance.
//
// The glow adds to the colour and leaves the coverage as it was. Where the
// picture is uncovered that writes colour with no alpha, which a compositor
// blending premultiplied colour adds onto whatever is behind the surface
// (wayland.xml, wl_buffer: alpha is premultiplied unless otherwise
// specified), so the halo lights the desktop rather than darkening it.
//
// The sum is taken in display colour rather than linear light, so a halo is
// brighter near its source than the same chain over radiance would be. It is
// a look, and the intensity is what tunes it.
[shader("fragment")]
float4 overlayFragmentMain(Varying varying) : SV_Target
{
    if (post.overlay.tape.curve > 0.0 || post.overlay.tape.chroma > 0.0 || post.overlay.tape.noise > 0.0 || post.overlay.tape.tear > 0.0)
        return played(varying);
    const float4 picture = scene.Sample(varying.uv);
    const float3 glow = bloom_chain.Sample(varying.uv).rgb * post.bloom;
    return float4(scanline(varying.position.y) * (picture.rgb + glow), picture.a);
}

// From zero to one for a point, the same for the same point. Dave Hoskins,
// "Hash without Sine" (2014), hash12.
float hash(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

// The picture and its glow at `uv`, red and blue `chroma` pixels apart.
float4 composite(float2 uv, float chroma_uv)
{
    const float4 middle = scene.Sample(uv);
    const float red = scene.Sample(uv + float2(chroma_uv, 0.0)).r;
    const float blue = scene.Sample(uv - float2(chroma_uv, 0.0)).b;
    const float3 glow = bloom_chain.Sample(uv).rgb * post.bloom;
    return float4(float3(red, middle.g, blue) + glow, middle.a);
}

// How far, in pixels, the chunk of the picture holding row `y` is torn
// sideways. Cells of rows, each cut in two at a height of its own, so chunks
// differ in height and a third of them are out of place; and thin slices over
// them, fewer and shifted less. A new tear twenty times a second.
float torn(float y, float time)
{
    const float step = floor(time * 20.0);
    const float cell = floor(y / 36.0);
    const float cut = hash(float2(cell + 19.0, step)) * 36.0;
    const float chunk = cell * 2.0 + (y - cell * 36.0 > cut ? 1.0 : 0.0);
    float shift = 0.0;
    if (hash(float2(chunk, step)) < 0.33)
        shift += (hash(float2(step, chunk + 7.0)) - 0.5) * 2.0;
    const float slice = floor(y / 4.0);
    if (hash(float2(slice + 41.0, step)) < 0.1)
        shift += (hash(float2(step, slice + 3.0)) - 0.5) * 0.7;
    return round(shift * post.overlay.tape.tear);
}

// The overlay composite as worn tape on a curved tube plays it
// (`overlay_glow.Tape`).
float4 played(Varying varying)
{
    const float curve = post.overlay.tape.curve;
    const float chroma = post.overlay.tape.chroma;
    const float noise = post.overlay.tape.noise;
    const float time = post.overlay.tape.time;
    float2 size;
    scene.GetDimensions(size.x, size.y);

    // Each point is read from further out the further it is from the middle,
    // so the picture bows and its corners, read from past its edge, go.
    float2 centred = varying.uv * 2.0 - 1.0;
    centred *= 1.0 + curve * dot(centred, centred);
    float2 uv = centred * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0))
        return float4(0.0, 0.0, 0.0, 1.0);

    // Pairs of rows shaken sideways, a few at a time and more with more
    // noise, changing thirty times a second; and a band rolling down that
    // drags what it crosses.
    const float row = floor(uv.y * size.y * 0.5);
    const float frame = floor(time * 30.0);
    float shift = 0.0;
    if (hash(float2(row, frame)) > 1.0 - noise * 0.35)
        shift += (hash(float2(frame, row)) - 0.5) * noise * 24.0;
    const float band = abs(uv.y - frac(time * 0.45));
    const float in_band = saturate(1.0 - band / 0.05);
    shift += in_band * noise * 14.0;
    if (post.overlay.tape.tear > 0.0)
        shift += torn(uv.y * size.y, time);
    uv.x += shift / size.x;
    // A chunk torn past the edge leaves nothing behind, not the edge's pixels
    // drawn out.
    if (post.overlay.tape.tear > 0.0 && (uv.x < 0.0 || uv.x > 1.0))
        return float4(0.0);

    float4 picture = composite(uv, chroma / size.x);
    // Grain over what is drawn, brighter in the band; none where nothing is,
    // so it does not light what lies behind the surface.
    const float grain = (hash(varying.position.xy + frame * 17.0) - 0.5) * noise * (0.35 + in_band * 0.5);
    picture.rgb += grain * picture.a;
    return float4(scanline(varying.position.y) * max(picture.rgb, 0.0), picture.a);
}

// The fog pass's image (`lenore-gpu/src/3d/fog.zig`) read back at the colour's
// extent: by the output, which lays it over the surfaces, and by the glaze's
// draws, which take the part of it in front of themselves.
//
// The image holds, at half the colour's extent each way, the light the fog
// sends toward the eye between the near plane and the surface (rgb) and the
// share of the surface it lets through (a).

#pragma once

// How far apart, as a share of the nearer depth, two depths may be and still
// belong to one surface. A floor seen at a slant changes by a few thousandths
// over the four texels a fog texel covers; a figure standing a metre off it
// changes by a few hundredths (Rogue, an orthographic camera reaching 80 m).
static const float same_surface = 0.01;

// The depth the fog pass marched fog texel `texel` to: the nearest of the four
// colour texels it covers, by the rule `frame3d_fog.slang` follows. `depth` is
// the frame's, reversed, at the colour's extent.
float fogDepth(Sampler2D depth, int2 texel)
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
float4 fogAt(Sampler2D fog, Sampler2D depth, int2 cell)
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
            const float gap = abs(fogDepth(depth, texel) - here);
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

// The fog in front of a translucent draw standing `share` of the way along
// the march from the near plane to the surface behind it, from `haze`, the fog
// to that surface (`fogAt`). The medium is taken as even along the ray: the
// stretch in front lets through the whole's transmittance to the power
// `share` and sends the same light per unit of its opacity. A fog lying on
// the ground, densest at the surface, is so given too thick in front of a
// draw that stands above it.
float4 fogFront(float4 haze, float share)
{
    const float part = saturate(share);
    const float through = pow(saturate(haze.a), part);
    const float opacity = 1.0 - haze.a;
    const float3 light = opacity > 1e-4 ? haze.rgb * ((1.0 - through) / opacity) : haze.rgb * part;
    return float4(light, through);
}

// A glaze draw's light, multiplied by its coverage as the glaze holds it, seen
// through `front` (`fogFront`). The output lays the glaze over the surfaces
// with the whole fog already on them, and the fog behind the draw is then
// covered as the surface is, so what the draw lays down carries only the fog
// in front of it: its own light let through, and the fog's light where it
// covers.
float3 fogLaid(float3 light, float coverage, float4 front)
{
    return light * front.a + front.rgb * coverage;
}

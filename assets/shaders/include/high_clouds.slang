#pragma once
#include "shell.slang"

[[vk::binding(17, 1)]] Sampler2D high_cloud_map;
[[vk::binding(18, 1)]] Sampler2D high_cloud_fibres;

float highCloudShare(float share, float value, float edge)
{
    if (share <= 0.0) return 0.0;
    if (share >= 1.0) return 1.0;
    return smoothstep(1.0 - share - edge, 1.0 - share + edge, value);
}

float highPsi(HighClouds layer, float along, float across)
{
    float psi = across;
    for (int i = 0; i < 18; ++i) {
        const float4 wave = layer.bend[i];
        // Divide before reducing cycles so horizon metres and drift keep a
        // small sine argument in f32, as in the host lookup.
        const float cycles = (wave.x * along + wave.y * across) / layer.period;
        psi += wave.z * sin(6.28318530718 * frac(cycles) + wave.w);
    }
    return psi;
}

float highCloudDepth(HighClouds layer, float2 world)
{
    const float2 perp = float2(-layer.wind.y, layer.wind.x);
    const float2 p = float2(dot(world, layer.wind), dot(world, perp)) - layer.offset;
    const float4 macro = high_cloud_map.Sample(p / layer.macro_period + float2(0.37, 0.71));
    const float mask = highCloudShare(layer.cover, macro.b, 0.08);
    const float share = highCloudShare(layer.sheet, macro.a, 0.1);
    const float psi = highPsi(layer, p.x, p.y);
    // The veil shares psi so its streaks bend with the cirrus.
    const float4 density = high_cloud_map.Sample(float2(p.x, psi) / layer.period);
    const float fibres = high_cloud_fibres.Sample(float2(p.x, psi) / layer.fibre_period).r;
    const float cirrus = density.r * (1.0 - layer.fibre_contrast + layer.fibre_contrast * fibres);
    return mask * (layer.cirrus_depth * cirrus * (1.0 - share) + layer.sheet_depth * density.g * share);
}

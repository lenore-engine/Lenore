// Copyright 2023 Sony Interactive Entertainment.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Ported to Slang for Lenore with specialization constants for the march.

#define WAVE_SIZE 64
[SpecializationConstant]
[vk::constant_id(0)]
const int SAMPLE_COUNT = 60;
[SpecializationConstant]
[vk::constant_id(1)]
const int HARD_SHADOW_SAMPLES = 4;
[SpecializationConstant]
[vk::constant_id(2)]
const int FADE_OUT_SAMPLES = 8;
#include "include/bend_sss.slang"

struct ScreenShadowPushConstants
{
    float4 light_coordinate;
    int2 wave_offset;
    float2 inverse_extent;
    float surface_thickness;
    float bilinear_threshold;
    float contrast;
    uint ignore_edges;
};
[[vk::push_constant]] ConstantBuffer<ScreenShadowPushConstants> push;
[[vk::binding(0, 0)]] Sampler2D depth_map;
[[vk::binding(1, 0), vk::image_format("r8")]] RWTexture2D<float> shadow_output;

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    DispatchParameters p;
    p.SetDefaults();
    p.SurfaceThickness = push.surface_thickness;
    p.BilinearThreshold = push.bilinear_threshold;
    p.ShadowContrast = push.contrast;
    p.IgnoreEdgePixels = push.ignore_edges != 0;
    p.LightCoordinate = push.light_coordinate;
    p.WaveOffset = push.wave_offset;
    p.InvDepthTextureSize = push.inverse_extent;
    p.NearDepthValue = 1;
    p.FarDepthValue = 0;
    p.DepthTexture = depth_map;
    p.OutputTexture = shadow_output;
    WriteScreenSpaceShadow(p, int3(group), int(lane));
}

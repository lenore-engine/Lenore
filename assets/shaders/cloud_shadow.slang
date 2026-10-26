// One texel per cloud-base crossing, rebuilt before the shaded pass.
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

#include "include/lights_block.slang"
#include "include/clouds.slang"

struct ShadowPushConstants { uint light; };
[[vk::push_constant]] ConstantBuffer<ShadowPushConstants> push;

[shader("vertex")]
float4 vertexMain(uint index : SV_VertexID) : SV_Position
{
    const float2 uv = float2((index << 1) & 2, index & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float2 fragmentMain(float4 position : SV_Position) : SV_Target0
{
    const float3 to_light = -lights.lights[push.light].direction;
    if (to_light.y <= 0.0) return float2(1.0, 0.0);
    const float2 origin = cloudShadowOrigin(lights.clouds, camera.position.xyz, to_light);
    const float2 key = origin + position.xy * cloud_shadow_texel;
    return cloudTransmission(cloudOpticalDepth(lights.clouds, float3(key.x, lights.clouds.base, key.y), to_light, 16));
}

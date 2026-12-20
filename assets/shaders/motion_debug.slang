#include "include/fullscreen.slang"

[[vk::binding(0, 0)]]
Texture2D<float2> motion_vectors;

[shader("fragment")]
float4 fragmentMain(Varying varying) : SV_Target
{
    const float2 m = motion_vectors.Load(int3(int2(varying.position.xy), 0));
    return float4(0.5 + 20 * m.x, 0.5 + 20 * m.y, 0.5, 1.0);
}

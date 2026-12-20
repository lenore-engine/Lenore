#include "include/temporal.slang"
#include "include/procedural.slang"
#define LENORE_SUN_SHADOW_UNIFORM_BINDING 1
#define LENORE_SUN_SHADOW_MAP_SET 1
#include "include/sun_shadow.slang"

struct SunCaster
{
    float4x4 view_projection;
};

struct FrameUniforms
{
    TemporalFrame temporal;
    float4 toward;
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> frame;
[[vk::push_constant]] ConstantBuffer<SunCaster> sun_caster;

struct Surface
{
    float3 world_position;
    float3 normal;
    float3 albedo;
};

struct Geometry : IProceduralSurface
{
    typedef Surface Payload;

    static void evaluate(
        uint vertex, uint instance, ProceduralFrame sample,
        out float3 position, out bool corresponds, out Payload payload)
    {
        static const float2 quad[6] = {
            float2(-1, -1), float2(-1, 1), float2(1, -1),
            float2(1, -1), float2(-1, 1), float2(1, 1),
        };
        static const float3 centers[3] = {
            float3(-3.2, 0.65, 0), float3(0, 1, -1.5), float3(3.2, 0.5, 0.2),
        };
        static const float3 extents[3] = {
            float3(0.75, 0.65, 0.75), float3(0.65, 1, 0.65), float3(0.85, 0.5, 0.85),
        };
        static const float3 colours[3] = {
            float3(0.65, 0.18, 0.08), float3(0.07, 0.32, 0.55), float3(0.19, 0.43, 0.16),
        };
        const float2 uv = quad[vertex % 6];
        corresponds = true;
        if (vertex < 6)
        {
            position = float3(28 * uv.x, 0, 28 * uv.y);
            payload.world_position = position;
            payload.normal = float3(0, 1, 0);
            payload.albedo = float3(0.48, 0.46, 0.42);
            return;
        }

        const uint box = (vertex - 6) / 36;
        const uint face = ((vertex - 6) / 6) % 6;
        const uint axis = face / 2;
        float3 corner = 0;
        corner[axis] = (face & 1) == 0 ? 1 : -1;
        payload.normal = corner;
        corner[(axis + 1) % 3] = uv.x;
        corner[(axis + 2) % 3] = uv.y;
        position = centers[box] + extents[box] * corner;
        payload.world_position = position;
        payload.albedo = colours[box];
    }
};

[shader("vertex")]
float4 vertexCaster(uint vertex : SV_VertexID, uint instance : SV_InstanceID) : SV_Position
{
    float3 position;
    bool corresponds;
    Surface payload;
    Geometry.evaluate(vertex, instance, ProceduralFrame.current, position, corresponds, payload);
    return mul(float4(position, 1), sun_caster.view_projection);
}

[shader("vertex")]
ProceduralVertexOutput<Surface> vertexMain(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    return proceduralVertex<Geometry>(vertex, instance, frame.temporal, ProceduralDepth.camera());
}

[shader("fragment")]
float2 fragmentMotion(ProceduralVertexOutput<Surface> input) : SV_Target0
{
    return proceduralMotion(input.varying, frame.temporal).motion;
}

struct ShadeOutputs
{
    [[vk::location(0)]] float4 colour : SV_Target0;
    [[vk::location(2)]] float reactive : SV_Target2;
};

[shader("fragment")]
ShadeOutputs fragmentShade(ProceduralVertexOutput<Surface> input)
{
    const float visibility = sunVisibility(input.payload.world_position, input.payload.normal, input.varying.position.xy);
    const float diffuse = saturate(dot(input.payload.normal, frame.toward.xyz));
    return { float4(input.payload.albedo * (0.13 + 2.5 * diffuse * visibility), 1), 0 };
}

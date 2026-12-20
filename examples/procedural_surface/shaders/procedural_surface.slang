#include "include/temporal.slang"
#include "include/procedural.slang"

struct FrameUniforms
{
    TemporalFrame temporal;
    float current_time;
    float previous_time;
};

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniforms> frame;

struct WavePayload
{
    float3 normal;
    float height;
};

struct WaveSurface : IProceduralSurface
{
    typedef WavePayload Payload;

    static void evaluate(
        uint vertex, uint instance, ProceduralFrame sample,
        out float3 position, out bool corresponds, out Payload payload)
    {
        // Each instance provides one row of triangle-list cells.
        static const uint2 corners[6] = {
            uint2(0, 0), uint2(0, 1), uint2(1, 0),
            uint2(1, 0), uint2(0, 1), uint2(1, 1),
        };
        const float2 xz = (float2(uint2(vertex / 6, instance) + corners[vertex % 6]) - 64.0) * 0.125;
        const float time = sample == ProceduralFrame.current ? frame.current_time : frame.previous_time;
        const float2 wave_vector = float2(2.4, 1.2);
        // 0.75 cycles per second repeats at the engine shader clock's 3600 s wrap.
        const float phase = dot(wave_vector, xz) - 6.28318530718 * frac(time * 0.75);
        const float amplitude = 0.55;
        float sine, cosine;
        sincos(phase, sine, cosine);
        const float height = amplitude * sine;
        const float2 slope = amplitude * cosine * wave_vector;
        position = float3(xz.x, height, xz.y);
        corresponds = true;
        payload.normal = float3(-slope.x, 1.0, -slope.y);
        payload.height = height;
    }
};

[shader("vertex")]
ProceduralVertexOutput<WavePayload> vertexMain(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    return proceduralVertex<WaveSurface>(vertex, instance, frame.temporal, ProceduralDepth.camera());
}

struct MotionOutputs
{
    [[vk::location(1)]] float2 motion : SV_Target1;
    [[vk::location(2)]] float reactive : SV_Target2;
};

[shader("fragment")]
MotionOutputs fragmentMotion(ProceduralVertexOutput<WavePayload> input)
{
    const ProceduralMotion sample = proceduralMotion(input.varying, frame.temporal);
    return { sample.motion, sample.reactive };
}

struct ShadeOutputs
{
    [[vk::location(0)]] float4 colour : SV_Target0;
};

[shader("fragment")]
ShadeOutputs fragmentShade(ProceduralVertexOutput<WavePayload> input)
{
    const float3 normal = normalize(input.payload.normal);
    const float diffuse = saturate(dot(normal, normalize(float3(-0.5, 0.7, 0.4))));
    const float blend = smoothstep(-0.55, 0.55, input.payload.height);
    const float3 albedo = lerp(float3(0.015, 0.07, 0.22), float3(0.32, 0.85, 0.73), blend);
    return { float4(albedo * (0.18 + 0.82 * diffuse), 1.0) };
}

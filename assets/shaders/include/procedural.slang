// Include after temporal.slang. One evaluator supplies both positions and the
// current payload. This template projects both positions, jitters rasterization,
// and encodes motion from the interpolated, unjittered clip pair.
//
// Both positions are relative to the current frame's origin, including the
// previous position. A world-static point therefore supplies the same position
// to both evaluations even across an origin shift.
//
// Camera depth keeps the finite reversed Z of the engine's projection.
// Infinite reversed Z replaces clip z with near, giving device depth near / w.
//
// With one source file per invocation, slangc 2026.24 does not emit entry
// points from imported modules. The application provides the vertex entry
// point that calls proceduralVertex. A prepass and depth-equal shading pass
// must share that entry point for bit-identical depth.

enum ProceduralFrame
{
    current,
    previous,
};

interface IProceduralSurface
{
    associatedtype Payload;

    // Both evaluations must confirm correspondence for history reuse. The flag
    // must be uniform across each primitive because it is flat shaded. If
    // previous data was replaced, return false and a finite position without
    // reading the replaced data. Only the current payload is used.
    static void evaluate(
        uint vertex, uint instance, ProceduralFrame sample,
        out float3 position, out bool corresponds, out Payload payload);
};

struct ProceduralDepth
{
    enum Mode { camera, infinite_reversed_z };
    Mode mode;
    float near_plane;

    static ProceduralDepth camera()
    {
        return { Mode.camera, 0.0 };
    }

    static ProceduralDepth infiniteReversedZ(float near_plane)
    {
        return { Mode.infinite_reversed_z, near_plane };
    }
};

struct ProceduralVaryings
{
    float4 position : SV_Position;
    float4 current_clip;
    float4 previous_clip;
    nointerpolation uint corresponds;
};

struct ProceduralVertexOutput<Payload>
{
    ProceduralVaryings varying;
    Payload payload;
};

ProceduralVertexOutput<S.Payload> proceduralVertex<S : IProceduralSurface>(
    uint vertex, uint instance, TemporalFrame frame, ProceduralDepth depth)
{
    ProceduralVertexOutput<S.Payload> output;
    float3 current_position, previous_position;
    bool current_corresponds, previous_corresponds;
    S.Payload previous_payload;
    S.evaluate(vertex, instance, ProceduralFrame.current, current_position, current_corresponds, output.payload);
    S.evaluate(vertex, instance, ProceduralFrame.previous, previous_position, previous_corresponds, previous_payload);

    float4 current_clip = mul(float4(current_position, 1.0), frame.view_projection);
    float4 previous_clip = mul(float4(previous_position, 1.0), frame.previous_view_projection);
    if (depth.mode == ProceduralDepth.Mode.infinite_reversed_z)
    {
        current_clip.z = depth.near_plane;
        previous_clip.z = depth.near_plane;
    }

    output.varying.position = jitterClip(current_clip, frame.jitter.xy);
    output.varying.current_clip = current_clip;
    output.varying.previous_clip = previous_clip;
    output.varying.corresponds = current_corresponds && previous_corresponds ? 1u : 0u;
    return output;
}

struct ProceduralMotion
{
    float2 motion;
    float reactive;
};

ProceduralMotion proceduralMotion(ProceduralVaryings varying, TemporalFrame frame)
{
    ProceduralMotion result;
    // A point at or behind last frame's eye (w <= 0) was not in last frame's
    // picture, and dividing by that w would point the vector the wrong way.
    const bool corresponds = varying.corresponds != 0 && varying.previous_clip.w > 0.0;
    result.reactive = corresponds ? 0.0 : 1.0;
    // Perspective-correct interpolation recovers the clip pair at the same
    // point of the triangle. Divide by each clip w only after interpolation.
    result.motion = float2(0.0);
    if (frame.history_valid != 0 && corresponds)
        result.motion = encodeMotion(varying.current_clip, varying.previous_clip);
    return result;
}

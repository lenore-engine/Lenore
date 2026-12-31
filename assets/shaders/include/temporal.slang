// What an application's own pipeline needs to take part in the temporal
// resolve: its samples placed where the frame's jitter puts the engine's, and
// the motion of what it draws written in the engine's convention.
//
// Coordinates throughout are the framebuffer's device coordinates, the ones
// `gpu.uniforms.vulkanClip` produces: x right and y down, each from -1 to 1
// across the target. Matrices are row-vector, `mul(float4(p, 1), m)`, as
// scene.slang uses them.
//
// The engine's motion is the current position less the previous one in UV
// units, which is half the difference in device coordinates. The temporal
// resolve reads its history at `uv - motion`, and the FSR adapter converts
// from the same convention, so a pipeline that writes this value needs to know
// nothing about which of the two is running.
//
// The main pass has three colour attachments, and a pipeline drawn in it
// writes each by declaring an output at its location:
// - location 0, the picture;
// - location 1, the motion, `encodeMotion` below. A pipeline that writes depth
//   writes this too, or the pixel keeps the vector of whatever it covered. One
//   that does not write depth cannot: its write there is masked off;
// - location 2, the reactive coverage in its red channel, from 0 (last
//   frame's picture may be kept as far as the motion allows) to 1 (not at
//   all). Combined by maximum, so a draw only ever raises it. A blended layer
//   that changes on its own writes its coverage; a surface whose motion points
//   at something else last frame (a level of detail swapped, a slot reused)
//   writes 1.
// An output not declared leaves what is there.
//
// State each location with `[[vk::location(n)]]` on every output. slangc
// numbers fragment outputs in the order they are declared and disregards the
// index in SV_Target (slangc 2026.24), so `SV_Target0` and `SV_Target2` alone
// come out at locations 0 and 1.

// Mirrors `gpu.uniforms.TemporalFrame` field for field. The application fills
// a uniform buffer of its own with `Engine.temporalFrame()`. At 160 bytes it
// does not fit the 128 bytes of push constants every device has to offer
// (Vulkan specification, Required Limits, maxPushConstantsSize).
struct TemporalFrame
{
    // This frame's camera without its jitter.
    float4x4 view_projection;
    // Last frame's camera without its jitter, expressed relative to this
    // frame's origin: a point that has not moved projects through both to the
    // same place on a still camera, even when the application moved the
    // origin under it between the two frames.
    float4x4 previous_view_projection;
    // xy is this frame's jitter in device coordinates, zw last frame's. Zero
    // when the frame is not jittered.
    float4 jitter;
    // The render target's size in pixels.
    float2 extent;
    // Zero on a frame whose history the resolve discards: the first, after a
    // resize, after a cut. Motion written then is not read.
    uint history_valid;
    // Added to the level a texture is read at, zero or less: the resolve puts
    // together a picture finer than the target, and texels chosen by the
    // target's pixels would be too coarse for it. `exp2` of it scales a
    // footprint the same way.
    float texture_bias;
};

// Moves a clip-space position by the frame's jitter, so that a vertex stage
// projecting through its own unjittered matrix rasterizes where the engine's
// jittered geometry does. The shift is a multiple of w, so every depth moves
// by the same device offset (`gpu.uniforms.jitterClip`).
float4 jitterClip(float4 clip, float2 jitter)
{
    return float4(clip.xy + jitter * clip.w, clip.zw);
}

// The device coordinate a pixel's sample stands for in an unjittered frame,
// for a surface found by casting a ray rather than by rasterizing one. The
// jittered camera puts a point at device coordinate p onto p + jitter, so the
// pixel at `device` shows what lies at `device - jitter`. Cast both the colour
// ray and the depth ray through this coordinate, or the two describe different
// points and depth no longer matches what the colour shows.
float2 jitterRay(float2 device, float2 jitter)
{
    return device - jitter;
}

// The motion to write for a point whose unjittered clip positions on this
// frame and the last are known. Both must be unjittered: the jitter is a
// property of the sample, not of the surface, and a still scene has to read
// no motion while its samples move.
float2 encodeMotion(float4 current_clip, float4 previous_clip)
{
    return (current_clip.xy / current_clip.w - previous_clip.xy / previous_clip.w) * 0.5;
}

// The motion of a point that did not move in the world, from its position
// relative to this frame's origin: the camera's own motion and nothing else.
float2 staticMotion(float3 position, TemporalFrame frame)
{
    const float4 point = float4(position, 1.0);
    return encodeMotion(mul(point, frame.view_projection), mul(point, frame.previous_view_projection));
}

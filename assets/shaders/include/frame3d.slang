// The 3D frame's set 0, as `lenore-gpu/src/3d/uniforms.zig` and
// `frame_set.zig` lay it out: the camera, the instances, the frame's light and
// the joints. Every frame3d shader includes this and nothing from the stage-6
// set, so no feature of the old frame reaches the new one through an include.
//
// Each block is whole sixteen-byte rows, so std140 and std430 agree on it.

struct Camera
{
    float4x4 view_projection;
    // xyz the eye; w the clock in seconds, folded into an hour.
    float4 position;
    // The view ray for device (x, y): front + right * x + up * y.
    float4 ray_right;
    float4 ray_up;
    float4 ray_front;
};

struct Instance
{
    float4x4 model;
    // Where this instance's joints begin in `joints`.
    uint joint_base;
    // Scalars, not a uint3, which would move the fields after it.
    uint material_index;
    uint padding_0;
    uint padding_1;
    // Carried for the stage-6 frame's motion; not read here.
    float4x4 previous_model;
};

struct Light
{
    // xyz toward the light that shades and casts the shadow; w one when it
    // shines and the shadow map holds its view.
    float4 toward;
    float4 direct;
    float4 ambient_sky;
    float4 ambient_ground;
    float4 zenith;
    float4 horizon;
    // rgb the fog's colour; w extinction per metre at the reference height.
    float4 fog;
    // x reference height, y scale height, z farthest distance, metres.
    float4 fog_shape;
    float4 sun_toward;
    // w the earthshine on the moon's unlit part.
    float4 moon_toward;
    // rgb radiance; w the cosine of the sun's angular radius, the sine of
    // the moon's.
    float4 sun_disc;
    float4 moon_disc;
    // x coverage, y opacity, z noise scale in metres, w wind in m/s.
    float4 clouds;
    float4x4 shadow_view_projection;
    // x depth bias in the map's depth, y the most the normal offset moves a
    // point, in metres.
    float4 shadow;
    // xyz north in the moon's facing plane, w the moon map's mean albedo.
    float4 moon_north;
    // World rays to the star cube's frame.
    float4 star_rotation[3];
    // rgb zenith transmittance; w the stars' gain, zero drawing none.
    float4 star_air;
    // x the bands the direct light is cut into, below two leaving it smooth;
    // y the width of the dithered step between two bands, in bands, zero
    // leaving it hard; zw where the ordered pattern starts, in texels.
    float4 toon;
    // The fog volumes, six rows each (`lenore-scene`'s `fog_volume.Texels`).
    float4 fog_volumes[96];
};

[[vk::binding(0, 0)]] ConstantBuffer<Camera> camera;
[[vk::binding(1, 0)]] StructuredBuffer<Instance> instances;
[[vk::binding(2, 0)]] ConstantBuffer<Light> light;
[[vk::binding(3, 0)]] StructuredBuffer<float4x4> joints;

// Linear fog toward `light.fog` over the optical depth between the eye and
// `position`, through a density that falls exponentially with height:
// rho(y) = density * exp(-(y - y0) / H). The integral along the segment is
// the density at the eye times the segment's length times the mean of the
// exponential over the height it crosses; for a level segment that mean is
// one, which the branch keeps from dividing by nothing.
float3 applyFog(float3 colour, float3 position)
{
    const float density = light.fog.w;
    if (density <= 0.0)
        return colour;
    const float3 eye = camera.position.xyz;
    const float distance = min(length(position - eye), light.fog_shape.z);
    const float scale = max(light.fog_shape.y, 1.0);
    // Below the reference height the density is held at the reference's, so
    // a deep valley does not fill with fog without bound.
    const float eye_height = max(eye.y - light.fog_shape.x, 0.0);
    const float rise = position.y - eye.y;
    const float at_eye = density * exp(-eye_height / scale);
    const float k = rise / scale;
    const float mean = abs(k) < 1e-3 ? 1.0 - 0.5 * k : (1.0 - exp(-k)) / k;
    const float depth = at_eye * distance * max(mean, 0.0);
    const float kept = exp(-depth);
    return colour * kept + light.fog.rgb * (1.0 - kept);
}

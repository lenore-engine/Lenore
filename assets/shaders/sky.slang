// The background: the environment the scene lights itself from, drawn wherever
// no opaque surface stands.
//
// One screen-covering triangle pinned to the far plane, recorded inside the
// main pass after the opaque draws and before the blended ones. Depth is tested
// and not written. The test is what leaves the geometry alone, since the
// opaques have already filled their pixels with something nearer, and drawing
// before the blended set is what lets a transparent surface composite over the
// sky instead of over the clear colour.
//
// Nothing here declares a set of its own. The camera and the lights come from
// the frame set and the cube from the scene set, all of which the main pass has
// already bound for the draws around this one, so the whole pass is a pipeline
// bind and three vertices.
//
// What it draws is what the surfaces are lit by: the cube, the ambient they
// add to it, and each directional light as the disc it would be in the sky.

// Mirrors `uniforms.Camera`, as scene.slang does. The fields before the basis
// are what place it, so they are declared rather than replaced by padding of
// the same width: the block is one text in both files or it is two accounts of
// one buffer.
struct CameraUbo
{
    float4x4 view_projection;
    float4 position;
    // For a device coordinate (x, y) the ray leaving the eye is
    // `ray_front + ray_right * x + ray_up * y`, already in the coordinates the
    // framebuffer counts in.
    float4 ray_right;
    float4 ray_up;
    float4 ray_front;
    float4x4 previous_view_projection;
    uint4 motion;
    // The sub-pixel offset `view_projection` carries this frame, in device
    // coordinates, zero when unjittered.
    float4 jitter;
};

[[vk::binding(0, 0)]] ConstantBuffer<CameraUbo> camera;

// The same prefiltered cube the surface shading samples for its specular term.
// One image for the background and for the reflections is what puts them on one
// radiometric scale by construction, with no second copy and no intensity to
// keep in step between the two.
[[vk::binding(2, 1)]] SamplerCube ggx_environment;

#include "include/lights_block.slang"
#include "include/cloud_fog.slang"
#include "include/high_clouds.slang"

// The low cloud layer as the cloud pass left it for this pixel, already seen
// through the air in front of it: what it adds in rgb, the share of the sky
// behind it that comes through in a. With the layer off it is cleared to
// (0, 0, 0, 1), and with no pass it is a texture of that value, one texel
// where the pass's is the target's size; either way the sky passes whole.
[[vk::binding(16, 1)]] Sampler2D cloud_layer;

static const float pi = 3.14159265358979;

// The sine of the sun's angular radius, 0.267 degrees, which is the disc every
// directional light is drawn as. A light has no size of its own, so they all
// share the sun's.
static const float sun_sin_radius = 0.0046600;

// The disc is drawn no brighter than this many times a white surface facing
// its light. The light itself is unchanged: what a surface receives comes from
// the light block, not from the disc. Uncapped, the disc is about 4.6e4 times
// that, and a disc seven pixels across at such a value is binary at its edge;
// the temporal resolve's jittered copies and the bloom's energy-linear chain
// then turn it into a lumpy, pulsing square. Fifty is still far past any
// exposure's white, so the disc stays the brightest thing in the sky and
// glows through the bloom, and its edge has a range the resolve can carry.
static const float disc_over_white = 50.0;

// The largest value the HDR attachment holds in its narrowest channel, the
// unsigned 10-bit float's 63488 (see `min_roughness` in scene.slang). The disc
// is held under it rather than left to whatever the conversion makes of a
// larger one.
static const float hdr_largest = 63488.0;

struct Varying
{
    float4 position : SV_Position;

    // The ray leaving the eye, in world space and unnormalized. It is affine in
    // the device coordinate and the triangle is drawn at w = 1, so
    // interpolation across it is exact and the normalization is per pixel,
    // which is where it is free.
    float3 ray : TEXCOORD0;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    // The three vertices fullscreen.slang generates, for the reason stated
    // there: one oversized triangle covers the visible square exactly once,
    // where a quad's diagonal would rasterize its seam twice.
    const float2 uv = float2((index << 1) & 2, index & 2);
    const float2 device = uv * 2.0 - 1.0;

    Varying varying;
    // Depth one is the far plane and what the main pass clears to, so a
    // less-or-equal test passes exactly where no opaque surface wrote.
    varying.position = float4(device, 1.0, 1.0);
    varying.ray = camera.ray_front.xyz +
        camera.ray_right.xyz * device.x +
        camera.ray_up.xyz * device.y;
    return varying;
}

[shader("fragment")]
float4 fragmentMain(Varying varying) : SV_Target
{
    // Level zero explicitly. The chain on this cube is a roughness axis rather
    // than an anti-aliasing chain, so a level picked from the screen-space
    // footprint would return a correctly filtered sample of the wrong
    // roughness, which reads as a blurred sky and not as a sampling error.
    const float3 direction = normalize(varying.ray);
    float3 sky = ggx_environment.SampleLevel(direction, 0.0).rgb + lights.ambient.reflected * ambientRadiance(direction);

    const float3 air = sky;

    // A disc of uniform radiance L and angular radius r gives a surface facing
    // it L pi sin^2 r, so the light's irradiance E over that is the radiance
    // that makes the drawn disc and the light the same light: about 4.6e4 for
    // E = pi. Past E of about 4.3 the disc is clamped to the attachment's
    // largest value and is dimmer than its light.
    //
    // The angle is measured by its sine, the length of the cross product,
    // because within a quarter of a degree its cosine is too near one for a
    // float to resolve the edge. The edge is covered over one pixel's width of
    // that sine, so the disc, seven or so pixels across, does not shimmer as the
    // view turns.
    const float disc = 1.0 / (pi * sun_sin_radius * sun_sin_radius);
    for (uint i = 0; i < lights.count.x; ++i)
    {
        const Light light = lights.lights[i];
        if (light.kind != 0) continue;
        const float3 to_light = -light.direction;
        const float off_centre = length(cross(direction, to_light));
        const float edge = max(fwidth(off_centre), 1.0e-7);
        const float covered = dot(direction, to_light) > 0.0
            ? saturate((sun_sin_radius - off_centre) / edge + 0.5)
            : 0.0;
        // A white Lambertian surface facing the light returns E / pi.
        const float drawn = min(disc, disc_over_white / pi);
        sky += min(light.colour * (light.intensity * drawn * covered), hdr_largest);

        // The halo, by the angle from the light's centre. Atan2 of the sine
        // and cosine keeps it smooth through the centre and past a right
        // angle, where either alone loses precision.
        const float degrees = atan2(off_centre, dot(direction, to_light)) * (180.0 / pi);
        const float glow = lights.halo.narrow * exp(-degrees / lights.halo.narrow_degrees) +
            lights.halo.wide * exp(-degrees / lights.halo.wide_degrees);
        sky += min(light.colour * (light.intensity * glow / pi), hdr_largest);
    }

    const HighClouds layer = lights.high_clouds;
    const float3 eye = camera.position.xyz;
    if (layer.period > 0.0 && eye.y < layer.altitude)
    {
        const float radius = layer.planet_radius;
        // Below the sheet the ray always leaves through it, so the point and
        // its depth are taken for every pixel and only the composite is
        // skipped where the ground comes first: the depth's lookups choose
        // their mip level from neighbouring pixels, which a branch on the
        // ray would leave undefined along the horizon.
        const float t = max(shellRoots(radius, eye.y, direction.y, layer.altitude).y, 0.0);
        const float2 ground = shellRoots(radius, eye.y, direction.y, 0.0);
        const float3 q = float3(0.0, eye.y, 0.0) + direction * t;
        const float tau_v = highCloudDepth(layer, eye.xz + q.xz);
        if (t > 0.0 && !(ground.x > 0.0 && ground.x < t))
        {
            const float3 up = normalize(q + float3(0.0, radius, 0.0));
            const float mu = max(dot(direction, up), 0.02);
            const float T = exp(-tau_v / mu);
            const float3 toward_sun = normalize(lights.clouds.toward_sun);
            const float mu_s = dot(toward_sun, up);
            const float cosine = dot(direction, toward_sun);
            const float denominator = 1.0 + 0.8 * 0.8 - 2.0 * 0.8 * cosine;
            // A chosen strong forward lobe for ice and an isotropic share,
            // so strands at right angles to the sun stay lit. This is not a
            // measured ice phase function.
            const float phase = 0.7 * (1.0 - 0.8 * 0.8) / (4.0 * pi * denominator * sqrt(denominator)) + 0.3 / (4.0 * pi);
            const float3 sunlit = layer.sun * phase * exp(-0.5 * tau_v / max(mu_s, 0.05));
            // The sky above, scattered once with albedo one.
            const float3 sky_above = ggx_environment.SampleLevel(float3(0.0, 1.0, 0.0), 16.0).rgb;
            const float3 L = (sunlit + sky_above) * (1.0 - T);
            const float3 haze = exp(-(layer.haze * t + fogDepth(lights.clouds, eye.y, layer.altitude, t)));
            sky = sky * T + L * haze + air * (1.0 - haze) * (1.0 - T);
        }
    }

    // The cloud over all of it. The discs and halos are behind it, so it
    // hides them rather than scattering them.
    uint2 size;
    cloud_layer.GetDimensions(size.x, size.y);
    const float4 cloud = cloud_layer.Load(int3(min(uint2(varying.position.xy), size - 1u), 0));
    sky = sky * cloud.a + cloud.rgb;

    // Opaque. The target's alpha is composited against nothing and the post
    // pass reads the colour alone.
    return float4(sky, 1.0);
}

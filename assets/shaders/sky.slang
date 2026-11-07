#include "include/stars.slang"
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

[[vk::binding(22, 1)]] Sampler2D moon_map;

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


// How much of the albedo map's contrast about its mean the disc keeps.
static const float moon_contrast = 0.35;

// The glow round the moon, in its disc's mean radiance, per unit of lit face:
// a lobe falling over 0.4 degrees, a thin rim as in photographs (wider, it
// spread over the dark side), and a faint wide one. It follows the disc
// as drawn, not the moon's light, which the app may divert from the direct
// beam.
static const float moon_glow_near = 0.5;
static const float moon_glow_near_degrees = 0.4;
static const float moon_glow_far = 0.02;
static const float moon_glow_far_degrees = 10.0;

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
    // Depth zero is the far plane and what the main pass clears to, so a
    // greater-or-equal test passes exactly where no opaque surface wrote.
    varying.position = float4(device, 0.0, 1.0);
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
    const float pixel = max(0.5 * (length(ddx(direction)) + length(ddy(direction))), 1.0e-7);
    if (lights.stars.count > 0u && direction.y > 0.0)
    {
        const Stars field = lights.stars;
        const float3 s = normalize(float3(dot(field.to_sky[0].xyz, direction),
            dot(field.to_sky[1].xyz, direction), dot(field.to_sky[2].xyz, direction)));
        const float h = asin(clamp(direction.y, 0.0, 1.0));
        // Kasten and Young (1989), Applied Optics 28, 4735, eq. 3:
        // relative optical air mass for apparent elevation above the horizon.
        const float m = 1.0 / (sin(h) + 0.50572 * pow(h * (180.0 / pi) + 6.07995, -1.6364));
        const float3 T = pow(saturate(field.zenith_transmittance), m);
        const float2 uv = float2(frac(atan2(s.y, s.x) / (2.0 * pi)),
            0.5 - asin(clamp(s.z, -1.0, 1.0)) / pi);
        float3 stars = field.map_gain * star_map.SampleLevel(uv, 0.0).rgb * T;
        const uint cell = starCellOf(s, field.cells_per_face);
        const uint first = star_offsets[cell];
        const uint end = first + min(star_offsets[cell + 1u] - first, 160u);
        const float sigma = max(field.sigma_pixels * pixel, 1.0e-7);
        // Normalising the angular Gaussian makes facing-surface irradiance
        // flux * gain independent of resolution and field of view (small angles).
        for (uint i = first; i < end; ++i)
        {
            const Star star = star_records[i];
            const float sine = length(cross(s, star.direction));
            const float a = atan2(sine, dot(s, star.direction));
            stars += min(field.gain * star.flux * exp(-a * a / (2.0 * sigma * sigma))
                / (2.0 * pi * sigma * sigma) * T, hdr_largest);
        }
        sky += min(stars, hdr_largest);
    }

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
        // The moon draws its own disc and glow below.
        if (light.kind != 0 || i == lights.moon.light_index) continue;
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

    if (lights.moon.light_index < lights.count.x)
    {
        const Moon moon = lights.moon;
        const float r = moon.sin_radius;
        const float3 c = moon.toward_moon;
        const float off = length(cross(direction, c));
        // The glow is the air in front scattering the lit part's light: the
        // two lobes summed over 17 points spread evenly over the visible
        // face, each weighted by its own Lommel-Seeliger brightness. So a
        // crescent glows round the crescent only, and the terminator, where
        // the brightness falls to nothing, has no glow of its own. It goes
        // over the disc, as air does.
        const float3 face_up = normalize(moon.north - c * dot(moon.north, c));
        const float3 face_east = cross(c, face_up);
        float glow_sum = 0.0;
        for (uint k = 0; k < 17u; ++k)
        {
            // The centre, then rings of 6 and 10 at radii holding equal
            // areas of the disc.
            const float ring_radius = k == 0u ? 0.0 : (k < 7u ? 0.55 : 0.88);
            const float ring_angle = k == 0u ? 0.0 : (k < 7u ? float(k) * (pi / 3.0) : float(k - 7u) * (pi / 5.0) + pi / 10.0);
            const float2 at = ring_radius * float2(cos(ring_angle), sin(ring_angle));
            const float3 face_normal = face_east * at.x + face_up * at.y - c * sqrt(max(1.0 - dot(at, at), 0.0));
            const float sun_cos = max(dot(face_normal, moon.toward_sun), 0.0);
            const float view_cos = max(dot(face_normal, -c), 1.0e-4);
            const float bright = 2.0 * sun_cos / (sun_cos + view_cos);
            const float3 point_at = normalize(c + (face_east * at.x + face_up * at.y) * r);
            const float apart = atan2(length(cross(direction, point_at)), dot(direction, point_at)) * (180.0 / pi);
            glow_sum += bright * (moon_glow_near * exp(-apart / moon_glow_near_degrees)
                + moon_glow_far * exp(-apart / moon_glow_far_degrees));
        }
        const float3 white = dot(moon.radiance, float3(0.2126, 0.7152, 0.0722)).xxx;
        const float3 glow = min(white * (glow_sum / 17.0), hdr_largest);
        const float edge = max(fwidth(off), 1.0e-7);
        const float coverage = dot(direction, c) > 0.0
            ? saturate((r - off) / edge + 0.5) : 0.0;
        if (coverage > 0.0)
        {
            float3 x = (direction - c * dot(direction, c)) / r;
            // Covered edge pixels can have their centre outside the sphere.
            x /= max(length(x), 1.0);
            const float3 n = x - c * sqrt(max(1.0 - dot(x, x), 0.0));
            const float3 f = -c;
            const float3 up = moon.north;
            // East-positive lunar longitude is screen-right with north up:
            // Mare Crisium (+59, +17) lies toward the western sky.
            const float3 east = cross(c, up);
            const float longitude = atan2(dot(n, east), dot(n, f));
            const float latitude = asin(clamp(dot(n, up), -1.0, 1.0));
            const float2 uv = float2(0.5 + longitude / (2.0 * pi), 0.5 - latitude / pi);
            // The map is a stretched mosaic, its range tens of times the
            // Moon's: maria and highlands differ by about two in albedo, so
            // its contrast about the mean is cut to `moon_contrast`.
            const float albedo = lerp(1.0, moon_map.SampleLevel(uv, 0.0).r / max(moon.albedo_mean, 1.0e-7), moon_contrast);
            // Lommel-Seeliger, 2 mu0 / (mu0 + mu), the regolith's single
            // scattering: a full disc is flat to its limb, as photographs
            // show, where Lambert darkened the limb and made it a rendered
            // ball. Its mean over a full disc is one. It and Allen's
            // integrated phase law differ away from full; that is accepted.
            const float mu0 = max(dot(n, moon.toward_sun), 0.0);
            const float mu = max(dot(n, f), 1.0e-4);
            const float lit = 2.0 * mu0 / (mu0 + mu) + moon.earthshine;
            // `radiance` is the full disc's mean as drawn, which the app sets
            // for the picture rather than from the moon's light: the real
            // surface is about 1e5 times its moonlit ground, past any
            // exposure. Whiter than its light, as the eye and the camera see
            // it, not the warm tint its reflectance gives the ground.
            const float3 shaded = moon.radiance * albedo * lit;
            const float3 L = min(lerp(dot(shaded, float3(0.2126, 0.7152, 0.0722)).xxx, shaded, 0.3), hdr_largest);
            // The moon hides what lies behind it (the stars, the Milky Way),
            // not the air in front of it: `air` is the atmosphere's own light
            // along the view, which stays over the disc. Replacing it all made
            // the unlit part a dark hole in the day sky, an object a few
            // kilometres up rather than the moon.
            sky = air + (sky - air) * (1.0 - coverage) + L * coverage;
        }
        sky += glow;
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
            const float3 toward_sun = normalize(layer.toward_sun);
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

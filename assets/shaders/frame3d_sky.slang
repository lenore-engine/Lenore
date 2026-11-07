#include "include/frame3d.slang"

// Set 1, the background's own (`sky.zig`).
[[vk::binding(0, 1)]] SamplerCube star_sky;
[[vk::binding(1, 1)]] Sampler2D moon_map;
[[vk::binding(2, 1)]] Sampler3D moon_glow;

static const float pi = 3.14159265358979;

// The night sky below is the stage-6 background's (`sky.slang`), as Reclaim
// tuned it with Kira, with the stars and the moon's glow baked
// (`lenore-scene` `star_sky`, `moon_glow`).
static const float moon_contrast = 0.35;
// `moon_glow`'s layout: angle from the centre as the square root of its share
// of this many degrees, then azimuth from the sunward side and phase angle,
// both over [0, pi].
static const float moon_glow_reach_degrees = 90.0;
// The HDR target's narrowest channel, unsigned 10-bit float.
static const float hdr_largest = 63488.0;

struct Varying
{
    float4 position : SV_Position;
    float2 device : TEXCOORD0;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    const float2 uv = float2((index << 1) & 2, index & 2);
    Varying varying;
    varying.device = uv * 2.0 - 1.0;
    varying.position = float4(varying.device, 0.0, 1.0);
    return varying;
}

float hashCell(float2 cell)
{
    uint2 bits = uint2(int2(cell));
    uint h = bits.x * 1597334677u ^ bits.y * 3812015801u;
    h = (h ^ (h >> 16)) * 2246822519u;
    h = (h ^ (h >> 13)) * 3266489917u;
    return float((h ^ (h >> 16)) >> 8) * (1.0 / 16777216.0);
}

float valueNoise(float2 p)
{
    const float2 cell = floor(p);
    const float2 f = frac(p);
    const float2 w = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hashCell(cell), hashCell(cell + float2(1, 0)), w.x),
        lerp(hashCell(cell + float2(0, 1)), hashCell(cell + float2(1, 1)), w.x), w.y);
}

float3 cloudLayer(float3 sky, float3 ray)
{
    if (light.clouds.x <= 0.0 || light.clouds.y <= 0.0 || ray.y <= 0.02)
        return sky;
    const float distance = 1500.0 / ray.y;
    const float fade = 1.0 - smoothstep(15000.0, 60000.0, distance);
    if (fade <= 0.0)
        return sky;
    float2 p = camera.position.xz + ray.xz * distance;
    // Subtracting the wind translates a fixed noise feature along +x.
    p.x -= camera.position.w * light.clouds.w;
    p /= max(light.clouds.z, 1.0);
    const float noise = (2.0 * valueNoise(p) + valueNoise(p * 2.0)) / 3.0;
    const float threshold = lerp(1.12, -0.12, saturate(light.clouds.x));
    const float covered = smoothstep(threshold, threshold + 0.12, noise);
    const float opacity = covered * saturate(light.clouds.y) * fade;
    const float3 colour = light.ambient_sky.rgb + light.direct.rgb * 0.5;
    return lerp(sky, colour, opacity);
}

// The baked stars and Milky Way, turned with the clock and dimmed by
// Kasten and Young's air mass.
float3 starlight(float3 ray)
{
    const float3 s = float3(dot(light.star_rotation[0].xyz, ray),
        dot(light.star_rotation[1].xyz, ray), dot(light.star_rotation[2].xyz, ray));
    const float h = asin(clamp(ray.y, 0.0, 1.0));
    // Kasten and Young (1989), Applied Optics 28, 4735, eq. 3: relative
    // optical air mass for apparent elevation above the horizon.
    const float m = 1.0 / (sin(h) + 0.50572 * pow(h * (180.0 / pi) + 6.07995, -1.6364));
    return min(star_sky.SampleLevel(s, 0.0).rgb * pow(saturate(light.star_air.rgb), m) * light.star_air.w, hdr_largest);
}

// The air in front scattering the lit part's light, per unit of the disc's
// mean luminance: a crescent glows round the crescent only.
float3 moonGlow(float3 ray, float3 c, float3 radiance)
{
    const float apart = atan2(length(cross(ray, c)), dot(ray, c)) * (180.0 / pi);
    const float3 sun = light.sun_toward.xyz;
    // Azimuth about the moon from its sunward side; either is arbitrary when
    // the sun is straight behind or in front of it, where the glow is round.
    const float3 across = ray - c * dot(ray, c);
    const float3 sunward = sun - c * dot(sun, c);
    const float cosine = dot(across, sunward) * rsqrt(max(dot(across, across) * dot(sunward, sunward), 1.0e-20));
    const float3 at = float3(sqrt(saturate(apart / moon_glow_reach_degrees)),
        acos(clamp(cosine, -1.0, 1.0)) / pi,
        acos(clamp(dot(c, sun), -1.0, 1.0)) / pi);
    // Texel centres: the bake's first and last samples are the axes' ends.
    const float3 size = float3(128.0, 32.0, 32.0);
    const float3 uvw = (at * (size - 1.0) + 0.5) / size;
    const float3 white = dot(radiance, float3(0.2126, 0.7152, 0.0722)).xxx;
    return min(white * moon_glow.SampleLevel(uvw, 0.0).r, hdr_largest);
}

// The disc's radiance at `ray`: the albedo map at a reduced contrast, shaded
// Lommel-Seeliger from the sun's place, desaturated toward white.
float3 moonDisc(float3 ray, float3 c, float r, float3 north)
{
    float3 x = (ray - c * dot(ray, c)) / r;
    // Covered edge pixels can have their centre outside the sphere.
    x /= max(length(x), 1.0);
    const float3 n = x - c * sqrt(max(1.0 - dot(x, x), 0.0));
    const float3 f = -c;
    // East-positive lunar longitude is screen-right with north up.
    const float3 east = cross(c, north);
    const float longitude = atan2(dot(n, east), dot(n, f));
    const float latitude = asin(clamp(dot(n, north), -1.0, 1.0));
    const float2 uv = float2(0.5 + longitude / (2.0 * pi), 0.5 - latitude / pi);
    const float albedo = lerp(1.0, moon_map.SampleLevel(uv, 0.0).r / max(light.moon_north.w, 1.0e-7), moon_contrast);
    const float mu0 = max(dot(n, light.sun_toward.xyz), 0.0);
    const float mu = max(dot(n, f), 1.0e-4);
    const float lit = 2.0 * mu0 / (mu0 + mu) + light.moon_toward.w;
    const float3 shaded = light.moon_disc.rgb * albedo * lit;
    return min(lerp(dot(shaded, float3(0.2126, 0.7152, 0.0722)).xxx, shaded, 0.3), hdr_largest);
}

[shader("fragment")]
float4 fragmentMain(Varying varying) : SV_Target
{
    const float3 ray = normalize(camera.ray_front.xyz +
        camera.ray_right.xyz * varying.device.x + camera.ray_up.xyz * varying.device.y);
    const float height = max(ray.y + 0.1, 0.0);
    const float horizon = ray.y < 0.0 ? 1.0 : 0.03 / (height * height + 0.03);
    float3 sky = lerp(light.zenith.rgb, light.horizon.rgb, horizon);
    const float3 air = sky;

    const float3 moon_at = light.moon_toward.xyz;
    const float moon_radius = light.moon_disc.w;
    const float3 north = normalize(light.moon_north.xyz);
    const float sun = dot(ray, light.sun_toward.xyz);
    const float moon_off = length(cross(ray, moon_at));
    // Derivatives are evaluated before the horizon branches for the whole quad.
    const float sun_edge = max(fwidth(sun), 1.0e-7);
    const float moon_edge = max(fwidth(moon_off), 1.0e-7);
    if (ray.y > 0.0)
    {
        if (light.star_air.w > 0.0)
            sky += starlight(ray);
        if (light.sun_toward.y > 0.0)
            sky += light.sun_disc.rgb * saturate((sun - light.sun_disc.w) / sun_edge + 0.5);
        if (moon_at.y > 0.0)
        {
            const float coverage = dot(ray, moon_at) > 0.0
                ? saturate((moon_radius - moon_off) / moon_edge + 0.5) : 0.0;
            // The moon hides the stars behind it, not the air in front.
            if (coverage > 0.0)
                sky = air + (sky - air) * (1.0 - coverage) + moonDisc(ray, moon_at, moon_radius, north) * coverage;
            sky += moonGlow(ray, moon_at, light.moon_disc.rgb);
        }
    }
    return float4(cloudLayer(sky, ray), 1.0);
}

// The 3D frame's surfaces: `albedo x (AO x hemisphere + visibility x N.L x
// direct) + emission`, then fog. One colour texture; the normal is the
// geometry's; one comparison against the cached shadow map. With toon bands
// the product `visibility x N.L` is cut into that many flat steps, and the
// step from one to the next may be dithered over a narrow width.
//
// Eight vertex entries, one per combination of the optional streams (skin,
// second UV set, vertex colour), named as the stage-6 frame names them, and
// two fragment entries: solid, and masked, which discards below the
// material's cutoff. Blended materials are the transparent pass's.
//
// AO is one until a mesh carries an AO stream of its own: the vertex colour
// is glTF's COLOR_0, a tint of the base colour, not an occlusion.

#include "include/frame3d.slang"
#include "include/bayer.slang"

// Mirrors `materials.zig`'s `TexTransform`: one slot's KHR_texture_transform,
// `rs` the row-major 2x2 of rotation times scale, `params.xy` the offset,
// `params.z` the UV set.
struct TexTransform
{
    float4 rs;
    float4 params;
};

// Mirrors `materials.zig`'s `MaterialData`, of which this frame reads the
// base colour, the emission, the cutoff and the base colour's transform.
struct MaterialData
{
    float4 base_colour_factor;
    float4 emissive_factor;
    // z the alpha cutoff.
    float4 metallic_roughness_cutoff;
    // x the alpha mode: 0 opaque, 1 mask, 2 blend.
    uint4 flags;
    TexTransform tex[5];
};

static const uint texture_slot_base_colour = 0;

[[vk::binding(0, 1)]] StructuredBuffer<MaterialData> materials;
[[vk::binding(0, 2)]] Sampler2D base_colour;
[[vk::binding(0, 3)]] Sampler2DShadow shadow_map;

struct Vertex
{
    float3 position : POSITION;
    float2 uv : TEXCOORD0;
    // Packed 10-10-10-2 and expanded by the vertex input stage.
    float4 normal : NORMAL;
    float4 tangent : TANGENT;
};

struct Varying
{
    float4 position : SV_Position;
    float3 world_position : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    float4 colour : COLOR;
    nointerpolation uint material_index : MATERIAL;
};

// A normal carried by a linear map that need not be rigid: the cofactor
// matrix is the inverse transpose up to the determinant, whose sign is kept.
float3 carryNormal(float3 local_normal, float3x3 linear)
{
    const float3x3 cofactor = float3x3(
        cross(linear[1], linear[2]),
        cross(linear[2], linear[0]),
        cross(linear[0], linear[1]));
    const float determinant = dot(linear[0], cofactor[0]);
    return mul(local_normal, cofactor) * (determinant < 0.0 ? -1.0 : 1.0);
}

float4x4 skinOf(Instance instance, uint4 indices, float4 weights)
{
    const uint base = instance.joint_base;
    return weights.x * joints[base + indices.x] +
        weights.y * joints[base + indices.y] +
        weights.z * joints[base + indices.z] +
        weights.w * joints[base + indices.w];
}

Varying place(float3 local_position, float3 local_normal, float2 uv, float2 uv1, float4 colour, Instance instance)
{
    Varying varying;
    const float4 world = mul(float4(local_position, 1.0), instance.model);
    varying.world_position = world.xyz;
    varying.position = mul(world, camera.view_projection);
    varying.normal = carryNormal(local_normal, (float3x3)instance.model);
    varying.uv = uv;
    varying.uv1 = uv1;
    varying.colour = colour;
    varying.material_index = instance.material_index;
    return varying;
}

Varying placeSkinned(Vertex vertex, uint4 indices, float4 weights, float2 uv1, float4 colour, Instance instance)
{
    const float4x4 skin = skinOf(instance, indices, weights);
    return place(mul(float4(vertex.position, 1.0), skin).xyz, carryNormal(vertex.normal.xyz, (float3x3)skin), vertex.uv, uv1, colour, instance);
}

[shader("vertex")]
Varying vertexMain(Vertex vertex, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return place(vertex.position, vertex.normal.xyz, vertex.uv, float2(0.0), float4(1.0), instances[first + local]);
}

[shader("vertex")]
Varying colourVertexMain(Vertex vertex, [[vk::location(6)]] float4 colour : COLOR, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return place(vertex.position, vertex.normal.xyz, vertex.uv, float2(0.0), colour, instances[first + local]);
}

[shader("vertex")]
Varying uv1VertexMain(Vertex vertex, [[vk::location(7)]] float2 uv1 : TEXCOORD1, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return place(vertex.position, vertex.normal.xyz, vertex.uv, uv1, float4(1.0), instances[first + local]);
}

[shader("vertex")]
Varying uv1ColourVertexMain(Vertex vertex, [[vk::location(6)]] float4 colour : COLOR, [[vk::location(7)]] float2 uv1 : TEXCOORD1, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return place(vertex.position, vertex.normal.xyz, vertex.uv, uv1, colour, instances[first + local]);
}

[shader("vertex")]
Varying skinnedVertexMain(Vertex vertex, [[vk::location(4)]] uint4 indices : JOINTS, [[vk::location(5)]] float4 weights : WEIGHTS, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return placeSkinned(vertex, indices, weights, float2(0.0), float4(1.0), instances[first + local]);
}

[shader("vertex")]
Varying skinnedColourVertexMain(Vertex vertex, [[vk::location(4)]] uint4 indices : JOINTS, [[vk::location(5)]] float4 weights : WEIGHTS, [[vk::location(6)]] float4 colour : COLOR, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return placeSkinned(vertex, indices, weights, float2(0.0), colour, instances[first + local]);
}

[shader("vertex")]
Varying skinnedUv1VertexMain(Vertex vertex, [[vk::location(4)]] uint4 indices : JOINTS, [[vk::location(5)]] float4 weights : WEIGHTS, [[vk::location(7)]] float2 uv1 : TEXCOORD1, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return placeSkinned(vertex, indices, weights, uv1, float4(1.0), instances[first + local]);
}

[shader("vertex")]
Varying skinnedUv1ColourVertexMain(Vertex vertex, [[vk::location(4)]] uint4 indices : JOINTS, [[vk::location(5)]] float4 weights : WEIGHTS, [[vk::location(6)]] float4 colour : COLOR, [[vk::location(7)]] float2 uv1 : TEXCOORD1, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return placeSkinned(vertex, indices, weights, uv1, colour, instances[first + local]);
}

float2 transformedUv(TexTransform transform, float2 uv0, float2 uv1)
{
    const float2 uv = transform.params.z < 0.5 ? uv0 : uv1;
    return float2(dot(transform.rs.xy, uv), dot(transform.rs.zw, uv)) + transform.params.xy;
}

// How much of the shadowing light reaches `position`: one hardware comparison,
// which filters the four nearest texels bilinearly. The point is moved along
// the normal before it is projected, more the more the light grazes the
// surface (the normal-offset recipe: a texel's footprint stretches along a
// grazed surface), and its depth pulled toward the light, so a surface does
// not shadow itself. Outside the map, lit.
float visibility(float3 position, float3 normal, float facing)
{
    const float3 offset = position + normal * (light.shadow.y * saturate(1.0 - facing));
    const float4 clip = mul(float4(offset, 1.0), light.shadow_view_projection);
    const float3 ndc = clip.xyz / clip.w;
    const float2 uv = ndc.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z > 1.0)
        return 1.0;
    return shadow_map.SampleCmpLevelZero(uv, ndc.z - light.shadow.x);
}

// N bands over [0, 1]: the lowest is unlit, the highest full, the rest evenly
// between, each covering an equal share of the input. The shadow map's
// filtered edge falls into one band or the next, so a shadow's edge is as
// hard as a band's.
//
// Within half the dither width of a step, measured in bands, the ordered
// pattern picks the band on either side, more of the upper one the higher
// the input. Further from a step a surface is one flat band, so the pattern
// shows only where two tones meet: a terminator, a shadow's edge.
//
// Only where the light changes across the surface, or where `fading` says it
// is changing over time. A flat face lit evenly has one value everywhere, and
// one that happens to sit near a step would otherwise be patterned whole; its
// screen-space derivative is zero, so it takes the nearer band instead. A
// face the clouds' shadow is passing over changes from frame to frame
// instead, and taking the nearer band would make it jump a whole band at
// once; patterned, it moves from one band to the next by the pattern filling
// in.
float toon(float amount, float2 cell, bool fading)
{
    const float bands = light.toon.x;
    if (bands < 2.0)
        return amount;
    const float position = amount * bands;
    const float spread = fading ? 1.0 : (fwidth(position) > 1e-4 ? light.toon.y : 0.0);
    const float jitter = (bayerThreshold(cell + light.toon.zw) - 0.5) * spread;
    return clamp(floor(position + jitter) / (bands - 1.0), 0.0, 1.0);
}

float4 shade(Varying varying, bool front_facing, bool masked)
{
    const MaterialData material = materials[varying.material_index];
    const float4 sampled = base_colour.Sample(transformedUv(material.tex[texture_slot_base_colour], varying.uv, varying.uv1));
    const float alpha = sampled.a * material.base_colour_factor.a * varying.colour.a;
    if (masked && alpha < material.metallic_roughness_cutoff.z)
        discard;
    const float3 albedo = sampled.rgb * material.base_colour_factor.rgb * varying.colour.rgb;

    // A double-sided surface seen from behind is lit as its back.
    const float3 normal = normalize(varying.normal) * (front_facing ? 1.0 : -1.0);
    const float3 ambient = lerp(light.ambient_ground.rgb, light.ambient_sky.rgb, normal.y * 0.5 + 0.5);
    float3 direct = float3(0.0);
    if (light.toward.w > 0.0)
    {
        const float facing = max(dot(normal, light.toward.xyz), 0.0);
        if (facing > 0.0)
        {
            // Banded with the clouds' shadow in, so the shading stays in the
            // bands' tones the palette holds; dimmed after the bands, a fade
            // would cross the palette's colours as hard edges creeping over
            // the face.
            const float clouds = cloudShadow(varying.world_position);
            direct = light.direct.rgb * toon(facing * visibility(varying.world_position, normal, facing) * clouds, floor(varying.position.xy), abs(clouds - 0.5) < 0.499);
        }
    }
    const float3 lit = albedo * (ambient + direct) + material.emissive_factor.rgb;
    return float4(applyFog(lit, varying.world_position), alpha);
}

[shader("fragment")]
float4 fragmentMain(Varying varying, bool front_facing : SV_IsFrontFace) : SV_Target
{
    return shade(varying, front_facing, false);
}

[shader("fragment")]
float4 maskFragmentMain(Varying varying, bool front_facing : SV_IsFrontFace) : SV_Target
{
    return shade(varying, front_facing, true);
}

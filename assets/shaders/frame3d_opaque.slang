// The 3D frame's surfaces: what each texel of a surface is, its albedo from
// one colour texture, its emission and the geometry's normal, and how it is
// lit, which is a style file's (`lenore`'s `build.zig`, `style`):
// `surface.slang` gives `lit(Surface)`, the light the texel sends to the eye,
// fog included, and what the style says of the texel beside it, which goes
// to the style target for its output to read. It may read the frame set and
// `shadow_map`, declared here.
// The engine's own lights it as `albedo x (hemisphere + visibility x N.L x
// direct) + emission`, through one comparison against the cached shadow map.
//
// Eight vertex entries, one per combination of the optional streams (skin,
// second UV set, vertex colour), named as the stage-6 frame names them, and
// two fragment entries: solid, and masked, which discards below the
// material's cutoff. Blended materials are the transparent pass's.
//
// AO is one until a mesh carries an AO stream of its own: the vertex colour
// is glTF's COLOR_0, a tint of the base colour, not an occlusion.

#include "include/frame3d.slang"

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

// One texel of a surface, as a style's `lit` takes it.
struct Surface
{
    float3 albedo;
    float3 emission;
    // Unit length, turned toward the eye on a double-sided surface seen from
    // behind.
    float3 normal;
    float3 world;
    // The texel on the target, for a pattern laid on the texels.
    float2 texel;
};

// What a style's `lit` gives for a texel: its light, and four values in zero
// to one for the style target (`lenore-gpu`'s `targets.style_format`).
struct Lit
{
    float3 colour;
    float4 style;
};

#include "surface.slang"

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

// The colour target's and the style target's. A blended surface's style is
// not written (`pipeline.Formats.extra`).
struct Shaded
{
    float4 colour : SV_Target0;
    float4 style : SV_Target1;
};

Shaded shade(Varying varying, bool front_facing, bool masked)
{
    const MaterialData material = materials[varying.material_index];
    const float4 sampled = base_colour.Sample(transformedUv(material.tex[texture_slot_base_colour], varying.uv, varying.uv1));
    const float alpha = sampled.a * material.base_colour_factor.a * varying.colour.a;
    if (masked && alpha < material.metallic_roughness_cutoff.z)
        discard;
    Surface surface;
    surface.albedo = sampled.rgb * material.base_colour_factor.rgb * varying.colour.rgb;
    surface.emission = material.emissive_factor.rgb;
    // A double-sided surface seen from behind is lit as its back.
    surface.normal = normalize(varying.normal) * (front_facing ? 1.0 : -1.0);
    surface.world = varying.world_position;
    surface.texel = floor(varying.position.xy);
    const Lit given = lit(surface);
    Shaded shaded;
    shaded.colour = float4(given.colour, alpha);
    shaded.style = given.style;
    return shaded;
}

[shader("fragment")]
Shaded fragmentMain(Varying varying, bool front_facing : SV_IsFrontFace)
{
    return shade(varying, front_facing, false);
}

[shader("fragment")]
Shaded maskFragmentMain(Varying varying, bool front_facing : SV_IsFrontFace)
{
    return shade(varying, front_facing, true);
}

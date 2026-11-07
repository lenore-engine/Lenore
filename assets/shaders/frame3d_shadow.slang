// The 3D frame's shadow map bake: casters' depth seen from the shadowing
// light, through the matrix in the push constant. Forward depth, nearest
// smallest, the convention the comparison in `frame3d_opaque.slang` reads.
//
// A solid caster needs its position alone and has no fragment stage. A masked
// one samples its base colour's alpha and discards below the cutoff, so a
// leaf's shadow has the leaf's shape.

#include "include/frame3d.slang"

struct TexTransform
{
    float4 rs;
    float4 params;
};

struct MaterialData
{
    float4 base_colour_factor;
    float4 emissive_factor;
    float4 metallic_roughness_cutoff;
    uint4 flags;
    TexTransform tex[5];
};

[[vk::binding(0, 1)]] StructuredBuffer<MaterialData> materials;
[[vk::binding(0, 2)]] Sampler2D base_colour;

struct Bake
{
    float4x4 view_projection;
};
[[vk::push_constant]] ConstantBuffer<Bake> bake;

struct Vertex
{
    float3 position : POSITION;
    float2 uv : TEXCOORD0;
};

struct Varying
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    nointerpolation uint material_index : MATERIAL;
};

Varying place(float3 local_position, float2 uv, float2 uv1, Instance instance)
{
    Varying varying;
    varying.position = mul(mul(float4(local_position, 1.0), instance.model), bake.view_projection);
    varying.uv = uv;
    varying.uv1 = uv1;
    varying.material_index = instance.material_index;
    return varying;
}

float3 skinned(float3 position, Instance instance, uint4 indices, float4 weights)
{
    const uint base = instance.joint_base;
    const float4x4 skin = weights.x * joints[base + indices.x] +
        weights.y * joints[base + indices.y] +
        weights.z * joints[base + indices.z] +
        weights.w * joints[base + indices.w];
    return mul(float4(position, 1.0), skin).xyz;
}

[shader("vertex")]
Varying vertexMain(Vertex vertex, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return place(vertex.position, vertex.uv, float2(0.0), instances[first + local]);
}

[shader("vertex")]
Varying uv1VertexMain(Vertex vertex, [[vk::location(7)]] float2 uv1 : TEXCOORD1, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    return place(vertex.position, vertex.uv, uv1, instances[first + local]);
}

[shader("vertex")]
Varying skinnedVertexMain(Vertex vertex, [[vk::location(4)]] uint4 indices : JOINTS, [[vk::location(5)]] float4 weights : WEIGHTS, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    const Instance instance = instances[first + local];
    return place(skinned(vertex.position, instance, indices, weights), vertex.uv, float2(0.0), instance);
}

[shader("vertex")]
Varying skinnedUv1VertexMain(Vertex vertex, [[vk::location(4)]] uint4 indices : JOINTS, [[vk::location(5)]] float4 weights : WEIGHTS, [[vk::location(7)]] float2 uv1 : TEXCOORD1, uint local : SV_InstanceID, uint first : SV_StartInstanceLocation)
{
    const Instance instance = instances[first + local];
    return place(skinned(vertex.position, instance, indices, weights), vertex.uv, uv1, instance);
}

[shader("fragment")]
void maskFragmentMain(Varying varying)
{
    const MaterialData material = materials[varying.material_index];
    const TexTransform transform = material.tex[0];
    const float2 source = transform.params.z < 0.5 ? varying.uv : varying.uv1;
    const float2 uv = float2(dot(transform.rs.xy, source), dot(transform.rs.zw, source)) + transform.params.xy;
    if (base_colour.Sample(uv).a * material.base_colour_factor.a < material.metallic_roughness_cutoff.z)
        discard;
}

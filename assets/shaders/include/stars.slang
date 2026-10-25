struct Star
{
    float3 direction;
    float pad0;
    float3 flux;
    float pad1;
};
[[vk::binding(19, 1)]] StructuredBuffer<uint> star_offsets;
[[vk::binding(20, 1)]] StructuredBuffer<Star> star_records;
[[vk::binding(21, 1)]] Sampler2D star_map;

// Mirrors stars.cellOf, including X then Y tie precedence.
uint starCellOf(float3 d, uint n)
{
    float3 a = abs(d);
    uint face;
    float2 st;
    if (a.x >= a.y && a.x >= a.z)
    {
        face = d.x >= 0.0 ? 0u : 1u;
        st = float2(d.x >= 0.0 ? -d.z : d.z, -d.y) / a.x;
    }
    else if (a.y >= a.z)
    {
        face = d.y >= 0.0 ? 2u : 3u;
        st = float2(d.x, d.y >= 0.0 ? d.z : -d.z) / a.y;
    }
    else
    {
        face = d.z >= 0.0 ? 4u : 5u;
        st = float2(d.z >= 0.0 ? d.x : -d.x, -d.y) / a.z;
    }
    uint2 cell = min(uint2((st + 1.0) * (0.5 * n)), n - 1u);
    return face * n * n + cell.y * n + cell.x;
}

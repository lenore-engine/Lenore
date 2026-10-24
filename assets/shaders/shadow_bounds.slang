// The bounds of one sun map layer: each texel holds the least and the greatest
// depth of a 64 x 64 block of the layer, written after every bake of it.
//
// The main pass's blocker search reads at most 51 texels across (its widest
// reach, 24 texels each way, and the gather's 2 x 2 footprint), so the blocks
// under any search are at most 2 x 2 of these. Where every depth there stands
// in front of the receiver's plane the search would find only casters, and
// where none does it would find none: two answers the lookup can give from
// four loads instead of eight gathers and a filter (scene.slang,
// `sunLayerVisibility`).
//
// Two steps, each over blocks of 8 x 8, so each fragment reads little and
// there are many of them: the layer's depth into an image an eighth of its
// side, then that image into the bounds, an eighth again. One set of its own
// at index 0 names what the step reads: a sun layer's depth through a
// per-layer view, or the first step's image.

[[vk::binding(0, 0)]] Sampler2D source;

static const uint step_block = 8;

struct Varying
{
    float4 position : SV_Position;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    // The covering triangle of fullscreen.slang.
    const float2 uv = float2((index << 1) & 2, index & 2);
    Varying varying;
    varying.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return varying;
}

// Least depth in x, greatest in y, over this texel's 8 x 8 block of depths.
// Gathered two by two: each gather centred on the corner four texels share
// returns those four.
[shader("fragment")]
float2 depthBoundsMain(Varying varying) : SV_Target0
{
    uint width, height;
    source.GetDimensions(width, height);
    const float2 size = float2(width, height);
    const uint2 origin = uint2(varying.position.xy) * step_block;
    float least = 1.0;
    float greatest = 0.0;
    for (uint y = 0; y < step_block; y += 2)
    {
        for (uint x = 0; x < step_block; x += 2)
        {
            const float4 four = source.Gather((float2(origin + uint2(x, y)) + 1.0) / size);
            least = min(least, min(min(four.x, four.y), min(four.z, four.w)));
            greatest = max(greatest, max(max(four.x, four.y), max(four.z, four.w)));
        }
    }
    return float2(least, greatest);
}

// The same over an 8 x 8 block of the first step's bounds.
[shader("fragment")]
float2 boundsMain(Varying varying) : SV_Target0
{
    const int2 origin = int2(varying.position.xy) * int(step_block);
    float least = 1.0;
    float greatest = 0.0;
    for (int y = 0; y < int(step_block); ++y)
    {
        for (int x = 0; x < int(step_block); ++x)
        {
            const float2 bounds = source.Load(int3(origin + int2(x, y), 0)).xy;
            least = min(least, bounds.x);
            greatest = max(greatest, bounds.y);
        }
    }
    return float2(least, greatest);
}

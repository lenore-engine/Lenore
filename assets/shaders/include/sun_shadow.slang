#ifndef LENORE_SUN_SHADOW_SLANG
#define LENORE_SUN_SHADOW_SLANG

// Override the uniform location when building an application layout. Bind the
// engine's shared map set at LENORE_SUN_SHADOW_MAP_SET and upload the current
// SunShadow block to the uniform binding. Pass world positions in the camera's
// world space and pixel coordinates from the fragment position.
#ifndef LENORE_SUN_SHADOW_UNIFORM_BINDING
#define LENORE_SUN_SHADOW_UNIFORM_BINDING 4
#endif
#ifndef LENORE_SUN_SHADOW_UNIFORM_SET
#define LENORE_SUN_SHADOW_UNIFORM_SET 0
#endif
#ifndef LENORE_SUN_SHADOW_MAP_SET
#define LENORE_SUN_SHADOW_MAP_SET 3
#endif

// Mirrors `uniforms.SunShadow`: the sun's cascades, nearest first, one array
// per quantity. A scalar per cascade sits in one lane of a vector.
struct SunShadowUbo
{
    float4x4 view_projections[4];
    // Each cascade's map before its last bake, faded from after it.
    float4x4 previous_view_projections[4];
    // Each cascade's lookup shift per unit of depth to the caster, the newer
    // map's in xy and the older's in zw.
    float4 parallax[4];
    // The newer map's share of each cascade's lookup.
    float4 shares;
    uint4 layers;
    uint4 previous_layers;
    // 0 for the fine image, 1 for the coarse one.
    uint4 images;
    // One texel of each map in its own coordinates.
    float4 texels;
    // World units, each through its own cascade's texel.
    float4 normal_offsets;
    // Each cascade's depth span over its width.
    float4 depth_ratios;
    float strength;
    // Which entry of `lights` the maps were baked for. A fit is built from
    // one direction, so one light and no other is shadowed through them.
    uint light;
    // Mirrors `SunShadow.source_tangent`: the tangent of the sun's angular
    // radius, zero for the filter's edge alone.
    float source_tangent;
    // How many cascades may be read. Past them a point is lit.
    uint count;
    float least_filter_texels;
    uint least_filter_taps;
    uint temporal_spin;
    uint frame;
    // Mirrors `SunShadow.revector_texels`: how far, in texels each way, the
    // edge straightening follows a run. Zero leaves edges to the filter.
    uint revector_texels;
    uint padding_revector_1;
    uint padding_revector_2;
    uint padding_revector_3;
};

[[vk::binding(LENORE_SUN_SHADOW_UNIFORM_BINDING, LENORE_SUN_SHADOW_UNIFORM_SET)]] ConstantBuffer<SunShadowUbo> sun_shadow;

// The sun shadow map, sampled through a comparison sampler: each fetch
// returns a filtered depth comparison result, one tap of percentage-closer
// filtering. Vulkan specification, Textures, Depth Compare Operation,
// permits implementation-dependent linear comparison filtering. The
// comparison and border are set by the sampler in shadow.zig.
[[vk::binding(0, LENORE_SUN_SHADOW_MAP_SET)]] Sampler2DArrayShadow sun_shadow_map;
// The sun's map through the same nearest sampler, for the same search.
[[vk::binding(3, LENORE_SUN_SHADOW_MAP_SET)]] Sampler2DArray sun_depths;
// The middle and far cascades' maps, both ways, two layers each.
[[vk::binding(4, LENORE_SUN_SHADOW_MAP_SET)]] Sampler2DArrayShadow sun_coarse_map;
[[vk::binding(5, LENORE_SUN_SHADOW_MAP_SET)]] Sampler2DArray sun_coarse_depths;
// Each sun layer's least (x) and greatest (y) depth over blocks of
// `sun_bound_block` texels, from shadow_bounds.slang; one per image.
[[vk::binding(6, LENORE_SUN_SHADOW_MAP_SET)]] Sampler2DArray sun_bounds;
[[vk::binding(7, LENORE_SUN_SHADOW_MAP_SET)]] Sampler2DArray sun_coarse_bounds;

// Tap budget in the filter, and gathers (four texels each) in the blocker search.
static const uint soft_taps = 16;
// Four texels of sun filter radius fill the tap budget without crowding the disk.
static const float full_sun_filter_texels = 4.0;
static const uint search_gathers = 8;

// The widest a penumbra or a search may spread, in texels of the layer. Past
// it the taps are too sparse to average into an edge, and on a point light's
// face they would cross more of the two-texel margin than it holds.
static const float max_soft_texels = 24.0;
static const float golden_angle = 2.39996323;

// Tap `index` of `count` on a unit disk, spread evenly by area along the golden
// angle (Vogel 1979) and turned by `spin`.
float2 vogelTap(uint index, uint count, float spin)
{
    const float radius = sqrt((float(index) + 0.5) / float(count));
    const float angle = float(index) * golden_angle + spin;
    return radius * float2(cos(angle), sin(angle));
}

// Jimenez 2014 interleaved gradient noise, as in ao.slang: a per-pixel turn of
// the tap pattern, so neighbouring pixels sample different points of the disk.
float shadowNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Where a point falls in one layer of the sun's map, through the matrix that
// layer was baked with: its coordinates in x and y and its depth in z.
float3 sunMapPoint(float3 lookup, float4x4 view_projection)
{
    const float4 clip = mul(float4(lookup, 1.0), view_projection);
    const float3 ndc = clip.xyz / clip.w;
    // No Y flip on either side. The bake rasterized through this same matrix
    // with a positive viewport height, so the row a clip position lands on there
    // is the row this coordinate addresses here.
    return float3(ndc.xy * 0.5 + 0.5, ndc.z);
}

// Mirrors `shadow.bound_block` in lenore-gpu.
static const float sun_bound_block = 64.0;

// The least and greatest depth stored anywhere a search of `reach` around `at`
// can read, from the bounds of the blocks under it: two along each axis at
// most, because the widest search spans fewer texels than a block. The margin
// is the gather's 2 x 2 footprint around a tap.
float2 sunBounds(float2 at, float reach, float texel, uint layer, bool coarse)
{
    const float size = 1.0 / texel;
    const float2 centre = at * size;
    const float spread = reach * size + 2.0;
    const int last = int(size / sun_bound_block) - 1;
    const int2 low = clamp(int2(floor((centre - spread) / sun_bound_block)), 0, last);
    const int2 high = clamp(int2(floor((centre + spread) / sun_bound_block)), 0, last);
    float4 a, b, c, d;
    if (coarse)
    {
        a = sun_coarse_bounds.Load(int4(low.x, low.y, layer, 0));
        b = sun_coarse_bounds.Load(int4(high.x, low.y, layer, 0));
        c = sun_coarse_bounds.Load(int4(low.x, high.y, layer, 0));
        d = sun_coarse_bounds.Load(int4(high.x, high.y, layer, 0));
    }
    else
    {
        a = sun_bounds.Load(int4(low.x, low.y, layer, 0));
        b = sun_bounds.Load(int4(high.x, low.y, layer, 0));
        c = sun_bounds.Load(int4(low.x, high.y, layer, 0));
        d = sun_bounds.Load(int4(high.x, high.y, layer, 0));
    }
    return float2(min(min(a.x, b.x), min(c.x, d.x)), max(max(a.y, b.y), max(c.y, d.y)));
}

// What the search around a point of the sun's map found: how many texels it
// read, how many stood in front of the point, and their mean depth.
struct SunBlockers
{
    uint searched;
    uint found;
    float depth;
};

// The casters in front of a point of one layer, within `reach` of it in the
// map's coordinates.
SunBlockers sunBlockers(float3 point, float2 gradient, uint layer, bool coarse, float reach, float spin)
{
    SunBlockers blockers = { 0, 0, 0.0 };
    float sum = 0.0;
    for (uint i = 0; i < search_gathers; ++i)
    {
        const float2 tap = point.xy + vogelTap(i, search_gathers, spin) * reach;
        // A tap past the edge reads nothing: the map holds no caster there.
        if (any(tap < 0.0) || any(tap > 1.0)) continue;
        blockers.searched += 4;
        float4 stored;
        if (coarse)
            stored = sun_coarse_depths.Gather(float3(tap, float(layer)));
        else
            stored = sun_depths.Gather(float3(tap, float(layer)));
        // All four gathered texels use the tap centre's plane depth. The
        // residual within this 2x2 footprint is left to the raster bias.
        const float reference = min(point.z + dot(gradient, tap - point.xy), 1.0);
        for (uint k = 0; k < 4; ++k)
        {
            if (stored[k] < reference)
            {
                sum += stored[k];
                blockers.found += 1;
            }
        }
    }
    if (blockers.found > 0) blockers.depth = sum / float(blockers.found);
    return blockers;
}

// `taps` comparisons over a disk of `radius` around a point of one layer.
//
// An explicit level and not the implicit one. This is reached under
// per-fragment control flow, both from the facing test at the call site and
// from the depth test above, and an implicit level is derived from
// neighbouring fragments that may not have taken the same path. The map has
// one level in any case, so naming it costs nothing; it lowers to
// `OpImageSampleDrefExplicitLod` with a level of zero, which the
// disassembly shows.
float sunFiltered(float3 point, float2 gradient, float2 at, uint layer, bool coarse, float radius, uint taps, float spin)
{
    float visible = 0.0;
    for (uint i = 0; i < taps; ++i)
    {
        const float2 tap = at + vogelTap(i, taps, spin) * radius;
        // Parallax moves the disk, but the receiver plane stays anchored at
        // point.xy: its depth change includes the shift from point.xy to at.
        const float reference = min(point.z + dot(gradient, tap - point.xy), 1.0);
        if (coarse)
            visible += sun_coarse_map.SampleCmpLevelZero(float3(tap, float(layer)), reference);
        else
            visible += sun_shadow_map.SampleCmpLevelZero(float3(tap, float(layer)), reference);
    }
    return visible / float(taps);
}

// Whether texel `texel` of one layer stands in front of the receiver plane
// through `point`, compared at the texel's centre. Past the map is lit, as in
// `sunLayerVisibility`.
bool sunTexelShadowed(int2 texel, float3 point, float2 gradient, uint layer, bool coarse, int size)
{
    if (any(texel < 0) || any(texel >= size)) return false;
    const float2 centre = (float2(texel) + 0.5) / float(size);
    const float reference = min(point.z + dot(gradient, centre - point.xy), 1.0);
    float stored;
    if (coarse)
        stored = sun_coarse_depths.Load(int4(texel, int(layer), 0)).x;
    else
        stored = sun_depths.Load(int4(texel, int(layer), 0)).x;
    return stored < reference;
}

// Where an edge on side `across` of texel `home` stops running along `along`:
// the distance from the home centre to the end of the run, in texels, and
// where the boundary goes there relative to the edge. -0.5 is a step toward
// the home row (the next texel along differs from home), +0.5 a step away
// (the next texel across no longer differs). Zero means no end within
// `steps`: the run is longer than the walk. The third lane is 1 where a step
// toward the home row is a wall: the texel behind the next one, away from the
// edge, differs from home too, so the riser is taller than one texel.
float3 sunRunEnd(int2 home, int2 across, int2 along, bool shadowed, float3 point, float2 gradient, uint layer, bool coarse, int size, uint steps)
{
    for (uint i = 1; i <= steps; ++i)
    {
        const int2 texel = home + along * int(i);
        if (sunTexelShadowed(texel, point, gradient, layer, coarse, size) != shadowed)
        {
            const bool wall = sunTexelShadowed(texel - across, point, gradient, layer, coarse, size) != shadowed;
            return float3(float(i) - 0.5, -0.5, wall ? 1.0 : 0.0);
        }
        if (sunTexelShadowed(texel + across, point, gradient, layer, coarse, size) == shadowed)
            return float3(float(i) - 0.5, 0.5, 0.0);
    }
    return float3(float(steps) + 0.5, 0.0, 0.0);
}

// The height at `position` of the line through two points, each a position
// along an edge and a height across it.
float sunLineHeight(float2 a, float2 b, float position)
{
    return lerp(a.y, b.y, (position - a.x) / (b.x - a.x));
}

// The widest ramp across a straightened edge, in texels. The ramp is drawn
// only in texels the walk visits, the two rows either side of the edge, so a
// wider one would be cut off at their far sides.
static const float revector_widest_ramp = 1.0;

// A hard edge with the texel grid's staircase replaced by straight lines.
//
// After revectorization (Bondarev, "Shadow Map Silhouette Revectorization",
// I3D 2014; Macedo and Apolinario, "Revectorization-Based Shadow Mapping",
// GI 2016): find the runs of texels a straight edge leaves along the grid
// and replace each step with a line. For each side of the home texel whose
// neighbour answers differently, a walk finds both ends of the run along
// that side and how the boundary steps at each. A run that steps toward the
// home row at one end and away at the other is one tread of a staircase.
//
// The line differs from the papers'. Theirs shades only lit texels, below a
// line from the step's corner across the lit run, which moves the edge
// outward along every slope. Here the part of the home texel past the line
// takes the neighbour's answer, so both sides of an edge move and a
// straight edge keeps its area. Morphological anti-aliasing (Reshetov,
// "Morphological Antialiasing", HPG 2009) joins the middles of a tread's two
// risers, but a riser sits up to half a texel along the edge from where the
// true edge crosses between the rows, and where treads alternate in length
// that error ripples along the edge. A tread's own middle is where the true
// edge crosses the boundary between its rows, give or take the same half
// texel, but the treads beside it pin the slope over a longer span: so the
// walk also measures the next tread past each riser, one row over, where
// the staircase goes on the same way, and the line runs through their
// middles. Neighbouring treads fit overlapping windows, so their lines meet
// only nearly. On binary staircases this halved the mean distance to the
// true edge at most slopes; a staircase of equal treads keeps the offset
// no local fit can see.
//
// A run stepping toward the home row at both ends over risers one texel tall
// is the tip of a narrow wedge: from each riser's middle to the edge at the
// run's centre, MLAA's shape for such a run, so the tip narrows instead of
// keeping a square nub past the straightened edges beside it.
//
// What is left as the map has it: a run with a wall at either end, so box
// corners stay square, or stepping away at both ends; and a run longer than
// `steps`, decided per run so a tread is straightened whole or not at all.
// Each side of a feature one texel wide is a run of its own: the tip of a
// narrow wedge, which widens at one end, is straightened on both sides,
// while a bar one texel wide has no tread along its sides and stays.
//
// Texels are compared against the receiver plane at their centres, which
// is how the walk stays on a sloped receiver; GI 2016 instead nudges the
// receiver's depth when a stored depth is within a fixed epsilon of it.
//
// `ramp` is the width, in texels, over which the answer turns from one side
// of the line to the other. It hides what the line cannot place: where
// neighbouring treads' lines meet only nearly, and a line a pixel or
// narrower crawling or two layers' lines cross-fading into a double edge.
float sunRevectorized(float3 point, float2 gradient, float2 at, uint layer, bool coarse, float texel, uint steps, float ramp)
{
    const int size = int(round(1.0 / texel));
    const float2 grid = at * float(size);
    const int2 home = int2(floor(grid));
    // The lookup's place in the home texel, from -0.5 to 0.5 about its centre.
    const float2 inner = grid - float2(home) - 0.5;
    const bool shadowed = sunTexelShadowed(home, point, gradient, layer, coarse, size);
    const int2 sides[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    bool differs[4];
    for (uint k = 0; k < 4; ++k)
        differs[k] = sunTexelShadowed(home + sides[k], point, gradient, layer, coarse, size) != shadowed;
    // How much of the lookup takes the neighbours' answer.
    float crossed = 0.0;
    for (uint k = 0; k < 4; ++k)
    {
        if (!differs[k]) continue;
        const int2 across = sides[k];
        const int2 along = int2(across.y, across.x);
        // Four walks through one call in a loop: the lookup is inlined
        // wherever it is called, and every call site is another copy of the
        // walk. The first two find the run forward and backward; its length
        // is the sum of their distances, so the backward walk stops where it
        // would pass `steps`. The last two measure the next tread past each
        // end, one row over, where the staircase goes on the same way.
        float3 ends[2] = { float3(0.0), float3(0.0) };
        float3 nexts[2] = { float3(0.0), float3(0.0) };
        uint limit = steps;
        bool found = true;
        for (uint walk = 0; walk < 4; ++walk)
        {
            const uint way = walk & 1;
            const int2 direction = way == 0 ? along : -along;
            int2 start = home;
            uint budget = limit;
            if (walk >= 2)
            {
                nexts[way] = float3(0.0, 0.0, 1.0);
                // Only a tread uses its neighbours.
                if (ends[way].z != 0.0 || ends[0].y * ends[1].y >= 0.0) continue;
                // A step toward the home row puts the next tread in the row
                // behind it, a step away in the neighbour's row.
                start = home + direction * int(ends[way].x + 0.5) + (ends[way].y < 0.0 ? -across : across);
                // Past a step away, that row holds a tread only if the row
                // beyond it differs; a step toward guarantees it.
                if (ends[way].y > 0.0 && sunTexelShadowed(start + across, point, gradient, layer, coarse, size) == shadowed) continue;
                budget = steps;
            }
            const float3 end = sunRunEnd(start, across, direction, shadowed, point, gradient, layer, coarse, size, budget);
            if (walk >= 2)
            {
                nexts[way] = end;
                continue;
            }
            ends[way] = end;
            if (end.y == 0.0)
            {
                found = false;
                break;
            }
            limit = uint(float(steps) + 0.5 - end.x);
        }
        if (!found) continue;
        // Points on the edge: positions from the home centre along it,
        // heights from the edge between the rows toward the neighbour's side.
        const float position = dot(inner, float2(along));
        const bool extends_forward = nexts[0].y == ends[0].y && nexts[0].z == 0.0;
        const bool extends_backward = nexts[1].y == ends[1].y && nexts[1].z == 0.0;
        float height;
        if (ends[0].y * ends[1].y < 0.0)
        {
            // A tread: a line through the middles of the treads beside it,
            // one row over on each side, or through this tread's own middle
            // on a side without one; with neither, through its two risers.
            const float2 centre = float2(0.5 * (ends[0].x - ends[1].x), 0.0);
            const float2 forward = extends_forward ? float2(ends[0].x + 0.25 + 0.5 * nexts[0].x, 2.0 * ends[0].y) : centre;
            const float2 backward = extends_backward ? float2(-(ends[1].x + 0.25 + 0.5 * nexts[1].x), 2.0 * ends[1].y) : centre;
            if (extends_forward || extends_backward)
                height = sunLineHeight(backward, forward, position);
            else
                height = sunLineHeight(float2(-ends[1].x, ends[1].y), float2(ends[0].x, ends[0].y), position);
        }
        else if (ends[0].y < 0.0 && ends[1].y < 0.0 && ends[0].z == 0.0 && ends[1].z == 0.0)
        {
            // A tip: from the nearer riser's middle to the edge at the centre.
            const float nearer = min(ends[0].x - position, ends[1].x + position);
            const float half_run = 0.5 * (ends[0].x + ends[1].x);
            height = -0.5 * saturate(1.0 - nearer / half_run);
        }
        else
            continue;
        const float boundary = 0.5 + height;
        const float past = dot(inner, float2(across)) - boundary;
        crossed = max(crossed, saturate(0.5 + past / ramp));
    }
    const float home_visible = shadowed ? 0.0 : 1.0;
    return lerp(home_visible, 1.0 - home_visible, crossed);
}

// How much of the sun one layer of its map lets through to a point, 1 lit and
// 0 shadowed, with the lookup moved to follow the sun from the direction the
// layer was baked for.
//
// The ray from the point toward the sun now crosses the map obliquely: where
// it has climbed by a depth d it stands over the texel `parallax * d` away.
// The mean depth of the blockers found in the search estimates d. It shifts
// the comparison disk toward where those casters were baked, with comparisons
// against the receiver plane's depth there. The reach accounts for the shift
// of a caster at the near plane before clamping. The clamped reach and sparse
// gathers approximate the blocker footprint and can miss casters.
//
// Percentage-closer soft shadows with the sun's angular radius as the source.
// The map is orthographic, so a caster at depth b in front of a point at depth
// z spreads the edge over tangent * (z - b) in depth units, which
// `depth_ratio`, the map's depth span over its width, turns into the map's
// lateral coordinates. The radius is bounded below by the filter setting: a single
// texel's edge is a staircase. With revectorization on, a penumbra radius
// below half a texel is a hard edge with the staircase straightened instead,
// whatever the floor; it is that narrow wherever the caster nearly touches
// the receiver, and everywhere with a source of zero size.
float sunLayerVisibility(float3 lookup, float3 geometric_normal, float4x4 view_projection, uint layer, bool coarse, float2 parallax, float texel, float depth_ratio, uint taps, float spin)
{
    const float3 point = sunMapPoint(lookup, view_projection);
    // Outside the fit laterally is lit: every caster is inside it, and a ray
    // toward the sun keeps its map coordinates. Stated here because the
    // search reads through the depth sampler, which clamps to the edge: past
    // the map it would find the edge row's casters again, all the way to the
    // horizon.
    if (any(point.xy < 0.0) || any(point.xy > 1.0)) return 1.0;
    const float least = sun_shadow.least_filter_texels * texel;
    const float widest = max_soft_texels * texel;
    // Project two unit-length surface tangents through this layer's matrix,
    // so depth and UV signs follow the bake without screen derivatives under
    // divergent control flow. The orthographic map makes the step size cancel.
    const float3 axis = abs(geometric_normal.z) < 0.9 ? float3(0, 0, 1) : float3(0, 1, 0);
    const float3 t1 = normalize(cross(geometric_normal, axis));
    const float3 t2 = normalize(cross(geometric_normal, t1));
    const float3 a = sunMapPoint(lookup + t1, view_projection) - point;
    const float3 b = sunMapPoint(lookup + t2, view_projection) - point;
    const float determinant = a.x * b.y - a.y * b.x;
    const float2 numerator = float2(a.z * b.y - a.y * b.z, a.x * b.z - a.z * b.x);
    // At the widest radius allow at most 0.1 of the map's depth span: at
    // 4096 this covers slopes up to 17 (about 3.4 degrees from edge-on), but
    // stops nearly parallel planes sweeping through the whole depth range.
    // Bound the division itself so an exactly edge-on plane stays finite.
    const float limit = 0.1 / widest;
    const float denominator = max(max(abs(determinant), length(numerator) / limit), 1e-20);
    const float2 gradient = numerator * ((determinant < 0.0 ? -1.0 : 1.0) / denominator);
    // Keep the real depth for the plane and parallax. Each tap clamps its
    // reference only after the plane correction, so cleared depth 1 stays lit
    // beyond the far plane while baked casters can still cast long shadows.
    const float tangent = sun_shadow.source_tangent * depth_ratio;
    // Estimate the reach from how far a caster at the near plane could
    // spread the edge or shift under parallax, then clamp to the search limits.
    const float reach = clamp(max(tangent, length(parallax)) * point.z, least, widest);
    // Every tap compares against the receiver's plane within `slack` of the
    // point's own depth. Where all that the search can read stands in front
    // of the plane's nearest, it would find casters only; where none stands
    // in front of its farthest, none: the answers below, without the search.
    const float2 bounds = sunBounds(point.xy, reach, texel, layer, coarse);
    const float slack = length(gradient) * reach;
    if (bounds.y < min(point.z - slack, 1.0)) return 0.0;
    if (bounds.x >= min(point.z + slack, 1.0)) return 1.0;
    const SunBlockers blockers = sunBlockers(point, gradient, layer, coarse, reach, spin);
    if (blockers.found == 0) return 1.0;
    // Estimate full shadow if all gathered texels are blockers. The shifted
    // comparison disk can sample different texels and find lit ones.
    if (blockers.found == blockers.searched) return 0.0;
    const float depth = point.z - blockers.depth;
    const float2 at = point.xy + parallax * depth;
    // Revectorized below half a texel of penumbra radius, filtered above
    // one, both mixed between so the switch leaves no seam along a shadow
    // and the search's noisy depth no speckle at the threshold.
    const float hard = sun_shadow.revector_texels != 0 ? saturate(2.0 - 2.0 * tangent * depth / texel) : 0.0;
    float revectorized = 0.0;
    if (hard > 0.0)
        revectorized = sunRevectorized(point, gradient, at, layer, coarse, texel, sun_shadow.revector_texels, min(sun_shadow.least_filter_texels, revector_widest_ramp));
    if (hard >= 1.0) return revectorized;
    const float radius = clamp(tangent * depth, least, widest);
    const float radius_texels = radius / texel;
    const float fraction = radius_texels / full_sun_filter_texels;
    // The floor still applies when a cascade blend halves the tap budget.
    const uint floor_taps = sun_shadow.least_filter_taps;
    const uint used = clamp(uint(ceil(float(taps) * fraction * fraction)), floor_taps, max(taps, floor_taps));
    return lerp(sunFiltered(point, gradient, at, layer, coarse, radius, used, spin), revectorized, hard);
}

// One layer read of the sun's maps: a cascade's newer map, or its older one
// during a fade, with the taps it may use and its weight in the answer.
struct SunRead
{
    uint cascade;
    bool older;
    uint taps;
    float weight;
};

// The most layers one point reads: a cascade blending into the next, each in
// its fade.
static const uint max_sun_reads = 4;

// Appends the layers one cascade reads to `reads`, their weights scaled by
// `weight`, and returns the new count.
//
// A cached cascade with a previous fit reads two layers during the fade
// after its bake, mixing the previous map into the new one. Parallax shifts
// each lookup to approximate the current sun direction, and the fade spreads
// the remaining differences between the two maps over time.
// Each layer is evaluated whole, search included, before they are mixed: an
// answer one layer settles alone is not the other's. Each has half the tap
// budget, with the same floor. The optional temporal turn varies the
// sparser disks between frames for a temporal resolve.
uint sunCascadeReads(float3 world_position, uint cascade, float weight, uint taps, inout SunRead reads[max_sun_reads], uint count)
{
    const float share = sun_shadow.shares[cascade];
    if (share >= 1.0)
    {
        reads[count] = { cascade, false, taps, weight };
        return count + 1;
    }
    const uint each = max(taps / 2, sun_shadow.least_filter_taps);
    // A cascade that moved its square holds points its older map never did.
    // Read there, the older map would answer lit and the shadow would fade in
    // from nothing, so the fade starts from what was shown before the bake:
    // the next coarser cascade's newer map, or the newer map alone past the
    // last.
    const float3 before_point = sunMapPoint(world_position, sun_shadow.previous_view_projections[cascade]);
    const float2 before_inside = min(before_point.xy, 1.0 - before_point.xy);
    const float margin = (max_soft_texels + 2.0) * sun_shadow.texels[cascade];
    if (min(before_inside.x, before_inside.y) > margin)
    {
        reads[count] = { cascade, false, each, weight * share };
        reads[count + 1] = { cascade, true, each, weight * (1.0 - share) };
        return count + 2;
    }
    if (cascade + 1 < sun_shadow.count)
    {
        reads[count] = { cascade, false, each, weight * share };
        reads[count + 1] = { cascade + 1, false, each, weight * (1.0 - share) };
        return count + 2;
    }
    reads[count] = { cascade, false, each, weight };
    return count + 1;
}

// How much of the sun one layer read lets through to a point, 1 lit and 0
// shadowed.
//
// The geometric normal and not the shaded one. The offset exists to move the
// lookup off the surface the depth was recorded from, and a normal map perturbs
// how a surface faces without moving where it is, so offsetting along it would
// make the shadow follow texture detail that has no depth behind it.
float sunReadVisibility(float3 world_position, float3 geometric_normal, SunRead read, float spin)
{
    const uint cascade = read.cascade;
    const float3 lookup = world_position + geometric_normal * sun_shadow.normal_offsets[cascade];
    const float4x4 view_projection = read.older ? sun_shadow.previous_view_projections[cascade] : sun_shadow.view_projections[cascade];
    const uint layer = read.older ? sun_shadow.previous_layers[cascade] : sun_shadow.layers[cascade];
    const float2 parallax = read.older ? sun_shadow.parallax[cascade].zw : sun_shadow.parallax[cascade].xy;
    return sunLayerVisibility(lookup, geometric_normal, view_projection, layer, sun_shadow.images[cascade] != 0, parallax, sun_shadow.texels[cascade], sun_shadow.depth_ratios[cascade], read.taps, spin);
}

// The share of a cascade's width over which a point blends into the next
// coarser cascade, measured in from the edge the lookup may still read.
static const float sun_cascade_blend = 0.1;

// How much of the sun reaches a point: 1 is lit, 0 is fully shadowed, and the
// runtime strength interpolates between the two.
//
// The finest cascade whose lateral map covers the unoffset point with the
// required margin answers. Within a tenth of its width inside that margin,
// it blends into the next coarser cascade if there is one, with half the
// tap budget each. The same lateral test applies to the last cascade,
// whether it fits the scene sphere or a capped square. If no cascade passes,
// the point is lit. Past a map's far plane, the casters above can still
// shadow it (`sunLayerVisibility`).
float sunVisibility(float3 world_position, float3 geometric_normal, float2 pixel)
{
    if (sun_shadow.strength <= 0.0) return 1.0;
    // Jorge Jimenez, "Next Generation Post Processing in Call of Duty:
    // Advanced Warfare" (SIGGRAPH 2014), interleaved gradient noise.
    // Match the cloud pass's 64-frame cycle to keep the pixel offset small.
    if (sun_shadow.temporal_spin != 0)
        pixel += 5.588238 * float(sun_shadow.frame % 64u);
    const float spin = shadowNoise(pixel) * 6.28318530718;

    for (uint cascade = 0; cascade < sun_shadow.count; ++cascade)
    {
        const float3 point = sunMapPoint(world_position, sun_shadow.view_projections[cascade]);
        const float2 inside = min(point.xy, 1.0 - point.xy);
        const float edge = min(inside.x, inside.y);
        // Fixed margin of max_soft_texels plus two texels, tested before the
        // configured normal offset is applied to the lookup.
        const float margin = (max_soft_texels + 2.0) * sun_shadow.texels[cascade];
        if (edge <= margin) continue;
        const bool last = cascade + 1 >= sun_shadow.count;
        const float weight = last ? 1.0 : saturate((edge - margin) / sun_cascade_blend);
        const uint taps = weight >= 1.0 ? soft_taps : soft_taps / 2;
        // Every layer read goes through one call in one loop: the lookup is
        // inlined wherever it is called, and each call site would be another
        // copy of it in the module the driver compiles.
        SunRead reads[max_sun_reads];
        uint count = sunCascadeReads(world_position, cascade, weight, taps, reads, 0);
        if (weight < 1.0)
            count = sunCascadeReads(world_position, cascade + 1, 1.0 - weight, taps, reads, count);
        float visible = 0.0;
        for (uint i = 0; i < count; ++i)
            visible += reads[i].weight * sunReadVisibility(world_position, geometric_normal, reads[i], spin);
        return 1.0 - (1.0 - visible) * sun_shadow.strength;
    }
    return 1.0;
}

#endif

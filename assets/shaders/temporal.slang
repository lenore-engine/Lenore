// The temporal resolve: this frame's jittered picture at the render resolution
// gathered with the resolved picture of the frames before it, at the output
// resolution. One covering triangle; `temporal.zig` owns the images and says
// which history each frame reads.
//
// Per output pixel:
// - the new frame's colour, reconstructed from the 3x3 render texels around
//   the pixel, each weighted by how near its jittered sample lies;
// - the same 3x3 as a box in YCoCg, mean and spread, that last frame's colour
//   is clipped into, so history that no longer matches the scene here is
//   pulled back toward it rather than kept;
// - last frame's colour read where this surface was, `uv - motion`, with the
//   motion of the nearest surface in the 3x3 so that an edge takes the motion
//   of what is in front; where the whole 3x3 is background, which the depth
//   prepass leaves without motion, where the camera's turn last frame put it;
// - the two blended, the new frame weighing more where one of its samples
//   lands near the pixel's centre, and more again where the frame's draws
//   marked the history as not to be trusted (`reactive.zig`).
//
// Everything is gathered with each colour divided by one plus its luma and
// undone at the end, so a single very bright texel counts no more than white
// does and cannot smear across the history.

// Mirrors `temporal.PushConstants`.
struct TemporalPushConstants
{
    float2 render_size;
    float2 output_size;
    // The frame's sub-pixel offset in render pixels, x right and y down: a
    // render texel's sample sits at its centre less this.
    float2 jitter;
    float blend;
    // Nonzero takes the frame alone.
    uint reset;
    // Last frame's clip position of the background at device (x, y) is
    // `x * sky_across + y * sky_down + sky_ahead`: the view direction through
    // last frame's view-projection with w = 0, so only the camera's turning
    // moves it.
    float4 sky_across;
    float4 sky_down;
    float4 sky_ahead;
    // Kernel units in a render pixel: one, or the output pixels it spans.
    float reach;
    // Sharpness of the spline the history is read by; a half is Catmull-Rom.
    float spline;
    // `blend` where the picture moves.
    float moving_blend;
    // Nonzero trusts the history further where the picture stands still.
    float settle;
    // How much of the history's own spread the box is widened by:
    // `held_reach`. Zero for none.
    float hold;
    // The camera's travel since last frame, as clip w and clip xy: what a
    // surface of depth d is moved by past the background, for each unit of d.
    // With three lanes in one the block would grow by a row.
    float travel_ahead;
    float2 travel;
};

[[vk::push_constant]]
ConstantBuffer<TemporalPushConstants> temporal;

// The main pass's colour, motion and depth at the render resolution, fetched
// by texel.
[[vk::binding(0, 0)]] Sampler2D current;
[[vk::binding(1, 0)]] Sampler2D motion_vectors;
[[vk::binding(2, 0)]] Sampler2D depth_map;
// Last frame's resolved picture at the output resolution, through a linear
// sampler for the bicubic read below.
[[vk::binding(3, 0)]] Sampler2D history;
// How far the history may be trusted, 0 fully and 1 not at all, at the render
// resolution like the first three.
[[vk::binding(4, 0)]] Sampler2D reactive_map;
// Last frame's depth at the output resolution, the nearest of each pixel's 3x3; where
// that was all background, how long it has been so, below zero (`sky_age`).
[[vk::binding(5, 0)]] Sampler2D nearness;

struct Varying
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
Varying vertexMain(uint index : SV_VertexID)
{
    // The covering triangle of fullscreen.slang.
    const float2 uv = float2((index << 1) & 2, index & 2);

    Varying varying;
    varying.uv = uv;
    varying.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return varying;
}

struct Resolved
{
    // What the passes after this one read.
    float4 picture : SV_Target0;
    // The same value, kept for the next frame.
    float4 history : SV_Target1;
    // The nearest depth about the pixel, or the background's age, for the next frame.
    float nearness : SV_Target2;
};

// ITU-R BT.709 luma weights, which are what "brightness" means for the
// compression below; any fixed positive weights would keep it invertible.
float luma(float3 colour)
{
    return dot(colour, float3(0.2126, 0.7152, 0.0722));
}

float3 compress(float3 colour)
{
    return colour / (1.0 + luma(colour));
}

// The inverse of `compress`: a compressed colour's luma is below one.
float3 expand(float3 colour)
{
    return colour / max(1.0 - luma(colour), 1.0e-4);
}

float3 toYCoCg(float3 c)
{
    return float3(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

float3 fromYCoCg(float3 y)
{
    return float3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z);
}

// Last frame's picture at `uv`, by the Catmull-Rom spline over its 4x4 texels,
// sharper than bilinear so that reading the history every frame does not blur
// it a little more each time. `temporal.spline` above a half sharpens further,
// and changes nothing at rest, where the read falls on a texel. Five bilinear fetches: the spline's middle two
// weights on each axis are merged into one fetch between their texels, and
// the four corner texels, whose weights are the smallest, are left out and the
// rest renormalized.
//
// `spread` is how far the five differ from each other, compressed and in YCoCg.
float3 sampleHistory(float2 uv, out float3 spread)
{
    const float2 size = temporal.output_size;
    const float2 position = uv * size;
    const float2 centre = floor(position - 0.5) + 0.5;
    const float2 f = position - centre;

    const float s = temporal.spline;
    const float2 w0 = s * f * (-1.0 + f * (2.0 - f));
    const float2 w1 = 1.0 + f * f * (s - 3.0 + (2.0 - s) * f);
    const float2 w2 = f * (s + f * (3.0 - 2.0 * s + (s - 2.0) * f));
    const float2 w3 = s * f * f * (f - 1.0);

    const float2 w12 = w1 + w2;
    const float2 middle = (centre + w2 / w12) / size;
    const float2 before = (centre - 1.0) / size;
    const float2 after = (centre + 2.0) / size;

    const float2 places[5] = {
        float2(middle.x, before.y), float2(before.x, middle.y), middle,
        float2(after.x, middle.y), float2(middle.x, after.y),
    };
    const float weights[5] = { w12.x * w0.y, w0.x * w12.y, w12.x * w12.y, w3.x * w12.y, w12.x * w3.y };
    float3 total = float3(0.0, 0.0, 0.0);
    float weight = 0.0;
    float3 first_moment = float3(0.0, 0.0, 0.0);
    float3 second_moment = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint i = 0; i < 5; ++i)
    {
        const float3 tap = history.SampleLevel(places[i], 0.0).rgb;
        total += tap * weights[i];
        weight += weights[i];
        const float3 ycocg = toYCoCg(compress(tap));
        first_moment += ycocg;
        second_moment += ycocg * ycocg;
    }
    const float3 mean = first_moment / 5.0;
    spread = sqrt(max(second_moment / 5.0 - mean * mean, float3(0.0, 0.0, 0.0)));
    // The spline overshoots beside a hard edge.
    return max(total / weight, float3(0.0, 0.0, 0.0));
}

// Each axis of the Gaussian falls to a tenth at a kernel unit; their product
// weights the sample by its distance from the output pixel's centre.
float sampleWeight(float offset)
{
    const float distance = offset * temporal.reach;
    return exp(-2.3 * distance * distance);
}

// How far past its spread the neighbourhood's box reaches, in standard
// deviations. Wider keeps more history and ghosts more.
static const float box_spread = 1.25;
// The same where the picture stands still and `temporal.settle` asks for it.
// Detail finer than a render pixel is missing from most frames, so the narrow
// box takes it out of the history again.
static const float still_spread = 2.5;
// A gap between leaves or a far shadow thinner than a render pixel falls
// between the samples of some frames. The 3x3 is all of one colour then, its
// box shrinks to that colour, and the detail goes out and comes back with the
// jitter. The history still shows it, so the box also reaches as far as the
// history differs around the pixel, by this much times `temporal.hold`. At every
// speed alike: thin shadows kept only at rest would make the picture brighten
// as one sets off. An even area uncovered by something in front is still clipped
// at once, for the history is even there too.
static const float held_reach = 2.5;
// Render pixels at which a pixel looks for other motion about it. Where something
// passes over a still picture, what it has just uncovered is clipped as strictly
// as what moves, or the wider boxes would keep its wake.
static const int guard_reach = 4;

// How unlike two motions may be for that, in output pixels, and by which share of
// the texel's own: from a moving eye nearer ground and grass moves faster.
static const float guard_least = 0.25;
static const float guard_share = 0.2;

// One where all about the texel moves as it does, zero where something does not.
float movesAlike(int2 texel, int2 last, float2 motion)
{
    float most = 0.0;
    [unroll]
    for (uint i = 0; i < 4; ++i)
    {
        const int2 aside = guard_reach * int2((i & 1) != 0 ? 1 : -1, (i & 2) != 0 ? 1 : -1);
        const float2 other = motion_vectors.Load(int3(clamp(texel + aside, int2(0, 0), last), 0)).xy;
        most = max(most, length((other - motion) * temporal.output_size));
    }
    return saturate(1.0 - (most - guard_share * length(motion * temporal.output_size)) / guard_least);
}

// Output pixels by which something may have moved past what it uncovered and
// still count as one with it, and the span over which that ends.
static const float uncovered_least = 0.5;
static const float uncovered_span = 1.0;

// Where a surface of depth `depth` on the pixel's ray was last frame, in clip
// xy and w over its distance: `sky` is the background's.
float3 travelled(float3 sky, float depth)
{
    return sky + depth * float3(temporal.travel, temporal.travel_ahead);
}

// One where the history at `history_uv` shows something that stood before the
// pixel's surface, zero where it shows the surface itself. `movesAlike` sees only
// what is still near by; a trunk close to a walking eye is further off by the
// next frame, and its edge would stay in the picture as a line for each frame.
// `was` is the nearest that stood there.
float uncovered(float3 sky, float depth, float was)
{
    const float3 own = travelled(sky, depth);
    // The surface's own depth last frame, of a smaller distance the larger.
    const float before = depth / max(own.z, 1.0e-4);
    if (was <= before) return 0.0;
    const float3 other = travelled(sky, depth + was - before);
    if (own.z <= 0.0 || other.z <= 0.0) return 1.0;
    const float apart = length((other.xy / other.z - own.xy / own.z) * 0.5 * temporal.output_size);
    return saturate((apart - uncovered_least) / uncovered_span);
}

// `nearness` of a pixel goes down by this for each frame that shows only background
// about it, to no less than minus one.
static const float sky_age = 1.0 / 64.0;
// Frames of background alone after which the history's own spread no longer widens
// the box, and the span over which that ends: about the jitter's cycle, in which a twig
// thinner than a render pixel is met again. Without an end a crown's sifted pixels stay in
// an empty sky for seconds, held by their own spread.
static const float sky_holds = 12.0;
static const float sky_lets_go = 16.0;

// `point` moved toward the box's centre until it lies inside, along the line
// to the centre, so its hue is kept where clamping each axis would change it.
float3 clipToBox(float3 point, float3 low, float3 high)
{
    const float3 centre = 0.5 * (high + low);
    const float3 extent = 0.5 * (high - low) + 1.0e-5;
    const float3 offset = point - centre;
    const float3 reach = abs(offset / extent);
    const float most = max(reach.x, max(reach.y, reach.z));
    return most > 1.0 ? centre + offset / most : point;
}

[shader("fragment")]
[require(spvImageGatherExtended)]
Resolved fragmentMain(Varying varying)
{
    // Where this output pixel's centre falls among the render texels' samples,
    // in render pixels: texel i's sample sits at i + 0.5 - jitter, so offsetting
    // the point by the jitter instead compares it with plain texel centres.
    const float2 point = varying.uv * temporal.render_size + temporal.jitter;
    const int2 nearest = int2(floor(point));
    const int2 last = int2(temporal.render_size) - 1;

    // Shift the window at the border so each read is a distinct render texel.
    const int2 base = clamp(nearest, int2(1, 1), last - 1);
    const float2 offset = float2(base) + 0.5 - point;
    const float3 wx = float3(sampleWeight(offset.x - 1.0), sampleWeight(offset.x), sampleWeight(offset.x + 1.0));
    const float3 wy = float3(sampleWeight(offset.y - 1.0), sampleWeight(offset.y), sampleWeight(offset.y + 1.0));
    const float nearest_weight = max(wx.x, max(wx.y, wx.z)) * max(wy.x, max(wy.y, wy.z));

    float3 gathered = float3(0.0, 0.0, 0.0);
    float gathered_weight = 0.0;
    float reactive = 0.0;
    float3 first_moment = float3(0.0, 0.0, 0.0);
    float3 second_moment = float3(0.0, 0.0, 0.0);
    float3 darkest = float3(1.0e9, 1.0e9, 1.0e9);
    float3 brightest = float3(-1.0e9, -1.0e9, -1.0e9);
    float closest_depth = -1.0;
    int2 closest = nearest;

    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const int2 texel = base + int2(x, y);
            const float3 colour = compress(current.Load(int3(texel, 0)).rgb);
            const float w = wx[x + 1] * wy[y + 1];
            gathered += colour * w;
            gathered_weight += w;
            // Reconstructed like the colour, so a marked layer's edge takes
            // the history back in as gradually as its colour fades out.
            reactive += reactive_map.Load(int3(texel, 0)).r * w;

            const float3 ycocg = toYCoCg(colour);
            first_moment += ycocg;
            second_moment += ycocg * ycocg;
            darkest = min(darkest, ycocg);
            brightest = max(brightest, ycocg);

            // Depth runs from 1 at the near plane, so the nearest surface is the
            // largest value.
            const float depth = depth_map.Load(int3(texel, 0)).r;
            if (depth > closest_depth)
            {
                closest_depth = depth;
                closest = texel;
            }
        }
    }

    const float3 now = gathered / gathered_weight;
    reactive /= gathered_weight;
    float2 history_uv;
    bool behind = false;
    // The output pixel's own centre, which no jitter moves.
    const float2 device = varying.uv * 2.0 - 1.0;
    const float4 sky = device.x * temporal.sky_across + device.y * temporal.sky_down + temporal.sky_ahead;
    // The depth clear is the far plane, and the background is drawn there.
    if (closest_depth <= 0.0)
    {
        // A turn of more than a right angle puts the direction behind last
        // frame's camera, where nothing of it was seen.
        behind = sky.w <= 0.0;
        history_uv = sky.xy / sky.w * 0.5 + 0.5;
    }
    else
    {
        history_uv = varying.uv - motion_vectors.Load(int3(closest, 0)).xy;
    }
    const bool outside = behind || any(history_uv < 0.0) || any(history_uv > 1.0);

    float3 result = now;
    float seen = max(closest_depth, 0.0);
    if (temporal.reset == 0 && !outside)
    {
        const float3 mean = first_moment / 9.0;
        const float3 spread = sqrt(max(second_moment / 9.0 - mean * mean, float3(0.0, 0.0, 0.0)));
        // The spread's box cut to the neighbourhood's own extremes. A point
        // of light (a star) widens the spread so far that the box reached
        // below anything in the 3x3, and the Catmull-Rom's negative lobes
        // round it then survived the clip and gathered, frame on frame,
        // into a dark ring darker than the sky.
        // At rest the spline has no lobes, so the cut is let go there.
        const float moved = length((varying.uv - history_uv) * temporal.output_size);
        float alike = 1.0;
        float holds = temporal.hold;
        if (temporal.hold > 0.0)
        {
            const float4 around = nearness.GatherRed(history_uv);
            const float was = max(max(around.x, around.y), max(around.z, around.w));
            alike = movesAlike(nearest, last, varying.uv - history_uv) * (1.0 - uncovered(sky.xyw, seen, was));
            if (seen <= 0.0)
            {
                seen = max(min(was, 0.0) - sky_age, -1.0);
                holds *= saturate(1.0 - (-seen / sky_age - sky_holds) / sky_lets_go);
            }
        }
        const float still = temporal.settle * alike * saturate(1.0 - 4.0 * moved);
        const float reach = lerp(box_spread, still_spread, still);
        const float3 widest_low = mean - reach * spread;
        const float3 widest_high = mean + reach * spread;
        float3 low = lerp(max(widest_low, darkest), widest_low, still);
        float3 high = lerp(min(widest_high, brightest), widest_high, still);
        float3 history_spread;
        // The spline can undershoot below zero next to a bright texel.
        const float3 before = compress(max(sampleHistory(history_uv, history_spread), float3(0.0, 0.0, 0.0)));
        const float3 held = held_reach * holds * alike * history_spread;
        // With nothing held the box is left as it is, whatever the cut made of it.
        if (temporal.hold > 0.0)
        {
            low = min(low, mean - held);
            high = max(high, mean + held);
        }
        const float3 kept = fromYCoCg(clipToBox(toYCoCg(before), low, high));
        // At full coverage the frame is taken alone. FSR reads the same
        // input with the same meaning but not the same effect: it dilates
        // the mask by a pixel and lets the history recover over frames.
        const float weight = lerp(lerp(temporal.moving_blend, temporal.blend, still) * nearest_weight, 1.0, reactive);
        result = lerp(kept, now, weight);
    }

    const float4 picture = float4(expand(result), 1.0);
    Resolved resolved;
    resolved.picture = picture;
    resolved.history = picture;
    resolved.nearness = seen;
    return resolved;
}

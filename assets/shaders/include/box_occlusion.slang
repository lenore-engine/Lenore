// Signed polygon irradiance: sum angle(a,b) * dot(n, normalize(cross(a,b)))
// divided by 2 pi. Corners wind inward on a box face, so a face seen from
// outside contributes positively. Clip before normalizing at the horizon.
float boxFaceOcclusion(float3 corners[4], float3 normal)
{
    float3 clipped[5];
    uint count = 0;
    float3 previous = corners[3];
    float previous_height = dot(normal, previous);
    for (uint i = 0; i < 4; ++i)
    {
        const float3 current = corners[i];
        const float height = dot(normal, current);
        if ((height > 0.0) != (previous_height > 0.0))
            clipped[count++] = lerp(previous, current, previous_height / (previous_height - height));
        if (height > 0.0) clipped[count++] = current;
        previous = current;
        previous_height = height;
    }
    if (count < 3) return 0.0;

    float3 directions[5];
    for (uint i = 0; i < count; ++i)
    {
        const float squared = dot(clipped[i], clipped[i]);
        if (squared <= 1e-16) return 0.0;
        directions[i] = clipped[i] * rsqrt(squared);
    }
    float sum = 0.0;
    for (uint i = 0; i < count; ++i)
    {
        const float3 a = directions[i];
        const float3 b = directions[(i + 1) % count];
        const float3 edge = cross(a, b);
        const float squared = dot(edge, edge);
        // Coincident corners can be introduced by clipping at a vertex.
        if (squared > 1e-16)
            sum += acos(clamp(dot(a, b), -1.0, 1.0)) * dot(normal, edge * rsqrt(squared));
    }
    return max(sum / (2.0 * 3.141592653589793), 0.0);
}

float boxFace(float3 lo, float3 hi, uint axis, bool high, float3 normal)
{
    const uint u = (axis + 1) % 3;
    const uint v = (axis + 2) % 3;
    float3 corners[4];
    float3 first = lo;
    first[axis] = high ? hi[axis] : lo[axis];
    corners[0] = first;
    corners[1] = first;
    corners[1][u] = hi[u];
    corners[2] = hi;
    corners[2][axis] = first[axis];
    corners[3] = first;
    corners[3][v] = hi[v];
    if (high)
    {
        const float3 swap = corners[1];
        corners[1] = corners[3];
        corners[3] = swap;
    }
    return boxFaceOcclusion(corners, normal);
}

// The faces of a box the point lies outside of; lo and hi relative to it.
float boxSides(float3 lo, float3 hi, float3 normal)
{
    float occlusion = 0.0;
    for (uint axis = 0; axis < 3; ++axis)
    {
        if (lo[axis] > 0.0) occlusion += boxFace(lo, hi, axis, false, normal);
        if (hi[axis] < 0.0) occlusion += boxFace(lo, hi, axis, true, normal);
    }
    return occlusion;
}

float boxVisibility(float3 position, float3 normal)
{
    float visibility = 1.0;
    const float radius = lights.box_occlusion.radius;
    for (uint i = 0; i < min(lights.box_occlusion.count, max_occluders); ++i)
    {
        const float3 lo = lights.occluders[i].min - position;
        const float3 hi = lights.occluders[i].max - position;
        const float3 separation = max(max(lo, -hi), float3(0.0));
        const float squared = dot(separation, separation);
        if (squared >= radius * radius) continue;

        float occlusion = 0.0;
        if (lo.x < 0.01 && hi.x > -0.01 && lo.z < 0.01 && hi.z > -0.01 && hi.y > 0.01)
        {
            // A floor-reaching furniture proxy still shades the floor beneath
            // it: its top is a ceiling seen from below, with inward winding up.
            float3 ceiling_lo = lo;
            ceiling_lo.y = hi.y;
            const float top = boxFace(ceiling_lo, hi, 1, false, normal);
            // The top alone is lighter than the side face seen just outside
            // the plan; the value from 2 cm past the nearest side keeps the
            // floor under an overhang no lighter than the floor beside it.
            float3 shift = float3(lo.x - 0.02, 0.0, 0.0);
            float nearest = -lo.x;
            if (hi.x < nearest) { nearest = hi.x; shift = float3(hi.x + 0.02, 0.0, 0.0); }
            if (-lo.z < nearest) { nearest = -lo.z; shift = float3(0.0, 0.0, lo.z - 0.02); }
            if (hi.z < nearest) { shift = float3(0.0, 0.0, hi.z + 0.02); }
            occlusion = max(top, boxSides(lo - shift, hi - shift, normal));
        }
        else
        {
            // Furniture does not shade its own surfaces, which lie on its box.
            if (all(lo < 0.01) && all(hi > -0.01)) continue;
            occlusion = boxSides(lo, hi, normal);
        }
        const float weight = saturate(1.0 - sqrt(squared) / radius);
        visibility *= 1.0 - weight * saturate(occlusion);
    }
    return visibility;
}

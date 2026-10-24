#pragma once
// The distances along a ray from height `h` with vertical component `dy` to
// a sphere `altitude` above the ground, nearer first, or (-1, -1) where it
// misses. In the form `include/atmosphere.slang` uses for the same reason:
// the squared radii never meet in one subtraction, and the root nearer zero
// comes from the quotient rather than as a difference of two large numbers.
float2 shellRoots(float radius, float h, float dy, float altitude)
{
    const float b = (h + radius) * dy;
    const float c = (h - altitude) * (h + altitude + 2.0 * radius);
    const float discriminant = b * b - c;
    if (discriminant < 0.0) return float2(-1.0, -1.0);
    const float q = -(b + (b >= 0.0 ? 1.0 : -1.0) * sqrt(discriminant));
    const float first = q;
    const float second = c / q;
    return float2(min(first, second), max(first, second));
}

// Height above the ground of `p`, a point relative to the ground under
// where the ray starts, written as `height` in the atmosphere include.
float cloudHeight(float radius, float3 p)
{
    const float r = length(p + float3(0.0, radius, 0.0));
    return (dot(p, p) + 2.0 * radius * p.y) / (r + radius);
}


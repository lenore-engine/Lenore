#pragma once
// Bayer's 4x4 ordered-dither matrix: each step of a 2x2 pattern refined by
// the same pattern, so neighbouring thresholds are as far apart as the grid
// allows.
static const float bayer[16] = {
    0.0, 8.0, 2.0, 10.0,
    12.0, 4.0, 14.0, 6.0,
    3.0, 11.0, 1.0, 9.0,
    15.0, 7.0, 13.0, 5.0,
};

// The threshold for a cell, strictly inside (0, 1). The cell may be negative.
float bayerThreshold(float2 cell)
{
    const uint2 at = uint2(cell - 4.0 * floor(cell / 4.0));
    return (bayer[at.y * 4 + at.x] + 0.5) / 16.0;
}

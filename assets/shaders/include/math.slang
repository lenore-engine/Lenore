#pragma once

// Ratio of a circle's circumference to its diameter.
static const float pi = 3.14159265358979;
// One full turn in radians.
static const float tau = 2.0 * pi;
// One quarter turn in radians.
static const float half_pi = 0.5 * pi;
// One eighth turn in radians.
static const float quarter_pi = 0.25 * pi;
// One degree in radians.
static const float degree = pi / 180.0;

// Relative luminance weights for linear Rec. 709 primaries.
static const float3 luma_weights = float3(0.2126, 0.7152, 0.0722);

// Square root of two, the diagonal length of a unit square.
static const float sqrt_two = 1.41421356;
// Reciprocal of the golden ratio, used to space successive samples.
static const float inverse_golden_ratio = 0.618034;
// One third as a floating-point fraction.
static const float one_third = 1.0 / 3.0;

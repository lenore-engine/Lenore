// ACES matrices and fit: BakingLab/ACES.hlsl, Stephen Hill / MJP (MIT).
// https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
// Copyright (c) 2016 MJP
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Tone mapping and display encoding, for a style's composition
// (`frame3d_output.slang`, `style/compose.slang`).

#pragma once

// Mellow's GLSL constructor lists columns. These Slang constructors list rows,
// transposed from those lists, and mul(matrix, colour) multiplies a column
// vector on the right, as BakingLab does. -matrix-layout-row-major controls
// storage, not this algebra (Slang User Guide, "Two conventions of matrix
// transform math"). These constants do not cross the host/shader boundary.
static const float3x3 ACESInputMat = float3x3(
    0.59719, 0.35458, 0.04823,
    0.07600, 0.90834, 0.01566,
    0.02840, 0.13383, 0.83777);
static const float3x3 ACESOutputMat = float3x3(
    1.60475, -0.53108, -0.07367,
    -0.10208, 1.10813, -0.00605,
    -0.00327, -0.07276, 1.07602);

float3 RRTAndODTFit(float3 v)
{
    return (v * (v + 0.0245786) - 0.000090537) /
        (v * (0.983729 * v + 0.4329510) + 0.238081);
}

float3 aces(float3 colour)
{
    colour = mul(ACESInputMat, colour);
    colour = RRTAndODTFit(colour);
    return saturate(mul(ACESOutputMat, colour));
}

float encodeChannel(float linear_value)
{
    return linear_value <= 0.0031308
        ? linear_value * 12.92
        : 1.055 * pow(linear_value, 1.0 / 2.4) - 0.055;
}

float3 encodeSrgb(float3 linear_value)
{
    return float3(
        encodeChannel(linear_value.x),
        encodeChannel(linear_value.y),
        encodeChannel(linear_value.z));
}

// The display colour of light in the colour target's scale: exposed, tone
// mapped by the ACES fit and encoded as sRGB.
float3 display(float3 radiance, float exposure)
{
    return encodeSrgb(aces(radiance * exposure));
}

// Interleaved gradient noise (Jimenez 2014), half a step of the 8-bit target
// either way, so dark gradients do not band.
float gradientNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

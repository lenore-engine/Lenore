#pragma once
// The optical depth of the fog (`Clouds.fog_density`) over `distance` along a
// straight ray from height `from` to height `to`: the exponential's closed
// form, its mean over the rise times the length, or its value at `from` where
// the ray is level within a metre and the quotient would lose its digits.
float fogDepth(Clouds layer, float from, float to, float distance)
{
    if (layer.fog_density <= 0.0 || distance <= 0.0) return 0.0;
    const float scale = layer.fog_height;
    const float low = exp(-from / scale);
    const float rise = to - from;
    const float mean = abs(rise) > 1.0 ? scale * (low - exp(-to / scale)) / rise : low;
    return layer.fog_density * mean * distance;
}


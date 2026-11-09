// The engine's composition (`frame3d_output.slang`, which declares
// `Composition` and `output`): the surfaces tone-mapped, the fog laid over
// them and the glaze over both, the same way, in display colour. A game's own
// `compose.slang` replaces it.
//
// The fog is laid smooth, as a painter glazes atmosphere over a drawing: its
// gradient is what tells how deep a thing stands in it.
float3 compose(Composition composition)
{
    const float exposure = output.exposure.x;
    float3 surface = display(composition.radiance, exposure);
    const float opacity = 1.0 - composition.fog.a;
    // The light the fog sends back per unit of its opacity: its colour.
    if (opacity > 1e-4)
        surface = lerp(surface, display(composition.fog.rgb / opacity, exposure), opacity);
    if (composition.glaze.a > 1e-4)
        surface = lerp(surface, display(composition.glaze.rgb / composition.glaze.a, exposure), saturate(composition.glaze.a));
    // Half an 8-bit step of noise, so a long shallow gradient does not band.
    return surface + (gradientNoise(composition.cell + output.pattern.xy * 4.0) - 0.5) / 255.0;
}

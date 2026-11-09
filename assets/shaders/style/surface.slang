// The engine's light on a surface (`frame3d_opaque.slang`, which declares
// `Surface` and `shadow_map`): the sky's and the ground's ambient over the
// hemisphere the normal faces, and the sun through the shadow map and the
// clouds' shadow, then fog; nothing for the style target. A game's own
// `surface.slang` replaces it.
Lit lit(Surface surface)
{
    const float3 ambient = lerp(light.ambient_ground.rgb, light.ambient_sky.rgb, surface.normal.y * 0.5 + 0.5);
    float3 direct = float3(0.0);
    if (light.toward.w > 0.0)
    {
        const float facing = max(dot(surface.normal, light.toward.xyz), 0.0);
        if (facing > 0.0)
            direct = light.direct.rgb * facing * visibility(shadow_map, surface.world, surface.normal, facing) * cloudShadow(surface.world);
    }
    Lit given;
    given.colour = applyFog(surface.albedo * (ambient + direct) + surface.emission, surface.world);
    given.style = float4(0.0);
    return given;
}

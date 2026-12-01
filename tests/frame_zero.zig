const std = @import("std");
const lenore = @import("lenore");
const scene = @import("lenore-scene");
const gpu = @import("lenore-gpu");
const zm = @import("zmath");

const testing = std.testing;
const ZeroLook = @FieldType(lenore.Look, "frame_zero");
const Shadow = @FieldType(@FieldType(lenore.Engine, "shadows"), "frame_zero");

test "frame zero defaults are noon and pack independent sky and fog controls" {
    var look: ZeroLook = .{};
    const matrix = gpu.mat4(zm.identity());
    var block = look.pack(matrix, null, false);
    try testing.expectEqual(@as(f32, 0), block.toward[3]);
    try testing.expectEqual(@as(f32, 0.0008), block.fog[3]);
    try testing.expectEqual(@as(f32, 80), block.fog_shape[1]);
    try testing.expectEqual(matrix, block.shadow_view_projection);
    look.moon_earthshine = 0.25;
    look.moon_albedo_mean = 0.12;
    look.fog_reference_height = 42;
    block = look.pack(matrix, null, true);
    try testing.expectEqual(@as(f32, 1), block.toward[3]);
    try testing.expectEqual(@as(f32, 0.25), block.moon_toward[3]);
    try testing.expectEqual(@as(f32, 0.12), block.moon_north[3]);
    try testing.expectApproxEqAbs(@sin(look.moon_angular_radius), block.moon_disc[3], 1e-7);
    try testing.expectEqual(@as(f32, 42), block.fog_shape[0]);
    try testing.expectApproxEqAbs(@cos(look.sun_angular_radius), block.sun_disc[3], 1e-7);
    look.day.source = .none;
    try testing.expectEqual(@as(f32, 0), look.pack(matrix, null, true).toward[3]);
}

test "frame zero shadow offsets are texels of the fit" {
    const look: ZeroLook = .{};
    const matrix = gpu.mat4(zm.identity());
    try testing.expectEqual([4]f32{ 0, 0, 0, 0 }, look.pack(matrix, null, true).shadow);
    const fit = try scene.SunShadowFit.compute(.{ .centre = @splat(0), .radius = 100 }, look.day.toward, gpu.frame3d.shadow_map_size);
    const shadow = look.pack(matrix, fit, true).shadow;
    try testing.expectApproxEqRel(look.shadow_depth_bias_texels * fit.texel_world_size / fit.depth_span, shadow[0], 1e-6);
    try testing.expectApproxEqRel(look.shadow_normal_offset_texels * fit.texel_world_size, shadow[1], 1e-6);
}

test "one shadow map rebakes whole for first use source still changes and a quarter degree turn" {
    var look: ZeroLook = .{};
    var cache: Shadow = .{};
    try testing.expect(cache.needsBake(look.day));
    cache = .{
        .source = .sun,
        .fit = try scene.SunShadowFit.compute(.{ .centre = @splat(0), .radius = 100 }, look.day.toward, gpu.frame3d.shadow_map_size),
        .dirty = false,
    };
    try testing.expect(!cache.needsBake(look.day));
    cache.moved = true;
    try testing.expect(!cache.needsBake(look.day));
    cache.moved = false;
    cache.dirty = true;
    try testing.expect(cache.needsBake(look.day));
    cache.dirty = false;
    look.day.source = .moon;
    try testing.expect(cache.needsBake(look.day));
    look.day.source = .sun;
    const elevation = std.math.degreesToRadians(@as(f32, 50.2));
    look.day.toward = .{ @cos(elevation), @sin(elevation), 0 };
    try testing.expect(!cache.needsBake(look.day));
    const turned = std.math.degreesToRadians(@as(f32, 50.3));
    look.day.toward = .{ @cos(turned), @sin(turned), 0 };
    try testing.expect(cache.needsBake(look.day));
    look.day.source = .none;
    cache.dirty = true;
    try testing.expect(!cache.needsBake(look.day));
}

test "moving casters rebake alone once a whole bake exists and a source shines" {
    var look: ZeroLook = .{};
    var cache: Shadow = .{ .moved = true };
    try testing.expect(!cache.needsMovingBake(look.day));
    cache = .{
        .source = .sun,
        .fit = try scene.SunShadowFit.compute(.{ .centre = @splat(0), .radius = 100 }, look.day.toward, gpu.frame3d.shadow_map_size),
        .dirty = false,
    };
    try testing.expect(!cache.needsMovingBake(look.day));
    cache.moved = true;
    try testing.expect(cache.needsMovingBake(look.day));
    look.day.source = .none;
    try testing.expect(!cache.needsMovingBake(look.day));
    look.day.source = .sun;
    try testing.expect(cache.needsMovingBake(look.day));
}

test "reference extensions reject frame zero before touching device or input" {
    var engine: lenore.Engine = undefined;
    engine.renderer = null;
    try testing.expectError(error.ReferenceFrameOnly, engine.referenceRenderer());
    try testing.expectError(error.ReferenceFrameOnly, engine.setAtmosphere(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.setClouds(undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.setStars(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.setHighClouds(undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.setAirglow(undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.relightMoon(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.relightSky(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.readSkyCube(undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.buildIndirect(undefined, undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.settleIndirect(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.prepareIndirect(undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.abandonIndirect());
    try testing.expectError(error.ReferenceFrameOnly, engine.inspectProbeRays(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.inspectProbeCoefficients(undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.promoteIndirect());
    try testing.expectError(error.ReferenceFrameOnly, engine.requestProbeInspection());
    try testing.expectError(error.ReferenceFrameOnly, engine.refitSun(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.refitLocalShadows(undefined, undefined));
    try testing.expectError(error.ReferenceFrameOnly, engine.resetTemporalHistory());
}

test "application formats and targets come from frame zero without a reference owner" {
    var frame: gpu.frame3d.Frame = undefined;
    frame.targets.colour.format = .b10g11r11_ufloat_pack32;
    frame.targets.depth.format = .d32_sfloat;
    frame.targets.colour.width = 640;
    frame.targets.colour.height = 400;
    var engine: lenore.Engine = undefined;
    engine.renderer = null;
    engine.frame3d = &frame;
    try testing.expectEqual(&frame.targets.colour, engine.colourTarget());
    try testing.expectEqual(&frame.targets.depth, engine.depthTarget());
    try testing.expectEqual(gpu.vk.Extent2D{ .width = 640, .height = 400 }, engine.targetExtent());
    try testing.expectEqual(@as(?gpu.vk.Format, frame.targets.colour.format), engine.mainPassFormats().colour);
    try testing.expectEqual(@as(?gpu.vk.Format, frame.targets.depth.format), engine.mainPassFormats().depth);
}

test "frame zero refuses reference upscaling before constructing pipelines" {
    var engine: lenore.Engine = undefined;
    engine.allocator = testing.allocator;
    engine.init_phase = .device;
    engine.renderer = null;
    engine.frame3d = null;
    engine.renderer_options.frame_renderer = .frame_zero;
    engine.renderer_options.metering = false;
    engine.renderer_options.atmosphere = false;
    engine.renderer_options.clouds = false;
    engine.renderer_options.temporal = false;
    engine.renderer_options.upscaler = .fsr;
    try testing.expectError(error.ReferenceFrameOnly, engine.initRenderer(null));
    try testing.expectEqual(@as(?gpu.Renderer, null), engine.renderer);
    try testing.expectEqual(@as(?*gpu.frame3d.Frame, null), engine.frame3d);
}

const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const lenore = @import("lenore");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");

const testing = std.testing;

// The loop is generic over its components, so nothing compiles its body until
// a tuple of them is named. `_ = &Engine.run` does not: a reference to a generic
// function is not an instantiation, and a body only a reach line names would
// stay unanalysed however green the build.
//
// `@TypeOf` on a call is what instantiates without running. The return type is
// an inferred error set, so the compiler has to walk the body to know it, and a
// mistake anywhere inside stops the build here.

// Every hook, and none of the functions `pub`: the table names them from inside
// the component's own type, so visibility is not what decides whether they run.
const Full = struct {
    pub const hooks: lenore.Hooks(Full) = .{
        .ui_regions = uiRegions,
        .event = event,
        .resize = resize,
        .update = update,
        .compute = compute,
        .shadow = shadow,
        .prelight = prelight,
        .record = record,
        .depth = depth,
        .ui_draw = uiDraw,
    };

    fn uiRegions(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: *imui.WidgetContext) !void {}
    fn event(_: *Full, _: *lenore.Engine, _: platform.Event, _: bool) !void {}
    fn resize(_: *Full, _: *lenore.Engine, _: platform.Extent2D) !void {}
    fn update(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: lenore.FrameTime) !void {}
    fn compute(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: gpu.vk.CommandBuffer) !void {}
    fn shadow(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: gpu.vk.CommandBuffer, _: lenore.SunCasterPass) !void {}
    fn prelight(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: gpu.vk.CommandBuffer) !void {}
    fn record(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: gpu.vk.CommandBuffer) !void {}
    fn depth(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: gpu.vk.CommandBuffer) !void {}
    fn uiDraw(_: *Full, _: *lenore.Engine, _: *lenore.Level, _: *imui.WidgetContext) !void {}
};

// One hook, which is the common shape of a component.
const Partial = struct {
    pub const hooks: lenore.Hooks(Partial) = .{ .update = update };

    fn update(_: *Partial, _: *lenore.Engine, _: *lenore.Level, _: lenore.FrameTime) !void {}
};

test "the loop compiles for a component that names every hook" {
    var full: Full = .{};
    const engine: *lenore.Engine = undefined;
    const level: *lenore.Level = undefined;
    _ = @TypeOf(engine.run(level, .{&full}));
}

test "the loop compiles for several components and for none" {
    var full: Full = .{};
    var partial: Partial = .{};
    const engine: *lenore.Engine = undefined;
    const level: *lenore.Level = undefined;
    _ = @TypeOf(engine.run(level, .{ &partial, &full }));
    _ = @TypeOf(engine.run(level, .{}));
}

test "the device phase is independently destructible" {
    var engine: lenore.Engine = undefined;
    try engine.initDevice(testing.allocator, .{
        .title = "Lenore device initialization test",
        .extent = .{ .width = 64, .height = 64 },
        .frame_capacity = .{ .instances = 0, .joints = 0 },
        .morph_capacity = .{ .meshes = 0, .weights = 0 },
        .material_capacity = 0,
    });
    defer engine.deinit();
}

fn bake(request: lenore.shadow.ShadowBakeRequest) gpu.renderer.ShadowBake {
    return request.decide();
}

test "every-frame sun refits reuse the last box unless the caller refitted" {
    var shadows = lenore.shadow.Shadows.init(.{ 24, 128, 1024 }, 2, @splat(.cached));
    shadows.cascade_bake[0] = .every_frame;
    try testing.expect(shadows.takeSunRefitBox() == null);

    const box: @TypeOf(shadows.sun_box.?) = .{ .min = .{ -32, -32, -32 }, .max = .{ 32, 32, 32 } };
    shadows.sun_box = box;
    shadows.sun = .{ .index = 0, .cascades = .{} };
    shadows.sun.?.cascades.count = 2;
    shadows.sun_refitted = true;
    try testing.expect(shadows.takeSunRefitBox() == null);
    try testing.expectEqualDeep(box, shadows.takeSunRefitBox().?);
    try testing.expectEqualDeep(box, shadows.takeSunRefitBox().?);

    shadows.cascade_bake = @splat(.cached);
    shadows.sun.?.cascades.cascades[0].bake = .every_frame;
    try testing.expectEqualDeep(box, shadows.takeSunRefitBox().?);
    shadows.sun.?.cascades.cascades[0].bake = .cached;
    shadows.cascade_bake[2] = .every_frame;
    try testing.expect(shadows.takeSunRefitBox() == null);

    shadows.cascade_bake[0] = .every_frame;
    shadows.reset();
    try testing.expect(shadows.takeSunRefitBox() == null);
}

test "abandoning a shadow bake withdraws published layers and keeps their fits" {
    var shadows = lenore.shadow.Shadows.init(.{ 24, 128, 1024 }, 2, @splat(.cached));
    shadows.sun = .{ .index = 0, .cascades = .{} };
    const cascades = &shadows.sun.?.cascades;
    try cascades.refitView(.{ .min = .{ -32, -32, -32 }, .max = .{ 32, 32, 32 } }, .{ 0, 1, 0 }, .{
        .eye = .{ 0, 0, 0 },
        .forward = .{ 0, 0, 0 },
        .spread = 1,
    }, .{ .count = 2, .fine_size = 512, .coarse_size = 512 });
    const cascade = &cascades.cascades[0];
    cascades.baked(0);
    const fit = cascade.shown.?;
    cascade.target = fit;
    cascades.baked(0);
    try testing.expect(cascade.previous != null);

    shadows.dirty = false;
    shadows.abandonSunBake();
    try testing.expect(shadows.dirty);
    try testing.expect(cascade.shown == null);
    try testing.expect(cascade.previous == null);
    try testing.expectEqualDeep(fit, cascade.target.?);
    cascades.baked(0);
    try testing.expectEqual(@as(f32, 1), cascade.share());
}

test "shadows switched off never re-record the map" {
    // Whatever else is true. The renderer has already baked once on its own
    // account, the shader returns before sampling, and nothing reads what the
    // map holds.
    try testing.expectEqual(gpu.renderer.ShadowBake.reuse, bake(.{
        .shadows_on = false,
        .were_on = true,
        .map_stale = true,
        .casters_move = true,
    }));
    try testing.expectEqual(gpu.renderer.ShadowBake.reuse, bake(.{
        .shadows_on = false,
        .were_on = false,
        .map_stale = false,
        .casters_move = false,
    }));
}

test "switching shadows on re-records whatever the map last held" {
    // The one case a still scene must still bake: while shadows were off the
    // casters moved and the sun may have, and nothing updated the map.
    try testing.expectEqual(gpu.renderer.ShadowBake.rebake, bake(.{
        .shadows_on = true,
        .were_on = false,
        .map_stale = false,
        .casters_move = false,
    }));
}

test "a still scene under a still sun bakes once and reuses it" {
    try testing.expectEqual(gpu.renderer.ShadowBake.reuse, bake(.{
        .shadows_on = true,
        .were_on = true,
        .map_stale = false,
        .casters_move = false,
    }));
}

test "a moved sun re-records even though nothing else changed" {
    try testing.expectEqual(gpu.renderer.ShadowBake.rebake, bake(.{
        .shadows_on = true,
        .were_on = true,
        .map_stale = true,
        .casters_move = false,
    }));
}

test "animated casters re-record under a sun that has not moved" {
    try testing.expectEqual(gpu.renderer.ShadowBake.rebake, bake(.{
        .shadows_on = true,
        .were_on = true,
        .map_stale = false,
        .casters_move = true,
    }));
}

test "the application sun block names the every-frame bake without parallax" {
    const modes: [scene.max_sun_cascades]scene.SunCascadeBakeMode = .{ .cached, .cached, .every_frame, .cached };
    var engine: lenore.Engine = undefined;
    engine.shadows = .init(.{ 24, 128, 1024 }, scene.max_sun_cascades, modes);
    engine.sunCastersMoved();
    try testing.expect(!engine.shadows.app_casters_moved);
    engine.shadows.sun = .{ .index = 0, .cascades = .{} };
    const sun = &engine.shadows.sun.?;
    try sun.cascades.refit(.{
        .min = .{ -100, -2, -100 },
        .max = .{ 100, 4, 100 },
    }, .{ 1, 1, 0 }, .{ 0, 0, 0 }, .{ .bake = modes, .fine_size = 512, .coarse_size = 512 });
    const lights = [_]gpu.uniforms.Light{.directional(.{ 1, 1, 1 }, 1, .{ -1, -0.5, 0 })};
    const settings: scene.SunShadowSettings = .{ .enabled = true };
    var storage: [scene.max_sun_cascades]gpu.renderer.SunBake = undefined;
    const bakes = engine.shadows.sunBakes(settings, false, sun.cascades.candidate(), &storage);
    try testing.expectEqual(@as(usize, 2), bakes.len);
    try testing.expect(!bakes[0].all_casters);
    try testing.expect(bakes[1].all_casters);
    try testing.expectEqual(@as(u32, 2), bakes[1].pass.cascade);

    // One cached cascade still waits for its first bake.
    const block = engine.shadows.sunBlock(settings, &lights, 42);
    try testing.expectEqual(@as(f32, 1), block.least_filter_texels);
    try testing.expectEqual(@as(u32, 4), block.least_filter_taps);
    try testing.expectEqual(@as(u32, 0), block.temporal_spin);
    try testing.expectEqual(@as(u32, 0), block.revector_texels);
    try testing.expectEqual(@as(u32, 42), block.frame);
    try testing.expectEqual(@as(u32, 2), block.count);
    try testing.expectEqual(bakes[1].layer, block.layers[1]);
    try testing.expectEqual(block.layers[1], block.previous_layers[1]);
    try testing.expectEqual(bakes[1].pass.view_projection, block.view_projections[1]);
    try testing.expectEqual(block.view_projections[1], block.previous_view_projections[1]);
    try testing.expectEqual(@as([4]f32, @splat(0)), block.parallax[1]);
    try testing.expectEqual(@as(f32, 1), block.shares[1]);

    // When the cached queue is empty, the movement latch makes a cached
    // bake due as well as the every-frame bake.
    _ = engine.shadows.sunBakes(settings, false, sun.cascades.candidate(), &storage);
    try testing.expectEqual(@as(usize, 1), engine.shadows.sunBakes(settings, false, sun.cascades.candidate(), &storage).len);

    var changed = settings;
    changed.least_filter_texels = 12;
    changed.least_filter_taps = 0;
    changed.temporal_spin = true;
    changed.revector_texels = 200;
    const filtered = engine.shadows.sunBlock(changed, &lights, (@as(u64, 1) << 32) + 43);
    try testing.expectEqual(@as(f32, 8), filtered.least_filter_texels);
    try testing.expectEqual(@as(u32, 1), filtered.least_filter_taps);
    try testing.expectEqual(@as(u32, 1), filtered.temporal_spin);
    try testing.expectEqual(@as(u32, 128), filtered.revector_texels);
    try testing.expectEqual(@as(u32, 43), filtered.frame);
    try testing.expectEqual(@as(usize, 1), engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage).len);

    changed.bias_clamp_texels = 2;
    const biased = engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage);
    try testing.expectEqual(@as(usize, 2), biased.len);
    const fit = &sun.cascades.cascades[biased[0].pass.cascade].shown.?;
    try testing.expectEqual(changed.biasClampDepth(fit), biased[0].pass.bias_clamp);
    _ = engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage);
    try testing.expectEqual(@as(usize, 1), engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage).len);

    changed.normal_offset_texels = 3;
    try testing.expectEqual(@as(usize, 2), engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage).len);
    _ = engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage);
    try testing.expectEqual(@as(usize, 1), engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage).len);
    engine.sunCastersMoved();
    try testing.expectEqual(@as(usize, 2), engine.shadows.sunBakes(changed, false, sun.cascades.candidate(), &storage).len);
    try testing.expect(!engine.shadows.app_casters_moved);
}

// The render scale's arithmetic, which decides how many pixels every pass
// before the presenting one is charged for.

test "a scale of one leaves the surface untouched" {
    const surface: platform.Extent2D = .{ .width = 2560, .height = 1600 };
    try testing.expectEqual(surface, lenore.engine.scaledExtent(surface, 1.0));
}

test "two thirds of a side is four ninths of the pixels" {
    const scaled = lenore.engine.scaledExtent(.{ .width = 2560, .height = 1600 }, 2.0 / 3.0);
    try testing.expectEqual(@as(u32, 1707), scaled.width);
    try testing.expectEqual(@as(u32, 1067), scaled.height);

    // The ratio survives the rounding to within a thousandth, which is what
    // lets the camera's projection be taken from either extent.
    const surface_ratio = 2560.0 / 1600.0;
    const target_ratio = @as(f64, @floatFromInt(scaled.width)) /
        @as(f64, @floatFromInt(scaled.height));
    try testing.expect(@abs(target_ratio - surface_ratio) < 1.0e-3);
}

test "a side is rounded rather than truncated" {
    // 3 * 0.5 is 1.5, which floors to one and rounds to two.
    try testing.expectEqual(@as(u32, 2), lenore.engine.scaledExtent(.{ .width = 3, .height = 3 }, 0.5).width);
}

test "no side scales away to nothing" {
    const scaled = lenore.engine.scaledExtent(.{ .width = 1, .height = 1 }, 0.01);
    try testing.expectEqual(@as(u32, 1), scaled.width);
    try testing.expectEqual(@as(u32, 1), scaled.height);
}

test "box occlusion is off by default and the look borrows the configured boxes" {
    const defaults: lenore.Look = .{};
    try testing.expectEqual(@as(usize, 0), defaults.box_occlusion.boxes.len);
    const boxes = [_]gpu.uniforms.OccluderBox{.{ .min = .{ 0, 0, 0 }, .max = .{ 1, 1, 1 } }};
    const look: lenore.Look = .{ .box_occlusion = .{ .boxes = &boxes, .radius = 1 } };
    try testing.expectEqual(&boxes[0], &look.box_occlusion.boxes[0]);
    try testing.expectEqual(@as(f32, 1), look.box_occlusion.radius);
}

test "indirect primitives map to sources across empty sources and bounds" {
    var engine: lenore.Engine = undefined;
    var offsets = [_]usize{ 0, 2, 2, 5, 5 };
    engine.indirect.source_offsets = &offsets;
    try testing.expectEqual(@as(?usize, 0), engine.indirectSourceOf(0));
    try testing.expectEqual(@as(?usize, 0), engine.indirectSourceOf(1));
    try testing.expectEqual(@as(?usize, 2), engine.indirectSourceOf(2));
    try testing.expectEqual(@as(?usize, 2), engine.indirectSourceOf(4));
    try testing.expectEqual(@as(?usize, null), engine.indirectSourceOf(5));
    try testing.expectEqual(@as(?usize, null), engine.indirectSourceOf(std.math.maxInt(u32)));
    engine.indirect.source_offsets = &.{};
    try testing.expectEqual(@as(?usize, null), engine.indirectSourceOf(0));
    _ = &lenore.Engine.inspectProbeRays;
    _ = &lenore.Engine.inspectProbeCoefficients;
}

test "staggered sun bakes leave the prior frame's sampled layer alone" {
    const modes: [scene.max_sun_cascades]scene.SunCascadeBakeMode = @splat(.every_frame);
    var engine: lenore.Engine = undefined;
    engine.shadows = .init(.{ 24, 128, 1024 }, scene.max_sun_cascades, modes);
    engine.setSunCascadeBakeIntervals(.{ 1, 1, 2, 2 });
    engine.shadows.sun = .{ .index = 0, .cascades = .{} };
    const sun = &engine.shadows.sun.?;
    const box: res.Aabb = .{ .min = .{ -4000, -40, -4000 }, .max = .{ 4000, 80, 4000 } };
    const settings: scene.SunShadowSettings = .{ .enabled = true };
    var config: scene.SunCascadeSettings = .{
        .bake = modes,
        .bake_intervals = engine.shadows.cascade_bake_intervals,
        .fine_size = 512,
        .coarse_size = 512,
    };
    var storage: [scene.max_sun_cascades]gpu.renderer.SunBake = undefined;
    var layers: [scene.max_sun_cascades]u32 = undefined;
    for (0..9) |frame| {
        config.frame = frame;
        try sun.cascades.refit(box, .{ 1, 1, 0 }, @splat(0), config);
        try sun.cascades.refit(box, .{ 1, 1, 0 }, @splat(0), config);
        const held = if (frame % 2 == 0) @as(usize, 3) else 2;
        const bakes = engine.shadows.sunBakes(settings, false, null, &storage);
        try testing.expectEqual(@as(usize, if (frame == 0) 4 else 3), bakes.len);
        if (frame != 0) {
            for (bakes) |entry| {
                const index = entry.pass.cascade;
                try testing.expect(index != held);
                try testing.expect(entry.layer != layers[index]);
            }
            try testing.expectEqual(layers[held], sun.cascades.cascades[held].shownLayer());
        }
        for (sun.cascades.active(), &layers) |cascade, *layer| layer.* = cascade.shownLayer();
    }
    try testing.expectEqual(@as([4]u64, .{ 9, 9, 5, 5 }), engine.shadows.cascade_bakes);

    const lights = [_]gpu.uniforms.Light{.directional(.{ 1, 1, 1 }, 1, .{ -1, -1, -0.001 })};
    const block = engine.shadows.sunBlock(settings, &lights, config.frame);
    try testing.expect(block.parallax[3][0] != 0);
    try testing.expectEqual(@as(f32, 1), block.shares[3]);

    engine.shadows.dirty = true;
    try testing.expectEqual(@as(usize, 4), engine.shadows.sunBakes(settings, false, null, &storage).len);
    engine.sunCastersMoved();
    try testing.expectEqual(@as(usize, 4), engine.shadows.sunBakes(settings, false, null, &storage).len);
    try testing.expectEqual(@as(usize, 0), engine.shadows.sunBakes(.{}, false, null, &storage).len);
    try testing.expectEqual(@as(usize, 4), engine.shadows.sunBakes(settings, false, null, &storage).len);
}

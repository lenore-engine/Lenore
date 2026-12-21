const std = @import("std");
const gpu = @import("lenore-gpu");
const lenore = @import("lenore");
const res = @import("lenore-resources");

const testing = std.testing;

// The compiler's account of a shader's layout, held against the hand-written
// mirror. Neither side is generated from the other, so this is what makes a
// silent disagreement between them a failed build.
//
// It runs here because this is the only place that can see both sides: the
// interfaces are declared in `lenore-gpu` and the words that honour them are
// authored in `assets/shaders/`. Neither repository alone has the pair.
//
// Only the parts the checks read are named. Slang's reflection carries far more
// than this, and a full model of it would rot against the compiler rather than
// against our shaders.
const Reflection = struct {
    parameters: []const Parameter = &.{},
    entryPoints: []const EntryPoint = &.{},

    const Parameter = struct {
        name: []const u8 = "",
        // Present on an entry point's varying parameters, absent on a binding.
        semanticName: []const u8 = "",
        binding: Binding = .{},
        type: Type = .{},
    };

    // One `[shader(...)]` function. A file emits every one of them into a
    // single module, and a pipeline selects among them by name, so the names
    // and their stages are part of the layout this holds the mirror against.
    const EntryPoint = struct {
        name: []const u8 = "",
        stage: []const u8 = "",
        parameters: []const Parameter = &.{},
        result: ?Parameter = null,
        // A compute entry point's workgroup size, which Slang reports as the
        // three numbers behind `[numthreads]`. Empty on the other stages.
        threadGroupSize: []const u32 = &.{},
    };

    const Binding = struct {
        kind: []const u8 = "",
        // Absent means set zero, which is how Slang writes the default space.
        space: u32 = 0,
        index: u32 = 0,
        offset: u32 = 0,
        size: u32 = 0,
        // The distance between two elements of an array field. Zero on
        // anything that is not one.
        elementStride: u32 = 0,
        // How many consecutive locations a varying parameter occupies. One per
        // field of the struct behind it.
        count: u32 = 0,
    };

    const Type = struct {
        kind: []const u8 = "",
        // A structured buffer's element.
        resultType: ?*const Type = null,
        name: []const u8 = "",
        // How a `resource` is shaped. A structured buffer and a texture are
        // both resources and take different descriptor types.
        baseShape: []const u8 = "",
        array: bool = false,
        combined: bool = false,
        access: []const u8 = "",
        fields: []const Parameter = &.{},
        sizes: []const Size = &.{},
        // A constant buffer's contents are one level down, in the struct it
        // holds, rather than on the parameter itself. An array's element sits
        // here too.
        elementType: ?*const Type = null,
        elementCount: u32 = 0,
        // Present on `scalar` only. A vector, matrix or array names it one
        // level down, through `elementType`.
        scalarType: []const u8 = "",
    };

    const Size = struct {
        kind: []const u8 = "",
        value: u32 = 0,
        alignment: u32 = 0,
    };
};

fn block(parameter: Reflection.Parameter) !*const Reflection.Type {
    return parameter.type.elementType orelse error.NotABlock;
}

// The compiler's own statement of the block's length, rather than the last
// field's end: trailing padding belongs to the block and no field reports it.
fn uniformSize(contents: *const Reflection.Type) !u32 {
    for (contents.sizes) |size| {
        if (std.mem.eql(u8, size.kind, "uniform")) return size.value;
    }
    return error.NoUniformSize;
}

fn parse(arena: std.mem.Allocator, json: []const u8) !Reflection {
    return std.json.parseFromSliceLeaky(Reflection, arena, json, .{
        .ignore_unknown_fields = true,
    });
}

fn find(parameters: []const Reflection.Parameter, name: []const u8) ?Reflection.Parameter {
    for (parameters) |parameter| {
        if (std.mem.eql(u8, parameter.name, name)) return parameter;
    }
    return null;
}

fn reflectionFor(name: []const u8) []const u8 {
    for (lenore.shaders.all) |module| {
        if (std.mem.eql(u8, module.name, name)) return module.reflection;
    }
    unreachable;
}

// The name a variant's vertex stage is created with, resolved the way the
// renderer resolves it. A literal would agree with the table by being copied
// from it, which is the one way this cannot be wrong.
fn sceneVertexName(streams: res.VertexStreams) [*:0]const u8 {
    const index = gpu.renderer.sceneVariantIndex(gpu.renderer.sceneVariantFor(streams));
    return lenore.shaders.scene.vertex_entry[index];
}

// What a reflected type is made of, past however many vectors, matrices and
// arrays wrap it.
fn scalarTypeOf(reflected: *const Reflection.Type) ![]const u8 {
    var current = reflected;
    while (current.scalarType.len == 0) {
        current = current.elementType orelse return error.NotAScalarType;
    }
    return current.scalarType;
}

// The same, for the mirror's field. An enum answers for its tag, which is what
// the shader reads it as.
//
// Null where the field bottoms out in a struct rather than a number. Those are
// checked by mirroring the struct itself, which is a whole field list rather
// than one name.
fn mirroredScalarName(comptime T: type) !?[]const u8 {
    return switch (@typeInfo(T)) {
        .float => |float| switch (float.bits) {
            32 => "float32",
            else => error.UnmirroredScalar,
        },
        .int => |int| switch (int.bits) {
            32 => if (int.signedness == .unsigned) "uint32" else "int32",
            else => error.UnmirroredScalar,
        },
        .@"enum" => |tag| mirroredScalarName(tag.tag_type),
        .array => |array| mirroredScalarName(array.child),
        .vector => |vector| mirroredScalarName(vector.child),
        .@"struct" => null,
        else => error.UnmirroredScalar,
    };
}

// A hand-written mirror against the compiler's account of the type it mirrors.
//
// The mirror's own fields are the list, so nothing restates them. They are
// matched by name: renaming one on either side fails as a missing field, where
// matching by position would shift every offset after it and still pass.
//
// Length as well as position, because a field narrower than the shader's sits at
// the right offset and the alignment that follows absorbs the difference, so the
// total does not move either and the shader reads the missing lanes out of
// padding. And the total and the field count, because a field the mirror does
// not have would otherwise sit inside the same bytes unnoticed.
fn expectMirrors(comptime T: type, contents: *const Reflection.Type) !void {
    inline for (@typeInfo(T).@"struct".field_names) |mirrored_name| {
        const field = find(contents.fields, mirrored_name) orelse return error.MissingField;
        try expectField(T, mirrored_name, field);
    }
    try testing.expectEqual(@as(u32, @intCast(@sizeOf(T))), try uniformSize(contents));
    try testing.expectEqual(@typeInfo(T).@"struct".field_names.len, contents.fields.len);
}

// A mirror the shader declares only part of, and the fields it may not omit.
//
// For a block whose range carries more than one shader reads. Vulkan
// specification, Shader Resource Interface, Push Constant Interface: each
// statically used member lies entirely within the range, which a block shorter
// than the range satisfies. So the check runs from the shader's side: every
// field it declares is a field of the mirror, at the mirror's offset and with
// its length and scalar, and the block ends inside the mirror. The mirror's
// remaining fields are bytes this shader never names.
fn expectMirrorsPart(
    comptime T: type,
    contents: *const Reflection.Type,
    comptime required: []const []const u8,
) !void {
    for (contents.fields) |field| {
        const mirrored = inline for (@typeInfo(T).@"struct".field_names) |candidate_name| {
            if (std.mem.eql(u8, candidate_name, field.name)) {
                try expectField(T, candidate_name, field);
                break true;
            }
        } else false;
        if (!mirrored) return error.UnmirroredField;
    }
    inline for (required) |name| {
        if (find(contents.fields, name) == null) return error.MissingField;
    }
    try testing.expect(try uniformSize(contents) <= @sizeOf(T));
}

fn expectField(comptime T: type, comptime name: []const u8, field: Reflection.Parameter) !void {
    try testing.expectEqual(@as(u32, @intCast(@offsetOf(T, name))), field.binding.offset);
    try testing.expectEqual(@as(u32, @intCast(@sizeOf(@FieldType(T, name)))), field.binding.size);

    // What it is made of, not only how much room it takes. A float where the
    // mirror has an integer occupies the same four bytes at the same offset and
    // reads the same word as a different number, which is how the reference's
    // float type tag went unnoticed.
    if (try mirroredScalarName(@FieldType(T, name))) |named| {
        try testing.expectEqualStrings(named, try scalarTypeOf(&field.type));
    }
}

// One block, three mirrors. The scene transforms vertices by the matrix and the
// background reconstructs its ray from the basis, out of the same buffer at the
// same binding, so a field that moves on one side alone puts the two shaders on
// different offsets into one allocation.
test "the camera block is what the shaders read, field by field" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    for ([_][]const u8{ "scene", "sky" }) |module| {
        const parsed = try parse(arena.allocator(), reflectionFor(module));
        const camera = find(parsed.parameters, "camera") orelse return error.MissingCameraBlock;
        try expectMirrors(gpu.uniforms.Camera, try block(camera));
    }
}

// What makes the background and the reflections one picture: both sample the
// same prefiltered cube, so there is no second image and no scale to hold in
// step between them. Pointing the sky at the lambertian map beside it is a
// plausible sky of the wrong convolution, and nothing at run time reports it.
test "the background samples the cube the surfaces reflect" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("sky"));
    const ggx = find(parsed.parameters, "ggx_environment") orelse
        return error.MissingGgxEnvironment;

    // The slot comes from the environment's own list, which is where the scene
    // set's layout is built from as well.
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), ggx.binding.space);
    try testing.expectEqual(gpu.environment.bindings[1].slot, ggx.binding.index);
    try testing.expectEqual(gpu.environment.bindings[1].kind, try descriptorTypeOf(ggx));
    try testing.expectEqualStrings("textureCube", ggx.type.baseShape);

    // The camera and the lights out of the frame set, at the slots the frame
    // set writes them to, and nothing else from anywhere. Both halves matter: a
    // background reading a block out of some other set is a pipeline the main
    // pass cannot serve from the bindings it already has in place, and at a
    // material set's slot zero it would read an image where it expects a
    // buffer.
    const camera = find(parsed.parameters, "camera") orelse return error.MissingCameraBlock;
    try testing.expectEqual(@as(u32, gpu.renderer.frame_set_index), camera.binding.space);
    try testing.expectEqual(gpu.frame_set.bindings[0].slot, camera.binding.index);
    const lights = find(parsed.parameters, "lights") orelse return error.MissingLightsBlock;
    try testing.expectEqual(@as(u32, gpu.renderer.frame_set_index), lights.binding.space);
    try testing.expectEqual(gpu.frame_set.bindings[2].slot, lights.binding.index);

    // The cloud pass's result, which the scene set holds beside the cube.
    const layer = find(parsed.parameters, "cloud_layer") orelse return error.MissingCloudLayer;
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), layer.binding.space);
    try testing.expectEqual(gpu.clouds.scene_bindings[0].slot, layer.binding.index);
    try testing.expectEqual(gpu.clouds.scene_bindings[0].kind, try descriptorTypeOf(layer));
    try testing.expectEqualStrings("texture2D", layer.type.baseShape);
    for (gpu.cloud_map.high_bindings) |binding| {
        const high = find(parsed.parameters, binding.name) orelse return error.MissingHighCloudTexture;
        try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), high.binding.space);
        try testing.expectEqual(binding.slot, high.binding.index);
        try testing.expectEqual(binding.kind, try descriptorTypeOf(high));
        try testing.expectEqualStrings("texture2D", high.type.baseShape);
    }
    try testing.expectEqual(@as(usize, 10), parsed.parameters.len);
}

// The surfaces and the background read one block from one include, which is
// what keeps them together; held for both all the same, since the include is
// one text only for as long as neither module declares the block itself.
test "the lights block is what the shaders read, field by field" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    for ([_][]const u8{ "scene", "sky", "cloud_march", "probe_light" }) |module| {
        const parsed = try parse(arena.allocator(), reflectionFor(module));
        const lights = find(parsed.parameters, "lights") orelse return error.MissingLightsBlock;
        const contents = try block(lights);
        try expectMirrors(gpu.uniforms.Lights, contents);
        const local = find(contents.fields, "local_shadow") orelse return error.MissingLocalShadow;
        try expectMirrors(gpu.uniforms.LocalShadow, &local.type);
        const debug = find(contents.fields, "debug") orelse return error.MissingDebug;
        try testing.expectEqualStrings("vector", debug.type.kind);
        try testing.expectEqual(@as(u32, 4), debug.type.elementCount);
        try testing.expectEqualStrings("uint32", try scalarTypeOf(&debug.type));
        // The shader reads the float bits from the third lane of debug.
        try testing.expectEqual(2 * @sizeOf(u32), @offsetOf(gpu.uniforms.Debug, "screen_shadow_strength"));
        const ambient = find(contents.fields, "ambient") orelse return error.MissingAmbient;
        try expectMirrors(gpu.uniforms.Ambient, &ambient.type);
        const stars = find(contents.fields, "stars") orelse return error.MissingStars;
        try expectMirrors(gpu.uniforms.Stars, &stars.type);
        const moon = find(contents.fields, "moon") orelse return error.MissingMoon;
        try expectMirrors(gpu.uniforms.Moon, &moon.type);
        const high = find(contents.fields, "high_clouds") orelse return error.MissingHighClouds;
        try expectMirrors(gpu.uniforms.HighClouds, &high.type);
        const occlusion = find(contents.fields, "box_occlusion") orelse return error.MissingBoxOcclusion;
        try expectMirrors(gpu.uniforms.BoxOcclusionParams, &occlusion.type);
        const boxes = find(contents.fields, "occluders") orelse return error.MissingOccluders;
        try testing.expectEqual(gpu.uniforms.max_occluders, boxes.type.elementCount);
        try testing.expectEqual(@sizeOf(gpu.uniforms.OccluderBox), boxes.binding.elementStride);
        try expectMirrors(gpu.uniforms.OccluderBox, boxes.type.elementType orelse return error.MissingOccluderType);
    }
}

test "the scene and application sun lookup match the host block and map bindings" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const cases = .{
        .{ reflectionFor("scene"), @as(u32, 4), @as(u32, gpu.renderer.shadow_set_index) },
        .{ @embedFile("sun_shadow_app_reflection"), @as(u32, 1), @as(u32, 1) },
    };
    const maps = .{
        .{ "sun_shadow_map", 0 },
        .{ "sun_depths", 3 },
        .{ "sun_coarse_map", 4 },
        .{ "sun_coarse_depths", 5 },
        .{ "sun_bounds", 6 },
        .{ "sun_coarse_bounds", 7 },
    };
    inline for (cases) |case| {
        const parsed = try parse(arena.allocator(), case[0]);
        const sun = find(parsed.parameters, "sun_shadow") orelse return error.MissingSunShadowBlock;
        try testing.expectEqual(@as(u32, 0), sun.binding.space);
        try testing.expectEqual(case[1], sun.binding.index);
        try testing.expectEqual(gpu.vk.DescriptorType.uniform_buffer, try descriptorTypeOf(sun));
        const contents = try block(sun);
        try expectMirrors(gpu.uniforms.SunShadow, contents);
        try testing.expectEqual(@as(u32, 736), try uniformSize(contents));
        inline for (maps) |map| {
            const parameter = find(parsed.parameters, map[0]) orelse return error.MissingSunShadowMap;
            const binding = gpu.shadow.bindings[map[1]];
            try testing.expectEqual(case[2], parameter.binding.space);
            try testing.expectEqual(binding.slot, parameter.binding.index);
            try testing.expectEqual(binding.kind, try descriptorTypeOf(parameter));
        }
        if (case[2] == 1) {
            const frame = find(parsed.parameters, "frame") orelse return error.MissingFrameBlock;
            try testing.expectEqual(@as(u32, 0), frame.binding.space);
            try testing.expectEqual(@as(u32, 0), frame.binding.index);
            try testing.expectEqual(gpu.vk.DescriptorType.uniform_buffer, try descriptorTypeOf(frame));
            const frame_block = try block(frame);
            const temporal = find(frame_block.fields, "temporal") orelse return error.MissingTemporalBlock;
            try testing.expectEqual(@as(u32, 0), temporal.binding.offset);
            try expectMirrors(gpu.uniforms.TemporalFrame, &temporal.type);
            const toward = find(frame_block.fields, "toward") orelse return error.MissingSunDirection;
            try testing.expectEqual(@as(u32, @sizeOf(gpu.uniforms.TemporalFrame)), toward.binding.offset);
            try testing.expectEqual(@as(u32, @sizeOf([4]f32)), toward.binding.size);
            try testing.expectEqual(toward.binding.offset + toward.binding.size, try uniformSize(frame_block));

            const caster = find(parsed.parameters, "sun_caster") orelse return error.MissingSunCasterPush;
            try testing.expectEqualStrings("pushConstantBuffer", caster.binding.kind);
            const CasterPush = extern struct { view_projection: gpu.Mat4 };
            try expectMirrors(CasterPush, try block(caster));
            try testing.expectEqual(@as(u32, @sizeOf(CasterPush)), try uniformSize(try block(caster)));
        }
    }
}

// The bake reads the instance ring the main pass reads, at the same slot in the
// same set, and steps through it at the same stride. A mirror shortened to the
// model matrix alone reads every instance after the first from the wrong offset,
// and the first one still looks right.
test "the bake reads the frame rings the main pass writes" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("shadow"));

    const instances = find(parsed.parameters, "instances") orelse return error.MissingInstances;
    try testing.expectEqual(@as(u32, gpu.renderer.frame_set_index), instances.binding.space);
    const element = instances.type.resultType orelse return error.NotAStructuredBuffer;
    try expectMirrors(gpu.frame_set.Instance, element);

    const joints = find(parsed.parameters, "joints") orelse return error.MissingJoints;
    try testing.expectEqual(@as(u32, gpu.renderer.frame_set_index), joints.binding.space);

    // Every slot it reads out of set zero is one the frame set declares. The
    // bake binds that set with the same dynamic offsets the main pass does, so a
    // slot the table does not carry would take another ring's offset.
    for ([_]Reflection.Parameter{ instances, joints }) |parameter| {
        _ = for (gpu.frame_set.bindings) |binding| {
            if (binding.slot == parameter.binding.index) break binding;
        } else return error.BindingNotDeclared;
    }

    // The base colour it tests a cutout against comes from the material's own
    // texture set, at the slot that set puts the base colour in.
    const base_colour = find(parsed.parameters, "base_colour") orelse
        return error.MissingBaseColourTexture;
    try testing.expectEqual(@as(u32, gpu.renderer.material_set_index), base_colour.binding.space);
    try testing.expectEqual(
        @as(u32, gpu.renderer.material_bindings[0].slot),
        base_colour.binding.index,
    );

    // Nothing out of the scene set. That set is named by the bake's pipeline
    // layout only so the material set keeps its index, and a binding declared
    // out of it would be read from a set nothing binds.
    for (parsed.parameters) |parameter| {
        if (std.mem.eql(u8, parameter.binding.kind, "pushConstantBuffer")) continue;
        try testing.expect(parameter.binding.space != gpu.renderer.scene_set_index);
        // And nothing out of the map's own set, which is the whole point of it
        // being separate: the bake must not have the image it writes bound.
        try testing.expect(parameter.binding.space != gpu.renderer.shadow_set_index);
    }
}

// The matrix and the cutoff are pushed, and the renderer writes them at the
// offsets the host mirror gives. The mask is checked inside as well: its two
// floats are the same size, so swapped they would pass a check of the outer
// block alone.
test "the bake's matrix and cutoff are pushed, field by field" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("shadow"));
    const bake = find(parsed.parameters, "bake") orelse return error.MissingBakePushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", bake.binding.kind);
    const contents = try block(bake);
    try expectMirrors(gpu.shadow.PushConstants, contents);
    try testing.expectEqual(
        @as(u32, @sizeOf(gpu.shadow.PushConstants)),
        try uniformSize(contents),
    );
    const mask = find(contents.fields, "mask") orelse return error.MissingField;
    try expectMirrors(gpu.shadow.Mask, &mask.type);
}

test "the post push constants are what the fullscreen shader reads" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("fullscreen"));
    const post = find(parsed.parameters, "post") orelse return error.MissingPostPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", post.binding.kind);
    // The engine's own words, which the shader it ships reads. The rest of
    // the range is a supplied shader's, but for the overlay composite's block,
    // which lies where an application's bytes start.
    const contents = try block(post);
    var own: std.ArrayList(Reflection.Parameter) = .empty;
    for (contents.fields) |field| {
        if (!std.mem.eql(u8, field.name, "overlay")) {
            try own.append(arena.allocator(), field);
            continue;
        }
        try testing.expectEqual(@as(u32, gpu.post.application_offset), field.binding.offset);
        try testing.expectEqual(@as(u32, @sizeOf(gpu.overlay_glow.Block)), field.binding.size);
    }
    var engine_part = contents.*;
    engine_part.fields = own.items;
    try expectMirrorsPart(gpu.post.PushConstants, &engine_part, &.{ "exposure", "bloom", "tone" });

    var push_count: usize = 0;
    for (parsed.parameters) |parameter| {
        if (std.mem.eql(u8, parameter.binding.kind, "pushConstantBuffer")) push_count += 1;
    }
    try testing.expectEqual(@as(usize, 1), push_count);
}

test "the bloom chain's push block is what its shader reads, field by field" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("bloom"));
    const push = find(parsed.parameters, "bloom") orelse return error.MissingBloomPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.bloom.PushConstants, try block(push));

    // The compiler's own length, which is what the pipeline layout's range has
    // to cover: a mirror shorter than the block leaves the fields past it
    // unwritten, and the shader reads whatever the command buffer held there.
    try testing.expectEqual(
        @as(u32, @sizeOf(gpu.bloom.PushConstants)),
        try uniformSize(try block(push)),
    );
    try testing.expectEqual(
        @as(u32, @sizeOf(gpu.bloom.PushConstants)),
        gpu.bloom.push_constant_range.size,
    );
}

test "the bloom chain declares one source, in the space and slot the host binds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("bloom"));
    const source = find(parsed.parameters, "source") orelse return error.MissingBloomSource;

    // The space as well as the slot, and both out of the host's own table. A
    // check that only finds a parameter named `source` passes while it sits in
    // a set nothing binds.
    try testing.expectEqual(@as(u32, 0), source.binding.space);
    try testing.expectEqual(@as(u32, gpu.bloom.bindings[0].slot), source.binding.index);

    // Nothing else out of any set. The chain's whole interface is one source
    // and one push block, which is what lets one pipeline layout serve both
    // directions and one set be rebound per step.
    for (parsed.parameters) |parameter| {
        if (std.mem.eql(u8, parameter.binding.kind, "pushConstantBuffer")) continue;
        try testing.expectEqualStrings("source", parameter.name);
    }
}

test "the post pass reads the chain out of its own set, beside the target" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("fullscreen"));

    const scene = find(parsed.parameters, "scene") orelse return error.MissingSceneTexture;
    try testing.expectEqual(@as(u32, 0), scene.binding.space);
    try testing.expectEqual(@as(u32, gpu.post.bindings[0].slot), scene.binding.index);

    const chain = find(parsed.parameters, "bloom_chain") orelse return error.MissingBloomChain;
    try testing.expectEqual(@as(u32, 0), chain.binding.space);
    try testing.expectEqual(@as(u32, gpu.post.bindings[1].slot), chain.binding.index);
}

test "the post pass has one composite that reads the chain and one that cannot" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    // Both fragment entry points exist and are fragment stages. Which of them
    // samples the chain is not visible here: the reflection reports the module's
    // parameters, not each entry point's use of them. What this holds is that
    // the pair the host selects between is really a pair.
    const parsed = try parse(arena.allocator(), reflectionFor("fullscreen"));
    const plain = entryPoint(parsed, std.mem.span(lenore.shaders.post.fragment_entry)) orelse
        return error.EntryPointMissing;
    const composite = entryPoint(parsed, std.mem.span(lenore.shaders.post.bloom_fragment_entry)) orelse
        return error.EntryPointMissing;

    try testing.expectEqualStrings("fragment", plain.stage);
    try testing.expectEqualStrings("fragment", composite.stage);
    try testing.expect(!std.mem.eql(u8, plain.name, composite.name));
}

test "a light is the element the shader's array steps through" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));
    const lights = find(parsed.parameters, "lights") orelse return error.MissingLightsBlock;
    const array = find((try block(lights)).fields, "lights") orelse return error.MissingLightArray;

    // The stride is what the block's own length cannot catch: a record shorter
    // than the shader's element still fits inside the block, and every light
    // after the first is then read from the wrong offset.
    try testing.expectEqual(
        @as(u32, @intCast(@sizeOf(gpu.uniforms.Light))),
        array.binding.elementStride,
    );
    try testing.expectEqual(@as(u32, gpu.uniforms.max_lights), array.type.elementCount);

    const element = array.type.elementType orelse return error.NotAnArray;
    try expectMirrors(gpu.uniforms.Light, element);
}

test "the descriptor sets are split by how often they are written" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));

    // Three sets, one per rewrite frequency. The spaces are taken from the
    // renderer's own constants rather than repeated as literals, because those
    // constants are what the pipeline layout and the two binds are built from:
    // a literal here would agree with the shader while the Vulkan side moved.
    const camera = find(parsed.parameters, "camera") orelse return error.MissingCameraBlock;
    const instances = find(parsed.parameters, "instances") orelse return error.MissingInstances;
    const materials = find(parsed.parameters, "materials") orelse return error.MissingMaterialBuffer;
    const lightmap = find(parsed.parameters, "lightmap") orelse return error.MissingLightmap;
    const lightmap_direction = find(parsed.parameters, "lightmap_direction") orelse
        return error.MissingLightmapDirection;
    const base_colour = find(parsed.parameters, "base_colour") orelse return error.MissingBaseColourTexture;
    const metallic_roughness = find(parsed.parameters, "metallic_roughness") orelse
        return error.MissingMetallicRoughnessTexture;
    const normal_texture = find(parsed.parameters, "normal_texture") orelse
        return error.MissingNormalTexture;
    const emissive_texture = find(parsed.parameters, "emissive_texture") orelse
        return error.MissingEmissiveTexture;
    const occlusion_texture = find(parsed.parameters, "occlusion_texture") orelse
        return error.MissingOcclusionTexture;

    try testing.expectEqual(@as(u32, gpu.renderer.frame_set_index), camera.binding.space);
    try testing.expectEqual(@as(u32, 0), camera.binding.index);
    try testing.expectEqual(@as(u32, gpu.renderer.frame_set_index), instances.binding.space);
    try testing.expectEqual(@as(u32, 1), instances.binding.index);
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), materials.binding.space);
    try testing.expectEqual(@as(u32, gpu.materials.bindings[0].slot), materials.binding.index);
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), lightmap.binding.space);
    try testing.expectEqual(@as(u32, gpu.lightmap.bindings[0].slot), lightmap.binding.index);
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), lightmap_direction.binding.space);
    try testing.expectEqual(
        @as(u32, gpu.lightmap.bindings[1].slot),
        lightmap_direction.binding.index,
    );
    try testing.expectEqual(@as(u32, gpu.renderer.material_set_index), base_colour.binding.space);
    try testing.expectEqual(@as(u32, gpu.renderer.material_bindings[0].slot), base_colour.binding.index);
    try testing.expectEqual(@as(u32, gpu.renderer.material_set_index), metallic_roughness.binding.space);
    try testing.expectEqual(
        @as(u32, gpu.renderer.material_bindings[1].slot),
        metallic_roughness.binding.index,
    );
    try testing.expectEqual(@as(u32, gpu.renderer.material_set_index), normal_texture.binding.space);
    try testing.expectEqual(
        @as(u32, gpu.renderer.material_bindings[2].slot),
        normal_texture.binding.index,
    );
    try testing.expectEqual(@as(u32, gpu.renderer.material_set_index), emissive_texture.binding.space);
    try testing.expectEqual(
        @as(u32, gpu.renderer.material_bindings[3].slot),
        emissive_texture.binding.index,
    );
    try testing.expectEqual(@as(u32, gpu.renderer.material_set_index), occlusion_texture.binding.space);
    try testing.expectEqual(
        @as(u32, gpu.renderer.material_bindings[4].slot),
        occlusion_texture.binding.index,
    );

    // The descriptor type the shader asks for has to be the one the set layout
    // declares. A storage buffer bound as a uniform one is a validation error at
    // draw time and nothing sooner.
    try testing.expectEqual(gpu.materials.bindings[0].kind, try descriptorTypeOf(materials));
    try testing.expectEqual(gpu.lightmap.bindings[0].kind, try descriptorTypeOf(lightmap));
    try testing.expectEqual(
        gpu.lightmap.bindings[1].kind,
        try descriptorTypeOf(lightmap_direction),
    );
    try testing.expectEqual(gpu.renderer.material_bindings[0].kind, try descriptorTypeOf(base_colour));
    try testing.expectEqual(
        gpu.renderer.material_bindings[1].kind,
        try descriptorTypeOf(metallic_roughness),
    );
    try testing.expectEqual(
        gpu.renderer.material_bindings[2].kind,
        try descriptorTypeOf(normal_texture),
    );
    try testing.expectEqual(
        gpu.renderer.material_bindings[3].kind,
        try descriptorTypeOf(emissive_texture),
    );
    try testing.expectEqual(
        gpu.renderer.material_bindings[4].kind,
        try descriptorTypeOf(occlusion_texture),
    );

    var material_binding_count: usize = 0;
    var scene_binding_count: usize = 0;
    for (parsed.parameters) |parameter| {
        if (parameter.binding.space == gpu.renderer.material_set_index) material_binding_count += 1;
        if (parameter.binding.space == gpu.renderer.scene_set_index) scene_binding_count += 1;
    }
    // The map's own set, which exists so that it is never a bound texture while
    // it is the attachment being written. A slot moved back into any of the
    // three sets above passes every other check in this file and is caught here.
    const sun_shadow_map = find(parsed.parameters, "sun_shadow_map") orelse
        return error.MissingSunShadowMap;
    try testing.expectEqual(@as(u32, gpu.renderer.shadow_set_index), sun_shadow_map.binding.space);
    try testing.expectEqual(
        @as(u32, gpu.shadow.bindings[0].slot),
        sun_shadow_map.binding.index,
    );
    try testing.expectEqual(gpu.shadow.bindings[0].kind, try descriptorTypeOf(sun_shadow_map));

    var shadow_binding_count: usize = 0;
    for (parsed.parameters) |parameter| {
        if (parameter.binding.space == gpu.renderer.shadow_set_index) shadow_binding_count += 1;
    }
    try testing.expectEqual(gpu.shadow.bindings.len, shadow_binding_count);

    try testing.expectEqual(gpu.renderer.material_bindings.len, material_binding_count);
    // The scene set is assembled from the passes' binding lists. A slot
    // added to one of them and not declared in the shader leaves a descriptor
    // the layout reserves and nothing reads; the reverse is a read of a
    // descriptor that was never written. The cloud pass's result and high
    // map are read only by the background.
    try testing.expectEqual(gpu.renderer.scene_bindings.len - gpu.clouds.scene_bindings.len - gpu.cloud_map.high_bindings.len - gpu.star_field.bindings.len - gpu.renderer.moon_bindings.len, scene_binding_count);
    try testing.expect(find(parsed.parameters, gpu.clouds.scene_bindings[0].name) == null);
    try testing.expect(find(parsed.parameters, gpu.cloud_map.high_bindings[0].name) == null);
}

// The environment's three descriptors, checked against the same binding list the
// set layout is built from. The shape matters as much as the slot: a cubemap
// declared as a 2D sampler takes the same descriptor type and the same slot, and
// differs only here and at the device.
test "the environment is three descriptors of the shapes the maps have" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));

    const lambertian = find(parsed.parameters, "lambertian_environment") orelse
        return error.MissingLambertianEnvironment;
    const ggx = find(parsed.parameters, "ggx_environment") orelse
        return error.MissingGgxEnvironment;
    const lut = find(parsed.parameters, "ggx_lut") orelse return error.MissingGgxLut;

    // Slots 1, 2 and 3 of the scene set, continuing after the material array.
    // The indices come from the environment's own list rather than as literals.
    const expected = [_]gpu.descriptors.Binding{
        gpu.environment.bindings[0],
        gpu.environment.bindings[1],
        gpu.environment.bindings[2],
    };
    for ([_]Reflection.Parameter{ lambertian, ggx, lut }, expected) |parameter, binding| {
        try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
        try testing.expectEqual(binding.kind, try descriptorTypeOf(parameter));
    }

    // Both environment maps are cubes and the lookup table is not. Sampling a
    // 2D image through a cube declaration reads a direction as a coordinate
    // pair, which returns plausible values from the wrong place.
    try testing.expectEqualStrings("textureCube", lambertian.type.baseShape);
    try testing.expectEqualStrings("textureCube", ggx.type.baseShape);
    try testing.expectEqualStrings("texture2D", lut.type.baseShape);
}

// The GGX chain's depth is a property of the file that was loaded, and the
// shader turns roughness into a level with it. Carrying it as a constant beside
// the shader is the same class of drift as `min_roughness`, except that a wrong
// value here returns a correctly filtered sample of the wrong roughness, which
// reads as the wrong material. The query is what removes the constant, so its
// presence in the emitted words is the thing worth pinning.
test "the prefiltered level count is queried from the descriptor" {
    const words = lenore.shaders.scene.spirv;
    var queries: usize = 0;
    var index: usize = 5;
    while (index < words.len) {
        const opcode: u16 = @truncate(words[index]);
        const length: u16 = @intCast(words[index] >> 16);
        if (length == 0) break;
        // SPIR-V specification, 3.49.10: OpImageQueryLevels is opcode 106.
        if (opcode == 106) queries += 1;
        index += length;
    }
    // One per shaded fragment entry point. The two depth-only MASK entries do
    // not reach image-based lighting and must not acquire this query.
    try testing.expectEqual(@as(usize, 2), queries);
}

test "scene blend specialization is a boolean defaulting to false at id zero" {
    const words = lenore.shaders.scene.spirv;
    var constant: ?u32 = null;
    var index: usize = 5;
    while (index < words.len) : (index += words[index] >> 16) {
        // OpDecorate, SpecId: the host specializes the numeric ID, not the name.
        if ((words[index] & 0xffff) == 71 and words[index] >> 16 == 4 and
            words[index + 2] == 1 and words[index + 3] == 0)
        {
            try testing.expect(constant == null);
            constant = words[index + 1];
        }
    }
    const id = constant orelse return error.MissingBlendSpecialization;
    index = 5;
    while (index < words.len) : (index += words[index] >> 16) {
        // OpSpecConstantFalse retains the default for pipelines with no override.
        if ((words[index] & 0xffff) == 49 and words[index + 2] == id) return;
    }
    return error.BlendSpecializationNotFalse;
}

test "the material record strides at the size the host packs" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));
    const materials = find(parsed.parameters, "materials") orelse return error.MissingMaterialBuffer;

    // A structured buffer is stepped through by its element's own length, so a
    // record shorter than the host's reads every material after the first from
    // the wrong offset and leaves the first one looking correct. `expectMirrors`
    // holds that length, every field offset and the field count at once, which
    // is what keeps the unread `tex` tail from being dropped as dead weight.
    const element = materials.type.resultType orelse return error.MissingElementType;
    try expectMirrors(gpu.materials.MaterialData, element);
}

test "every entry point a module declares is in the module's words" {
    // Read out of the emitted SPIR-V and not out of the reflection JSON. The
    // JSON reports the source name whatever the module was given, so it cannot
    // see a rename: a module with one entry point has it emitted as `main`
    // unless slangc is passed -fvk-use-entrypoint-name, and the JSON says
    // `morphMain` either way. That difference reaches nothing until pipeline
    // creation, which fails with the name not found. Measured on 2026-08-08,
    // after it did.
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    for (lenore.shaders.all) |module| {
        var emitted: std.ArrayList([]const u8) = .empty;
        try entryPointNames(module.spirv, &emitted, arena.allocator());

        for (module.entry_points) |declared| {
            const name = std.mem.span(declared.name);
            const found = for (emitted.items) |present| {
                if (std.mem.eql(u8, present, name)) break true;
            } else false;
            if (!found) return error.EntryPointNotInModule;
        }

        // Both directions. An entry point the module carries and the table does
        // not name is one no pipeline can select, which is a shader written and
        // never reached.
        try testing.expectEqual(module.entry_points.len, emitted.items.len);
    }
}

test "shaded scene fragments test depth before running lighting" {
    const spirv = lenore.shaders.scene.spirv;
    for ([_][]const u8{ "fragmentMain", "colourFragmentMain" }) |name| {
        const id = try entryPointId(spirv, name, testing.allocator) orelse
            return error.EntryPointMissing;
        try testing.expect(hasExecutionMode(spirv, id, execution_mode_early_fragment_tests));
    }

    // MASK coverage itself must run before depth is written, so its motion
    // entries deliberately do not request early fragment tests.
    for ([_][]const u8{ "maskFragmentMain", "colourMaskFragmentMain" }) |name| {
        const id = try entryPointId(spirv, name, testing.allocator) orelse
            return error.EntryPointMissing;
        try testing.expect(!hasExecutionMode(spirv, id, execution_mode_early_fragment_tests));
    }
}

test "every entry point the compiler reports is at the stage the host expects" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    for (lenore.shaders.all) |module| {
        const parsed = try parse(arena.allocator(), reflectionFor(module.name));
        for (module.entry_points) |declared| {
            const found = entryPoint(parsed, std.mem.span(declared.name)) orelse
                return error.EntryPointMissing;
            try testing.expectEqualStrings(@tagName(declared.stage), found.stage);
        }
    }
}

// SPIR-V specification, 3.42.4 Mode-Setting Instructions: OpEntryPoint is
// opcode 15, and its operands are the execution model, the function id, then
// the name as a literal string. A literal string is four characters per word
// and NUL-terminated, so the name ends at the first zero byte.
const op_entry_point: u32 = 15;
const op_execution_mode: u32 = 16;
const execution_mode_early_fragment_tests: u32 = 9;

fn entryPointId(
    spirv: []const u32,
    wanted: []const u8,
    allocator: std.mem.Allocator,
) !?u32 {
    var index: usize = 5;
    while (index < spirv.len) : (index += spirv[index] >> 16) {
        const length = spirv[index] >> 16;
        if ((spirv[index] & 0xFFFF) != op_entry_point) continue;

        const literal = spirv[index + 3 .. index + length];
        const bytes = try allocator.alloc(u8, literal.len * @sizeOf(u32));
        defer allocator.free(bytes);
        for (literal, 0..) |word, position|
            std.mem.writeInt(u32, bytes[position * 4 ..][0..4], word, .little);
        const name = bytes[0 .. std.mem.indexOfScalar(u8, bytes, 0) orelse bytes.len];
        if (std.mem.eql(u8, name, wanted)) return spirv[index + 2];
    }
    return null;
}

fn hasExecutionMode(spirv: []const u32, entry: u32, mode: u32) bool {
    var index: usize = 5;
    while (index < spirv.len) : (index += spirv[index] >> 16) {
        if ((spirv[index] & 0xFFFF) != op_execution_mode) continue;
        if (spirv[index + 1] == entry and spirv[index + 2] == mode) return true;
    }
    return false;
}

fn entryPointNames(
    spirv: []const u32,
    out: *std.ArrayList([]const u8),
    allocator: std.mem.Allocator,
) !void {
    var index: usize = 5;
    while (index < spirv.len) : (index += spirv[index] >> 16) {
        const length = spirv[index] >> 16;
        if ((spirv[index] & 0xFFFF) != op_entry_point) continue;

        const literal = spirv[index + 3 .. index + length];
        const bytes = try allocator.alloc(u8, literal.len * @sizeOf(u32));
        for (literal, 0..) |word, position|
            std.mem.writeInt(u32, bytes[position * 4 ..][0..4], word, .little);
        try out.append(allocator, bytes[0 .. std.mem.indexOfScalar(u8, bytes, 0) orelse bytes.len]);
    }
}

// SPIR-V decoration values, read out of a compiled probe beside its
// disassembly rather than quoted: `OpDecorate` is opcode 71, its first operand
// is the target and its second the decoration, `Location` is 30 and `Flat` is
// 14. Recheck by compiling any shader to both `spirv` and `spirv-asm` and
// matching a `Flat` line against the words at the same position.
const op_decorate: u32 = 71;
const decoration_location: u32 = 30;
const decoration_flat: u32 = 14;

// Every target the module decorates with `Flat`, and the location each of them
// was given. Slang's reflection does not report an interpolation mode at all,
// so the emitted words are the only account of it there is.
fn flatLocations(spirv: []const u32, out: *std.ArrayList(u32), allocator: std.mem.Allocator) !void {
    var flat: std.ArrayList(u32) = .empty;
    defer flat.deinit(allocator);
    var located: std.ArrayList([2]u32) = .empty;
    defer located.deinit(allocator);

    // SPIR-V specification, 2.3 Physical Layout: five header words, then
    // instructions whose first word carries the length in its high half.
    var index: usize = 5;
    while (index < spirv.len) : (index += spirv[index] >> 16) {
        const length = spirv[index] >> 16;
        if ((spirv[index] & 0xFFFF) != op_decorate) continue;
        if (length == 3 and spirv[index + 2] == decoration_flat)
            try flat.append(allocator, spirv[index + 1]);
        if (length == 4 and spirv[index + 2] == decoration_location)
            try located.append(allocator, .{ spirv[index + 1], spirv[index + 3] });
    }

    for (flat.items) |target| {
        for (located.items) |pair| {
            if (pair[0] == target) try out.append(allocator, pair[1]);
        }
    }
}

test "the material index reaches the fragment stage flat" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const parsed = try parse(allocator, reflectionFor("scene"));
    const fragment = entryPoint(parsed, "fragmentMain") orelse return error.MissingFragmentEntry;
    const varying = fragment.parameters[0].type;
    const material = find(varying.fields, "material_index") orelse return error.MissingMaterialIndex;

    // An interpolated index is a fraction between two records everywhere but the
    // vertices, and it reads a neighbouring material or runs off the array.
    // Every vertex variant writes it; shaded and MASK fragments read it.
    // The two opaque motion fragments do not read a material, so the compiler
    // removes their unused input. Nothing else in this interface is flat.
    var locations: std.ArrayList(u32) = .empty;
    try flatLocations(lenore.shaders.scene.spirv, &locations, allocator);
    try testing.expectEqual(parsed.entryPoints.len - 2, locations.items.len);
    for (locations.items) |location|
        try testing.expectEqual(material.binding.index, location);
}

// What descriptor type a reflected parameter has to be bound as. Only the
// shapes this engine's shaders use are here; an unrecognised one is a shader
// that grew a binding nothing on this side knows how to declare.
fn descriptorTypeOf(parameter: Reflection.Parameter) !gpu.vk.DescriptorType {
    const kind = parameter.type.kind;
    if (std.mem.eql(u8, kind, "constantBuffer")) return .uniform_buffer;
    if (std.mem.eql(u8, kind, "resource")) {
        const shape = parameter.type.baseShape;
        if (std.mem.eql(u8, shape, "structuredBuffer")) return .storage_buffer;
        // All three are the same descriptor type. What differs is the
        // coordinate the shader addresses them with, which the shape check at
        // the call site is what holds.
        if (std.mem.eql(u8, shape, "texture2D")) return .combined_image_sampler;
        if (std.mem.eql(u8, shape, "textureCube")) return .combined_image_sampler;
        if (std.mem.eql(u8, shape, "texture3D")) return .combined_image_sampler;
    }
    return error.UnknownBindingShape;
}

// A dynamic descriptor is the same resource reached through an offset supplied
// at bind time, so it has to match its static counterpart.
fn withoutDynamic(kind: gpu.vk.DescriptorType) gpu.vk.DescriptorType {
    return switch (kind) {
        .uniform_buffer_dynamic => .uniform_buffer,
        .storage_buffer_dynamic => .storage_buffer,
        else => kind,
    };
}

test "the frame set declares exactly what set zero of the shader holds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));

    // Every binding in set zero has an entry in the table, with the same slot
    // and a descriptor type that matches what the shader declared there. This
    // is the pair a picture cannot tell apart from a wrong matrix: a set layout
    // that disagrees with the shader draws nothing and reports nothing.
    var counted: usize = 0;
    for (parsed.parameters) |parameter| {
        // A specialization constant is a global parameter, not a descriptor of any set.
        if (std.mem.eql(u8, parameter.binding.kind, "specializationConstant")) continue;
        if (parameter.binding.space != 0) continue;
        counted += 1;

        const declared = for (gpu.frame_set.bindings) |binding| {
            if (binding.slot == parameter.binding.index) break binding;
        } else return error.BindingNotDeclared;

        try testing.expectEqual(
            try descriptorTypeOf(parameter),
            withoutDynamic(declared.kind),
        );
    }
    try testing.expectEqual(gpu.frame_set.bindings.len, counted);
}

test "both frame bindings carry a dynamic offset" {
    // The whole reason one set serves every frame. A static descriptor here
    // would bind frame zero for every frame and never fail a validation layer.
    for (gpu.frame_set.bindings) |binding| {
        try testing.expect(binding.kind != withoutDynamic(binding.kind));
    }
}

// From the shader's side only. A descriptor the shader declares and the table
// does not is one nothing writes, since the set layout is built from the table.
// The reverse is not checked: `depth` is in the table for a supplied shader, and
// the one the engine ships does not declare it.
test "every fullscreen descriptor is one the post set declares" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("fullscreen"));
    for (parsed.parameters) |parameter| {
        if (std.mem.eql(u8, parameter.binding.kind, "pushConstantBuffer")) continue;

        const declared = for (gpu.post.bindings) |binding| {
            if (binding.slot == parameter.binding.index) break binding;
        } else return error.BindingNotDeclared;
        try testing.expectEqual(try descriptorTypeOf(parameter), declared.kind);
    }
}

test "an instance is what the shader steps through, field by field" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));
    const instances = find(parsed.parameters, "instances") orelse return error.MissingInstances;

    // The stride of a structured buffer is its element's size, and a mirror of a
    // different width reads the first instance correctly and every one after it
    // from the wrong offset. The field list is checked as well as the width,
    // because the matrix and the joint base could be the right eighty bytes in
    // the wrong order and the first instance would still look right.
    const element = instances.type.resultType orelse return error.NotAStructuredBuffer;
    try expectMirrors(gpu.frame_set.Instance, element);
}

test "a joint matrix is what the shader steps through" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));
    const joints = find(parsed.parameters, "joints") orelse return error.MissingJoints;

    // Set zero, slot three, and a stride that matches what a pose is copied in
    // as. The stride is the one thing a wrong joint base cannot be told apart
    // from on screen: both come out as a mesh that moves in the wrong way.
    try testing.expectEqual(@as(u32, 0), joints.binding.space);
    try testing.expectEqual(@as(u32, 3), joints.binding.index);

    const element = joints.type.resultType orelse return error.NotAStructuredBuffer;
    try testing.expectEqual(
        @as(u32, @intCast(@sizeOf(gpu.frame_set.Joint))),
        try uniformSize(element),
    );
}

fn entryPoint(parsed: Reflection, name: []const u8) ?Reflection.EntryPoint {
    for (parsed.entryPoints) |candidate| {
        if (std.mem.eql(u8, candidate.name, name)) return candidate;
    }
    return null;
}

// The location a semantic landed on, which is what a vertex input attribute has
// to name to reach it.
fn varyingLocationIn(parameters: []const Reflection.Parameter, semantic: []const u8) !u32 {
    for (parameters) |parameter| {
        if (!std.mem.eql(u8, parameter.semanticName, semantic)) continue;
        if (!std.mem.eql(u8, parameter.binding.kind, "varyingInput")) return error.NotAVaryingInput;
        return parameter.binding.index;
    }
    return error.MissingSemantic;
}

fn varyingLocation(entry: Reflection.EntryPoint, semantic: []const u8) !u32 {
    return varyingLocationIn(entry.parameters, semantic);
}

// Where the mesh's own layout puts an attribute, found by the offset of the
// field it carries rather than by its position in the list.
fn baseLocation(comptime field: []const u8) !u32 {
    for (gpu.vertex.GpuVertex.attribute_descriptions) |attribute| {
        if (attribute.offset == @offsetOf(gpu.vertex.GpuVertex, field)) return attribute.location;
    }
    return error.NoAttributeForField;
}

fn skinLocation(comptime field: []const u8) !u32 {
    for (gpu.vertex.GpuSkinVertex.attribute_descriptions) |attribute| {
        if (attribute.offset == @offsetOf(gpu.vertex.GpuSkinVertex, field)) return attribute.location;
    }
    return error.NoAttributeForField;
}

fn uv1Location(comptime field: []const u8) !u32 {
    for (gpu.vertex.GpuUv1Vertex.attribute_descriptions) |attribute| {
        if (attribute.offset == @offsetOf(gpu.vertex.GpuUv1Vertex, field)) return attribute.location;
    }
    return error.NoAttributeForField;
}

fn sceneVertexEntry(parsed: Reflection, streams: res.VertexStreams) !Reflection.EntryPoint {
    return entryPoint(parsed, std.mem.span(sceneVertexName(streams))) orelse
        error.EntryPointMissing;
}

test "the second UV set reaches the entry points that read it, and only those" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));

    // Stated in the shader with an explicit location rather than left to
    // declaration order, which would have put this attribute at 4 on the
    // unskinned variant and 6 on the skinned one. Both are locations the base
    // and skin streams already own, so the failure would have been a shader
    // reading positions as texture coordinates.
    for ([_]res.VertexStreams{
        .{ .uv1 = true },
        .{ .skinned = true, .uv1 = true },
    }) |streams| {
        const entry = try sceneVertexEntry(parsed, streams);
        try testing.expectEqualStrings("vertex", entry.stage);
        try testing.expectEqual(try uv1Location("uv1"), try varyingLocation(entry, "TEXCOORD"));
    }

    // And the other half, which is the one that has to hold for the pipelines
    // that exist today: `vertexInput` gives those two variants no binding 3, so
    // an input at location 7 would be fed by nothing at all.
    for ([_]res.VertexStreams{
        .{},
        .{ .skinned = true },
    }) |streams| {
        const entry = try sceneVertexEntry(parsed, streams);
        try testing.expectError(error.MissingSemantic, varyingLocation(entry, "TEXCOORD"));
    }

    // The colour stream is an axis of its own, so a mesh carrying it resolves
    // to a different entry point, and that entry point declares the attribute
    // at the location `GpuColourVertex` gives it.
    const coloured = try sceneVertexEntry(parsed, .{ .colour = true });
    try testing.expectEqualStrings("vertex", coloured.stage);
    try testing.expect(!std.mem.eql(
        u8,
        std.mem.span(sceneVertexName(.{})),
        std.mem.span(sceneVertexName(.{ .colour = true })),
    ));

    // And the variants without the stream declare no such input: `vertexInput`
    // gives them no binding 2, so an attribute at location 6 would be fed by
    // nothing.
    for ([_]res.VertexStreams{ .{}, .{ .skinned = true }, .{ .uv1 = true } }) |streams| {
        const entry = try sceneVertexEntry(parsed, streams);
        try testing.expectError(error.MissingSemantic, varyingLocation(entry, "COLOR"));
    }
}

test "the skinned entry point takes the skinning stream at the locations the mesh declares" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));

    // Resolved through the name the renderer creates the pipeline with, not a
    // literal. Both entry points are vertex stage and both exist, so nothing
    // else here can tell the two apart: swapping the module's two names would
    // build the skinned pipeline over the unskinned shader and report nothing.
    const skinned = entryPoint(
        parsed,
        std.mem.span(sceneVertexName(.{ .skinned = true })),
    ) orelse return error.MissingSkinnedEntryPoint;
    try testing.expectEqualStrings("vertex", skinned.stage);

    // Locations are assigned in declaration order and nothing states them in
    // the shader source, so this is the pair that drifts silently: the vertex
    // input feeds an attribute to a location the shader gave to something else,
    // and the layer sees two sides that each agree with themselves.
    try testing.expectEqual(try skinLocation("joints"), try varyingLocation(skinned, "JOINTS"));
    try testing.expectEqual(try skinLocation("weights"), try varyingLocation(skinned, "WEIGHTS"));

    // The base stream is unmoved by the two that follow it. If the skin
    // attributes had been declared first, every location in `GpuVertex` would
    // be off by two and the mesh would draw with its normals in its positions.
    const base = find(skinned.parameters, "vertex") orelse return error.MissingBaseVertex;
    try testing.expectEqual(@as(u32, 0), base.binding.index);
    try testing.expectEqual(
        @as(u32, gpu.vertex.GpuVertex.attribute_descriptions.len),
        base.binding.count,
    );
    try testing.expectEqual(
        try baseLocation("tangent"),
        try varyingLocationIn(base.type.fields, "TANGENT"),
    );
}

// Every location an entry point reads as a vertex attribute, a struct
// parameter's fields one by one. A system value has no binding and takes no
// attribute, so it is not among them.
fn attributeLocations(
    entry: Reflection.EntryPoint,
    out: *std.ArrayList(u32),
    allocator: std.mem.Allocator,
) !void {
    for (entry.parameters) |parameter| {
        if (!std.mem.eql(u8, parameter.binding.kind, "varyingInput")) continue;
        if (parameter.type.fields.len == 0) {
            try out.append(allocator, parameter.binding.index);
            continue;
        }
        for (parameter.type.fields) |field| {
            if (std.mem.eql(u8, field.binding.kind, "varyingInput"))
                try out.append(allocator, field.binding.index);
        }
    }
}

test "a shadow caster declares exactly the attributes its vertex stage reads" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const parsed = try parse(allocator, reflectionFor("shadow"));
    const shader = lenore.shaders.shadow;

    // An attribute the stage does not read is what the validation layer
    // reports as not consumed, and a location it reads that no attribute
    // declares is fed by nothing. Equality rules out both.
    for ([_]bool{ false, true }) |skinned| {
        const name = if (skinned) shader.skinned_vertex_entry else shader.vertex_entry;
        const entry = entryPoint(parsed, std.mem.span(name)) orelse return error.EntryPointMissing;

        var read: std.ArrayList(u32) = .empty;
        try attributeLocations(entry, &read, allocator);
        std.mem.sort(u32, read.items, {}, std.sort.asc(u32));

        var declared: std.ArrayList(u32) = .empty;
        for (gpu.shadow.vertexInput(skinned).declaredAttributes()) |attribute|
            try declared.append(allocator, attribute.location);
        std.mem.sort(u32, declared.items, {}, std.sort.asc(u32));

        try testing.expectEqualSlices(u32, read.items, declared.items);
    }

    // And each location carries the field the shader means by it. The shadow
    // shader states its locations by hand, and a stated location is the one
    // that can say UV while landing on the normal.
    const skinned = entryPoint(
        parsed,
        std.mem.span(shader.skinned_vertex_entry),
    ) orelse return error.EntryPointMissing;
    const base = find(skinned.parameters, "vertex") orelse return error.MissingBaseVertex;
    try testing.expectEqual(try baseLocation("position"), try varyingLocationIn(base.type.fields, "POSITION"));
    try testing.expectEqual(try baseLocation("uv"), try varyingLocationIn(base.type.fields, "TEXCOORD"));
    try testing.expectEqual(try skinLocation("joints"), try varyingLocation(skinned, "JOINTS"));
    try testing.expectEqual(try skinLocation("weights"), try varyingLocation(skinned, "WEIGHTS"));
}

test "the prepass dispatches over the workgroup the shader declares" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("morph"));
    const entry = entryPoint(
        parsed,
        std.mem.span(lenore.shaders.morph.compute_entry),
    ) orelse return error.MissingComputeEntryPoint;

    // Vulkan takes the workgroup size from the module, and the host divides the
    // vertex count by its own constant to size the dispatch. Nothing relates the
    // two: a shader declaring 32 against a host dividing by 64 dispatches half
    // the groups a mesh needs and leaves its second half at the bind shape, with
    // no error anywhere. This is the only thing that holds them together.
    try testing.expectEqualSlices(u32, &.{ gpu.morph.group_size, 1, 1 }, entry.threadGroupSize);
}

test "the prepass set declares exactly the descriptors the shader reads" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("morph"));

    var counted: usize = 0;
    for (parsed.parameters) |parameter| {
        if (std.mem.eql(u8, parameter.binding.kind, "pushConstantBuffer")) continue;
        counted += 1;
        // One set, so a binding that landed in another space is a shader whose
        // layout the pipeline was not built from.
        try testing.expectEqual(@as(u32, 0), parameter.binding.space);

        const declared = for (gpu.morph.bindings) |binding| {
            if (binding.slot == parameter.binding.index) break binding;
        } else return error.BindingNotDeclared;
        try testing.expectEqual(
            try descriptorTypeOf(parameter),
            withoutDynamic(declared.kind),
        );
    }
    try testing.expectEqual(gpu.morph.bindings.len, counted);
}

test "the prepass reads and writes vertices of the layout the mesh packs" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("morph"));

    // Both ends are the same GpuVertex, which is the whole reason the substitute
    // buffer needs no second vertex input. A float3 in the shader's mirror
    // aligns to sixteen bytes and strides the element by thirty-two against the
    // host's twenty-four, so the second vertex on would be read and written from
    // the wrong offset; measured against this reflection, not derived.
    for ([_][]const u8{ "source", "morphed" }) |name| {
        const parameter = find(parsed.parameters, name) orelse return error.MissingVertexBuffer;
        const element = parameter.type.resultType orelse return error.NotAStructuredBuffer;
        try testing.expectEqual(
            @as(u32, @sizeOf(gpu.vertex.GpuVertex)),
            try uniformSize(element),
        );
    }

    const deltas = find(parsed.parameters, "deltas") orelse return error.MissingDeltas;
    const element = deltas.type.resultType orelse return error.NotAStructuredBuffer;
    // Six floats, which is what mesh/resource.zig interleaves a position and a
    // normal displacement into.
    try testing.expectEqual(@as(u32, 24), try uniformSize(element));
}

test "the prepass push block is what the shader reads, field by field" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("morph"));
    const push = find(parsed.parameters, "push") orelse return error.MissingPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.morph.PushConstants, try block(push));

    // The range the host pushes has to cover the block the shader reads. A short
    // range leaves the tail as whatever the previous pipeline pushed.
    try testing.expectEqual(
        try uniformSize(try block(push)),
        gpu.morph.push_constant_range.size,
    );
}

test "every vertex variant is in the module the pipeline names" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));

    // One file and one module. The vertex variants share every binding in set
    // zero, which keeps them a pipeline difference rather than a second
    // descriptor layout; the motion entries are the depth-prepass consumers.
    for ([_]res.VertexStreams{
        .{},
        .{ .skinned = true },
        .{ .uv1 = true },
        .{ .skinned = true, .uv1 = true },
    }) |streams| _ = try sceneVertexEntry(parsed, streams);
    try testing.expect(entryPoint(parsed, "fragmentMain") != null);
    try testing.expect(entryPoint(parsed, "colourFragmentMain") != null);
    try testing.expect(entryPoint(parsed, "motionFragmentMain") != null);
    try testing.expect(entryPoint(parsed, "colourMotionFragmentMain") != null);
    try testing.expect(entryPoint(parsed, "maskFragmentMain") != null);
    try testing.expect(entryPoint(parsed, "colourMaskFragmentMain") != null);
}

// SPIR-V specification, 3.20 Decoration, `Index`: what makes a second fragment
// output the second *source* of one attachment rather than a second
// attachment. The number is `SpvDecorationIndex` in the Khronos SPIR-V headers,
// beside the two above.
const decoration_index: u32 = 32;

// Every variable the module decorates with `Index`, paired with the location it
// was also given.
fn dualSourceOutputs(
    spirv: []const u32,
    out: *std.ArrayList([2]u32),
    allocator: std.mem.Allocator,
) !void {
    var indexed: std.ArrayList([2]u32) = .empty;
    defer indexed.deinit(allocator);
    var located: std.ArrayList([2]u32) = .empty;
    defer located.deinit(allocator);

    var index: usize = 5;
    while (index < spirv.len) : (index += spirv[index] >> 16) {
        const length = spirv[index] >> 16;
        if ((spirv[index] & 0xFFFF) != op_decorate) continue;
        if (length != 4) continue;
        if (spirv[index + 2] == decoration_index)
            try indexed.append(allocator, .{ spirv[index + 1], spirv[index + 3] });
        if (spirv[index + 2] == decoration_location)
            try located.append(allocator, .{ spirv[index + 1], spirv[index + 3] });
    }

    for (indexed.items) |pair| {
        for (located.items) |location| {
            if (location[0] == pair[0]) try out.append(allocator, .{ location[1], pair[1] });
        }
    }
}

// The overlay blends against a second source, and the whole of what makes that
// legal is two decorations on one output.
//
// Slang does not produce them from `SV_Target1` alone: measured on this
// module, it decorated the second output as location 1, which names a second
// colour attachment the overlay pipeline does not have. The shader states
// `vk::location` and `vk::index` explicitly, and this is what says it still
// does. Nothing else in the tree can: the reflection JSON reports neither
// decoration, and a wrong one is a picture that is wrong at every glyph edge
// rather than a failure.
test "the overlay writes two sources into one attachment" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var outputs: std.ArrayList([2]u32) = .empty;
    try dualSourceOutputs(lenore.shaders.ui.spirv, &outputs, allocator);

    // Exactly one output carries an index, and it is the second source of the
    // first attachment.
    try testing.expectEqual(@as(usize, 1), outputs.items.len);
    try testing.expectEqual([2]u32{ 0, 1 }, outputs.items[0]);

    // And no other module has one, because no other pipeline asks the blend
    // unit for a second source.
    inline for (.{ "scene", "shadow", "sky", "bloom", "post", "morph" }) |name| {
        var others: std.ArrayList([2]u32) = .empty;
        try dualSourceOutputs(@field(lenore.shaders, name).spirv, &others, allocator);
        try testing.expectEqual(@as(usize, 0), others.items.len);
    }
}

// The overlay's push block against the host's mirror. Both stages read it:
// the vertex stage the extent, the fragment stage the kind.
test "the overlay push block is what its shader reads, field by field" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("ui"));
    const push = find(parsed.parameters, "ui") orelse return error.MissingUiPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.ui.PushConstants, try block(push));
    try testing.expectEqual(@as(u32, @sizeOf(gpu.ui.PushConstants)), try uniformSize(try block(push)));
}

// The occlusion pass's push block and its three bindings, against the host's
// mirror and table: the depth at slot 0, the blur's source at slot 1 and the
// distance chain at slot 2.
test "the occlusion pass reads what the host pushes and binds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("ao"));
    const push = find(parsed.parameters, "ao") orelse return error.MissingAoPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.ao.PushConstants, try block(push));
    try testing.expectEqual(@as(u32, @sizeOf(gpu.ao.PushConstants)), try uniformSize(try block(push)));

    for (gpu.ao.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingAoBinding;
        try testing.expectEqual(@as(u32, 0), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
    }
}

// The temporal resolve's push block and its five bindings against the host's
// mirror and table.
test "the temporal resolve reads what the host pushes and binds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("temporal"));
    const push = find(parsed.parameters, "temporal") orelse return error.MissingTemporalPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.temporal.PushConstants, try block(push));
    try testing.expectEqual(@as(u32, @sizeOf(gpu.temporal.PushConstants)), try uniformSize(try block(push)));

    for (gpu.temporal.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingTemporalBinding;
        try testing.expectEqual(@as(u32, 0), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
    }
}

// The main pass reads the result at the slot the renderer writes it to.
test "the scene shader reads the occlusion result from its scene set slot" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("scene"));
    const result = find(parsed.parameters, "ambient_occlusion") orelse return error.MissingOcclusionResult;
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), result.binding.space);
    try testing.expectEqual(gpu.ao.scene_bindings[0].slot, result.binding.index);
}

// The probe update's push block and its seven bindings against the host's
// mirror and table.
test "the probe update reads what the host pushes and binds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("probes"));
    const lights = find(parsed.parameters, "probe_lights") orelse return error.MissingLightArray;
    const element = lights.type.resultType orelse return error.NotAStructuredBuffer;
    try expectMirrors(gpu.uniforms.Light, element);
    try testing.expectEqual(@as(u32, @sizeOf(gpu.uniforms.Light)), try uniformSize(element));
    const push = find(parsed.parameters, "update") orelse return error.MissingProbePushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    const contents = try block(push);
    try expectMirrors(gpu.probes.PushConstants, contents);
    _ = find(contents.fields, "max_ray_radiance") orelse return error.MissingRayRadianceCap;
    try testing.expectEqual(@as(u32, @sizeOf(gpu.probes.PushConstants)), try uniformSize(contents));
    const grid = find(contents.fields, "grid") orelse return error.MissingField;
    try expectMirrors(gpu.probes.GridParams, &grid.type);

    for (gpu.probes.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingProbeBinding;
        try testing.expectEqual(@as(u32, 0), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
    }
}

test "motion is sampled in its own pass and keeps the shaded varying locations" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const parsed = try parse(arena.allocator(), reflectionFor("scene"));
    try testing.expect(find(parsed.parameters, "motion_vectors") == null);
    const debug = try parse(arena.allocator(), reflectionFor("motion_debug"));
    const result = find(debug.parameters, "motion_vectors") orelse return error.MissingMotionResult;
    try testing.expectEqual(@as(u32, 0), result.binding.space);
    try testing.expectEqual(@as(u32, 0), result.binding.index);
    try testing.expectEqualStrings("resource", result.type.kind);
    try testing.expectEqualStrings("texture2D", result.type.baseShape);
    try testing.expect(!result.type.combined);

    for ([_][]const u8{ "motionFragmentMain", "maskFragmentMain", "colourMotionFragmentMain", "colourMaskFragmentMain" }, 0..) |name, axis| {
        const entry = entryPoint(parsed, name) orelse return error.EntryPointMissing;
        const varying = find(entry.parameters, "varying") orelse return error.MissingVarying;
        const base = find(varying.type.fields, "base") orelse return error.MissingBase;
        const shaded = entryPoint(parsed, "fragmentMain") orelse return error.EntryPointMissing;
        const shaded_varying = find(shaded.parameters, "varying") orelse return error.MissingVarying;
        for (shaded_varying.type.fields) |field| {
            const actual = find(base.type.fields, field.name) orelse return error.MissingVarying;
            try testing.expectEqual(field.binding.index, actual.binding.index);
        }
        const motion = find(varying.type.fields, "motion") orelse return error.MissingMotion;
        try testing.expectEqual(@as(u32, if (axis < 2) 6 else 7), motion.binding.index);
        if (axis >= 2) {
            const colour = find(varying.type.fields, "colour") orelse return error.MissingColour;
            try testing.expectEqual(@as(u32, 6), colour.binding.index);
        }
    }

    for (lenore.shaders.scene.vertex_entry, 0..) |name, index| {
        const entry = entryPoint(parsed, std.mem.span(name)) orelse return error.EntryPointMissing;
        const output = entry.result orelse return error.MissingVertexOutput;
        const motion = find(output.type.fields, "motion") orelse return error.MissingMotion;
        const coloured = index % 2 != 0;
        try testing.expectEqual(@as(u32, if (coloured) 7 else 6), motion.binding.index);
        try testing.expectEqual(@as(u32, 2), motion.binding.count);
        if (coloured) {
            const colour = find(output.type.fields, "colour") orelse return error.MissingColour;
            try testing.expectEqual(@as(u32, 6), colour.binding.index);
        }
    }
}

test "atmosphere resources, parameter rows and push match the compute interface" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const parsed = try parse(arena.allocator(), reflectionFor("atmosphere"));
    const names = [_][]const u8{ "transmittance_lut", "multiple_lut", "model", "sky_cube" };
    for (gpu.atmosphere.bindings, names) |binding, name| {
        const parameter = find(parsed.parameters, name) orelse return error.MissingAtmosphereResource;
        try testing.expectEqual(binding.slot, parameter.binding.index);
        try testing.expectEqual(@as(u32, 0), parameter.binding.space);
        if (binding.kind == .storage_image) {
            try testing.expectEqualStrings("texture2D", parameter.type.baseShape);
            try testing.expect(parameter.type.array);
            try testing.expectEqualStrings("readWrite", parameter.type.access);
        } else try testing.expectEqual(binding.kind, try descriptorTypeOf(parameter));
    }
    const model = find(parsed.parameters, "model") orelse return error.MissingAtmosphereModel;
    const contents = model.type.resultType orelse return error.MissingAtmosphereModel;
    try testing.expectEqual(@as(u32, @sizeOf(gpu.atmosphere.Parameters)), try uniformSize(contents));
    const rows = [_][]const u8{ "radii", "ray", "mie", "extinction", "absorption", "ozone_tent", "knobs", "samples", "ground", "airglow" };
    for (rows, 0..) |name, index| {
        const field = find(contents.fields, name) orelse return error.MissingAtmosphereRow;
        try testing.expectEqual(@as(u32, @intCast(index * 16)), field.binding.offset);
        try testing.expectEqual(@as(u32, 16), field.binding.size);
    }
    const push = find(parsed.parameters, "push") orelse return error.MissingAtmospherePush;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.atmosphere.Push, try block(push));
    try testing.expectEqual(@as(u32, @sizeOf(gpu.atmosphere.Push)), try uniformSize(try block(push)));
}

test "sky storage format is RGBA16F without unrequested formatless access" {
    const words = lenore.shaders.atmosphere.spirv;
    var cursor: usize = 5;
    var storage_images: usize = 0;
    while (cursor < words.len) : (cursor += words[cursor] >> 16) {
        const opcode = words[cursor] & 0xffff;
        // SPIR-V OpCapability: StorageImageRead/WriteWithoutFormat are 55/56.
        if (opcode == 17) try testing.expect(words[cursor + 1] != 55 and words[cursor + 1] != 56);
        // SPIR-V OpTypeImage: Sampled=2 means storage, ImageFormat=2 is Rgba16f.
        if (opcode == 25 and words[cursor + 7] == 2) {
            storage_images += 1;
            try testing.expectEqual(@as(u32, 2), words[cursor + 8]);
        }
    }
    try testing.expectEqual(@as(usize, 1), storage_images);
}

// The cloud pass's push block, its own set at index 2 behind the frame and
// scene sets, and the cloud textures at the scene set's slots.
test "the cloud pass reads what the host pushes and binds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("cloud_march"));
    const push = find(parsed.parameters, "push") orelse return error.MissingCloudPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.clouds.PushConstants, try block(push));

    for (gpu.clouds.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingCloudBinding;
        try testing.expectEqual(@as(u32, 2), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
    }
    for (gpu.cloud_map.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingCloudTexture;
        try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
    }
    const ggx = find(parsed.parameters, "ggx_environment") orelse return error.MissingGgxEnvironment;
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), ggx.binding.space);
    try testing.expectEqual(gpu.environment.bindings[1].slot, ggx.binding.index);
}

// The probe light pass's push block and its own set: the depth at slot 0 and
// the field's two buffers at the slots the scene set gives them, in set 1
// behind the frame set.
test "the probe light pass reads what the host pushes and binds" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();

    const parsed = try parse(arena.allocator(), reflectionFor("probe_light"));
    const push = find(parsed.parameters, "probe_light") orelse return error.MissingProbeLightPushConstants;
    try testing.expectEqualStrings("pushConstantBuffer", push.binding.kind);
    try expectMirrors(gpu.probe_light.PushConstants, try block(push));

    for (gpu.probe_light.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingProbeLightBinding;
        try testing.expectEqual(@as(u32, 1), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
    }
}

test "probe inspection readback matches the shader storage layout" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const parsed = try parse(arena.allocator(), reflectionFor("probe_light"));
    const output = find(parsed.parameters, "inspection") orelse return error.MissingInspection;
    const element = output.type.resultType orelse return error.NotAStructuredBuffer;
    try expectMirrors(gpu.probe_light.ProbeInspection, element);
    const corners = find(element.fields, "corners") orelse return error.MissingCorners;
    try expectMirrors(gpu.probe_light.ProbeCorner, corners.type.elementType orelse return error.NotAnArray);
    try testing.expectEqual(@as(u32, @sizeOf(gpu.probe_light.ProbeCorner)), corners.binding.elementStride);
    try testing.expectEqual(@as(u32, 8), corners.type.elementCount);
    const entry = entryPoint(parsed, std.mem.span(lenore.shaders.probe_light.inspect_entry)) orelse return error.EntryPointMissing;
    try testing.expectEqualStrings("compute", entry.stage);
    try testing.expectEqualSlices(u32, &.{ 1, 1, 1 }, entry.threadGroupSize);
    for (gpu.probe_light.inspect_bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingInspectBinding;
        try testing.expectEqual(@as(u32, 1), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
        try testing.expectEqual(binding.kind, try descriptorTypeOf(parameter));
    }
}

test "probe ray readback matches the shader storage layout" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const parsed = try parse(arena.allocator(), reflectionFor("probes"));
    const output = find(parsed.parameters, "probe_rays") orelse return error.MissingProbeRays;
    try expectMirrors(gpu.probes.ProbeRay, output.type.resultType orelse return error.NotAStructuredBuffer);
    try testing.expectEqual(@as(u32, 3), output.binding.space);
    try testing.expectEqual(@as(u32, 0), output.binding.index);
    try testing.expectEqual(gpu.vk.DescriptorType.storage_buffer, try descriptorTypeOf(output));
    const entry = entryPoint(parsed, std.mem.span(lenore.shaders.probes.rays_entry)) orelse return error.EntryPointMissing;
    try testing.expectEqualStrings("compute", entry.stage);
    try testing.expectEqualSlices(u32, &.{ 64, 1, 1 }, entry.threadGroupSize);
}

test "background star resources match the scene layout and record stride" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const parsed = try parse(arena.allocator(), reflectionFor("sky"));
    const records = find(parsed.parameters, "star_records") orelse return error.MissingStars;
    try expectMirrors(@import("lenore-scene").Star, records.type.resultType orelse return error.NotAStructuredBuffer);
    for (gpu.star_field.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingStars;
        try testing.expectEqual(@as(u32, 1), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
    }
}

test "moon sampler matches scene binding" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const parsed = try parse(arena.allocator(), reflectionFor("sky"));
    const binding = gpu.renderer.moon_bindings[0];
    const parameter = find(parsed.parameters, binding.name) orelse return error.MissingMoon;
    try testing.expectEqual(@as(u32, 1), parameter.binding.space);
    try testing.expectEqual(binding.slot, parameter.binding.index);
    try testing.expectEqual(gpu.vk.DescriptorType.combined_image_sampler, try descriptorTypeOf(parameter));
}

test "cloud shadow map uses the scene sampler and the frame light selection" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const shadow = try parse(arena.allocator(), reflectionFor("cloud_shadow"));
    const push = find(shadow.parameters, "push") orelse return error.MissingCloudPushConstants;
    try expectMirrors(gpu.clouds.ShadowPushConstants, try block(push));
    for ([_][]const u8{ "scene", "cloud_shadow" }) |name| {
        const parsed = try parse(arena.allocator(), reflectionFor(name));
        const camera = find(parsed.parameters, "camera") orelse return error.MissingCameraBlock;
        try expectMirrors(gpu.uniforms.Camera, try block(camera));
    }
    const scene = try parse(arena.allocator(), reflectionFor("scene"));
    const binding = gpu.clouds.shadow_bindings[0];
    const parameter = find(scene.parameters, binding.name) orelse return error.MissingCloudBinding;
    try testing.expectEqual(@as(u32, gpu.renderer.scene_set_index), parameter.binding.space);
    try testing.expectEqual(binding.slot, parameter.binding.index);
    try testing.expectEqual(binding.kind, try descriptorTypeOf(parameter));
}

test "screen shadows use the host push layout, bindings, wave size and sample constants" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const parsed = try parse(arena.allocator(), reflectionFor("screen_shadow"));
    const push = find(parsed.parameters, "push") orelse return error.MissingScreenShadowPush;
    try expectMirrors(gpu.screen_shadow.PushConstants, try block(push));
    try testing.expectEqual(@as(u32, @sizeOf(gpu.screen_shadow.PushConstants)), try uniformSize(try block(push)));
    for (gpu.screen_shadow.bindings) |binding| {
        const parameter = find(parsed.parameters, binding.name) orelse return error.MissingScreenShadowBinding;
        try testing.expectEqual(@as(u32, 0), parameter.binding.space);
        try testing.expectEqual(binding.slot, parameter.binding.index);
        if (binding.kind == .storage_image) {
            try testing.expectEqualStrings("texture2D", parameter.type.baseShape);
            try testing.expectEqualStrings("readWrite", parameter.type.access);
        } else try testing.expectEqual(binding.kind, try descriptorTypeOf(parameter));
    }
    try testing.expectEqualSlices(u32, &.{ 64, 1, 1 }, parsed.entryPoints[0].threadGroupSize);
    const words = lenore.shaders.screen_shadow.spirv;
    var cursor: usize = 5;
    var storage_images: usize = 0;
    const constants = gpu.screen_shadow.sample_constants;
    var spec_targets: [constants.len]u32 = @splat(0);
    while (cursor < words.len) : (cursor += words[cursor] >> 16) {
        const opcode = words[cursor] & 0xffff;
        // SPIR-V grammar, OpDecorate with the SpecId decoration.
        if (opcode == op_decorate and words[cursor] >> 16 == 4 and words[cursor + 2] == 1) {
            const id = words[cursor + 3];
            const index = for (constants, 0..) |constant, index| {
                if (constant.constant_id == id) break index;
            } else return error.UnexpectedScreenShadowSpecId;
            try testing.expectEqual(@as(u32, 0), spec_targets[index]);
            spec_targets[index] = words[cursor + 1];
        }
        // Storage images carry a concrete R8 format, with no formatless access.
        if (opcode == 17) try testing.expect(words[cursor + 1] != 55 and words[cursor + 1] != 56);
        if (opcode == 25 and words[cursor + 7] == 2) {
            storage_images += 1;
            try testing.expectEqual(@as(u32, 15), words[cursor + 8]);
        }
    }
    try testing.expectEqual(@as(usize, 1), storage_images);
    for (spec_targets) |target| try testing.expect(target != 0);
    const defaults: gpu.screen_shadow.Samples = .{};
    const scene_defaults: @FieldType(lenore.Look, "screen_shadows") = .{};
    const expected_defaults = [constants.len]u32{ scene_defaults.samples, scene_defaults.hard_samples, scene_defaults.fade_samples };
    try testing.expectEqual(expected_defaults, [constants.len]u32{ defaults.march, defaults.hard, defaults.fade });
    var found: [constants.len]bool = @splat(false);
    cursor = 5;
    while (cursor < words.len) : (cursor += words[cursor] >> 16) {
        // SPIR-V grammar, OpSpecConstant with a single 32-bit literal.
        if (words[cursor] & 0xffff != 50) continue;
        for (spec_targets, expected_defaults, &found) |target, expected, *seen| {
            if (words[cursor + 2] != target) continue;
            try testing.expectEqual(expected, words[cursor + 3]);
            seen.* = true;
        }
    }
    for (found) |seen| try testing.expect(seen);
    try expectScreenShadowArrayLengths(arena.allocator(), words, spec_targets[0]);
    const scene = try parse(arena.allocator(), reflectionFor("scene"));
    const result = find(scene.parameters, "screen_shadow") orelse return error.MissingScreenShadowResult;
    try testing.expectEqual(gpu.renderer.scene_set_index, result.binding.space);
    try testing.expectEqual(gpu.screen_shadow.scene_bindings[0].slot, result.binding.index);
    try testing.expectEqual(gpu.screen_shadow.scene_bindings[0].kind, try descriptorTypeOf(result));
}

fn expectScreenShadowArrayLengths(allocator: std.mem.Allocator, words: []const u32, march_id: u32) !void {
    const Kind = enum { other, march_expression, array, specialized_array, array_pointer, specialized_array_pointer };
    const kinds = try allocator.alloc(Kind, words[3]);
    defer allocator.free(kinds);
    @memset(kinds, .other);

    var workgroup_arrays: usize = 0;
    var function_arrays: usize = 0;
    var cursor: usize = 5;
    while (cursor < words.len) {
        const word_count = words[cursor] >> 16;
        const operands = words[cursor + 1 .. cursor + word_count];
        switch (words[cursor] & 0xffff) {
            // SPIR-V grammar, OpSpecConstantOp. The integer arithmetic used for
            // these lengths (IAdd, IMul, SDiv) takes IDs for both operands.
            52 => switch (operands[2]) {
                128, 132, 135 => {
                    for (operands[3..]) |id| {
                        if (id == march_id or kinds[id] == .march_expression) {
                            kinds[operands[1]] = .march_expression;
                            break;
                        }
                    }
                },
                else => {},
            },
            // OpTypeArray: result ID, element type, length ID.
            28 => kinds[operands[0]] = if (kinds[operands[2]] == .march_expression) .specialized_array else .array,
            // OpTypePointer: result ID, storage class, pointee type.
            32 => switch (kinds[operands[2]]) {
                .array => kinds[operands[0]] = .array_pointer,
                .specialized_array => kinds[operands[0]] = .specialized_array_pointer,
                else => {},
            },
            // OpVariable: result type, result ID, storage class (Workgroup or Function).
            59 => {
                const kind = kinds[operands[0]];
                if (kind == .array_pointer or kind == .specialized_array_pointer) {
                    switch (operands[2]) {
                        4 => workgroup_arrays += 1,
                        7 => function_arrays += 1,
                        else => return error.UnexpectedScreenShadowArrayStorage,
                    }
                    try testing.expectEqual(Kind.specialized_array_pointer, kind);
                }
            },
            else => {},
        }
        cursor += word_count;
    }
    try testing.expectEqual(@as(usize, 1), workgroup_arrays);
    try testing.expectEqual(@as(usize, 4), function_arrays);
}

const std = @import("std");
const gltf = @import("lenore-gltf");
const gpu = @import("lenore-gpu");
const lenore = @import("lenore");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");
const zm = @import("zmath");

const testing = std.testing;

// Never dereferenced: the world carries resident meshes through to the record
// batches and does nothing else with them.
var mesh_a: gpu.Mesh = undefined;

const capacity: gpu.frame_set.Capacity = .{ .instances = 8, .joints = 16 };

fn vertexAt(position: res.Vec3) res.Vertex3D {
    return .{
        .position = position,
        .normal = .{ 0, 1, 0 },
        .uv = .{ 0, 0 },
        .tangent = .{ 1, 0, 0, 1 },
    };
}

// One mesh occupying a unit cube centred on `centre`, so its bounds and its
// sort key are both predictable.
fn meshAt(vertices: []res.Vertex3D, material_index: u32) gltf.importer.Mesh {
    return .{
        .vertices = vertices,
        .indices = &.{},
        .streams = .{},
        .morph = null,
        .material = material_index,
        .anchor = null,
        .skin = null,
        .morph_template = null,
    };
}

// Wide and deep enough to hold every fixture below, so a test about ordering is
// not also a test about culling. Left-handed because the fixtures sit along
// positive z and that is the direction this projection looks.
fn seesEverything() zm.Mat {
    return zm.orthographicLh(1.0e6, 1.0e6, 0.1, 1.0e6);
}

// The same view cut short of the `Ordered` fixture's farthest mesh, which sits
// between z 19 and 21.
fn seesNearHalf() zm.Mat {
    return zm.orthographicLh(4, 4, 0.1, 12);
}

fn material(mode: res.MaterialInfo.Rendering.AlphaMode) res.MaterialInfo {
    return .{
        .name = "",
        .textures = .{},
        .factors = .{},
        .rendering = .{ .alpha_mode = mode },
    };
}

test "an unanchored draw is placed by the model matrix alone" {
    const placement = zm.translation(3, 0, 0);
    const placed = lenore.world.instanceMatrix(null, null, placement);
    try testing.expectEqual(placement, placed);
}

test "an anchor applies before the placement, not after" {
    // Two transforms that do not commute, so a composition written the other
    // way round lands somewhere else rather than merely looking different.
    var animator: res.NodeAnimator = undefined;
    var transforms = [_]zm.Mat{zm.translation(10, 0, 0)};
    animator.world_transforms = &transforms;

    const placement = zm.rotationY(std.math.pi / 2.0);
    const placed = lenore.world.instanceMatrix(0, &animator, placement);

    // Row vectors: the anchor's translation is carried through the rotation.
    // Anchor then rotate sends (10, 0, 0) to about (0, 0, -10); rotate then
    // anchor would leave it at (10, 0, 0).
    const origin = lenore.world.placePoint(.{ 0, 0, 0 }, placed);
    try testing.expectApproxEqAbs(@as(f32, 0), origin[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, -10), origin[2], 1e-5);
}

test "a point carried by a matrix picks up its translation" {
    const moved = lenore.world.placePoint(.{ 1, 2, 3 }, zm.translation(10, 20, 30));
    try testing.expectApproxEqAbs(@as(f32, 11), moved[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 22), moved[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 33), moved[2], 1e-5);
}

test "the world unions every mesh's bounds and frames a sphere on them" {
    const allocator = testing.allocator;

    var near = [_]res.Vertex3D{ vertexAt(.{ -1, -1, -1 }), vertexAt(.{ 1, 1, 1 }) };
    var far = [_]res.Vertex3D{ vertexAt(.{ 3, 3, 3 }), vertexAt(.{ 5, 5, 5 }) };
    var meshes = [_]gltf.importer.Mesh{ meshAt(&near, 0), meshAt(&far, 0) };
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
    const registrations = [_]?u32{ null, null };

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
    });
    defer world.deinit();

    try testing.expectEqual(res.Vec3{ -1, -1, -1 }, world.bounds.min);
    try testing.expectEqual(res.Vec3{ 5, 5, 5 }, world.bounds.max);
    // The sphere is the box's own: centred between the corners, with the
    // half-diagonal for a radius. Asserted rather than merely tested for being
    // positive, because the camera is framed on it and the shadow map is fitted
    // to it, and any radius at all passes that weaker test.
    try testing.expectEqual(res.Vec3{ 2, 2, 2 }, world.sphere.centre);
    try testing.expectApproxEqAbs(@sqrt(27.0), world.sphere.radius, 1e-4);
    // Nothing is skinned, so no joint capacity is taken.
    try testing.expectEqual(@as(u32, 0), world.joint_total);
    try testing.expectEqual(false, world.castersMove());
}

test "an empty mesh does not read past its vertices" {
    const allocator = testing.allocator;

    // The old hand-written bounds fold read `vertices[0]` unconditionally. A
    // primitive with no positions is degenerate rather than fatal.
    var empty: [0]res.Vertex3D = .{};
    var meshes = [_]gltf.importer.Mesh{meshAt(&empty, 0)};
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
    });
    defer world.deinit();

    try testing.expectEqual(res.Vec3{ 0, 0, 0 }, world.bounds.min);
    try testing.expectEqual(res.Vec3{ 0, 0, 0 }, world.bounds.max);
}

// The fixture the ordering tests share: three draws whose recording order is
// deliberately not their mesh order.
const Ordered = struct {
    world: lenore.World,
    meshes: [3]gltf.importer.Mesh,
    materials: [3]res.MaterialInfo,
    vertices: [3][2]res.Vertex3D,
    model: gltf.importer.Model,

    fn init(
        self: *Ordered,
        allocator: std.mem.Allocator,
        placement: zm.Mat,
        registrations: []const ?u32,
    ) !void {
        // Mesh 0 blends and sits near the eye, mesh 1 is solid, mesh 2 blends
        // and sits far. The recording order is therefore 1, 2, 0: solid first,
        // then the blended run farthest first. Nothing about that is the mesh
        // order, which is what makes a ring filled by mesh index visible.
        self.vertices = .{
            .{ vertexAt(.{ 0, 0, 4 }), vertexAt(.{ 0, 0, 6 }) },
            .{ vertexAt(.{ 0, 0, 19 }), vertexAt(.{ 0, 0, 21 }) },
            .{ vertexAt(.{ 0, 0, 9 }), vertexAt(.{ 0, 0, 11 }) },
        };
        self.materials = .{ material(.blend), material(.@"opaque"), material(.blend) };
        self.meshes = .{
            meshAt(&self.vertices[0], 0),
            meshAt(&self.vertices[1], 1),
            meshAt(&self.vertices[2], 2),
        };
        self.model = .{
            .meshes = &self.meshes,
            .materials = &self.materials,
            .images = &.{},
            .lights = &.{},
            .skins = &.{},
            .node_animation = null,
            .morph_templates = &.{},
        };

        const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a, &mesh_a };
        self.world = try lenore.World.init(
            allocator,
            &self.model,
            &resident,
            registrations,
            .{ .capacity = capacity, .placement = placement },
        );
    }
};

test "the blended run follows the solid one and descends away from the eye" {
    var fixture: Ordered = undefined;
    try fixture.init(testing.allocator, zm.identity(), &.{ null, null, null });
    defer fixture.world.deinit();

    try fixture.world.plan.rebuild(fixture.world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 0 }, seesEverything(), null);

    const ordered = fixture.world.plan.ordered;
    try testing.expectEqual(@as(usize, 3), ordered.len);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, ordered);
}

test "the instance ring is packed in draw order and not in mesh order" {
    var fixture: Ordered = undefined;
    try fixture.init(testing.allocator, zm.identity(), &.{ null, null, null });
    defer fixture.world.deinit();

    try fixture.world.plan.rebuild(fixture.world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 0 }, seesEverything(), null);

    // Each mesh has its own material, so the material index is what says which
    // draw a slot of the ring belongs to. Packed by mesh index these would read
    // 0, 1, 2.
    const instances = fixture.world.plan.instances;
    try testing.expectEqual(@as(u32, 1), instances[0].material_index);
    try testing.expectEqual(@as(u32, 2), instances[1].material_index);
    try testing.expectEqual(@as(u32, 0), instances[2].material_index);

    // And the batches name the same materials in the same order, so the record
    // a draw reads and the pipeline state it is drawn with agree.
    const records = fixture.world.plan.records;
    try testing.expectEqual(@as(usize, 3), records.len);
    try testing.expectEqual(@as(u32, 1), records[0].material_index);
    try testing.expectEqual(@as(u32, 2), records[1].material_index);
    try testing.expectEqual(@as(u32, 0), records[2].material_index);
}

test "moving the eye past the model reverses the blended run" {
    var fixture: Ordered = undefined;
    try fixture.init(testing.allocator, zm.identity(), &.{ null, null, null });
    defer fixture.world.deinit();

    // From beyond the far draw, the near one is now the farthest. A plan built
    // once and never rebuilt keeps the previous answer.
    try fixture.world.plan.rebuild(fixture.world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 30 }, seesEverything(), null);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 2 }, fixture.world.plan.ordered);
}

test "the sort key is measured where the draw ends up, not where it was authored" {
    var fixture: Ordered = undefined;
    // The placement carries the whole model past the eye and reverses which
    // blended draw is farthest. Sorting on the authored centre gives 1, 2, 0
    // here; sorting on the placed one gives 1, 0, 2. With the identity
    // placement the two are the same slice and neither can be told apart.
    try fixture.init(testing.allocator, zm.translation(0, 0, -100), &.{ null, null, null });
    defer fixture.world.deinit();

    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        fixture.world.placement,
        &.{},
        .{ 0, 0, 0 },
        seesEverything(),
        null,
    );
    try testing.expectEqualSlices(u32, &.{ 1, 0, 2 }, fixture.world.plan.ordered);
}

test "an instance record carries its draw's matrix" {
    var fixture: Ordered = undefined;
    const placement = zm.translation(0, 0, -100);
    try fixture.init(testing.allocator, placement, &.{ null, null, null });
    defer fixture.world.deinit();

    try fixture.world.plan.rebuild(fixture.world.meshes, null, placement, &.{}, .{ 0, 0, 0 }, seesEverything(), null);

    // Nothing is anchored, so every draw's matrix is the placement itself. A
    // record filled with the identity, or with a matrix belonging to another
    // draw, is only visible once the placement is not the identity.
    for (fixture.world.plan.instances) |instance| {
        try testing.expectEqual(gpu.mat4(placement), instance.model);
    }
}

test "a draw is sorted on its centre, not on the near face of its box" {
    const allocator = testing.allocator;

    // Two blended draws whose boxes order one way by centre and the other way
    // by their nearest corner. A wide box in front of a small one is exactly
    // the case the two disagree on, and equal-sized boxes never do.
    var wide = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 0, 0, 10 }) };
    var narrow = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 3 }), vertexAt(.{ 0, 0, 4 }) };
    var meshes = [_]gltf.importer.Mesh{ meshAt(&wide, 0), meshAt(&narrow, 1) };
    var materials = [_]res.MaterialInfo{ material(.blend), material(.blend) };
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
    const registrations = [_]?u32{ null, null };

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
    });
    defer world.deinit();

    try world.plan.rebuild(world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 0 }, seesEverything(), null);
    // By centre the wide box sits at 5 and the narrow one at 3.5, so the wide
    // one is farther and is drawn first. By nearest corner it would be 0
    // against 3, and the order would be the other way round.
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, world.plan.ordered);
}

test "a mesh naming a material the model does not have is refused" {
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{meshAt(&vertices, 3)};
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    try testing.expectError(error.MaterialIndexOutOfRange, lenore.World.init(
        testing.allocator,
        &model,
        &resident,
        &registrations,
        .{ .capacity = capacity },
    ));

    // Exactly one past the last material, which is the only index that tells
    // `>=` apart from `>`. The one above is far enough out that both refuse it.
    meshes[0].material = 1;
    try testing.expectError(error.MaterialIndexOutOfRange, lenore.World.init(
        testing.allocator,
        &model,
        &resident,
        &registrations,
        .{ .capacity = capacity },
    ));
}

test "an anchored mesh with no animator to resolve it is refused" {
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{meshAt(&vertices, 0)};
    meshes[0].anchor = 0;
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    try testing.expectError(error.AnchoredMeshWithoutAnimator, lenore.World.init(
        testing.allocator,
        &model,
        &resident,
        &registrations,
        .{ .capacity = capacity },
    ));
}

test "more draws than the frame's instance ring holds is refused" {
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes: [3]gltf.importer.Mesh = @splat(meshAt(&vertices, 0));
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a, &mesh_a };
    const registrations = [_]?u32{ null, null, null };

    try testing.expectError(error.InstanceCapacityExceeded, lenore.World.init(
        testing.allocator,
        &model,
        &resident,
        &registrations,
        // Two slots for three draws. One less than the count, not zero, so a
        // check written as `> 0` would not catch it either.
        .{ .capacity = .{ .instances = 2, .joints = 16 } },
    ));
}

test "a resident mesh list of the wrong length is refused" {
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{ meshAt(&vertices, 0), meshAt(&vertices, 0) };
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const short = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{ null, null };

    try testing.expectError(error.MeshCountMismatch, lenore.World.init(
        testing.allocator,
        &model,
        &short,
        &registrations,
        .{ .capacity = capacity },
    ));
}

// A skinned draw and a morphed template, which the fixtures above have neither
// of. Without one the whole skin path of `World.init` is uncovered rather than
// weakly covered: the joint bound, the empty skin, and the teardown counters
// that only matter when init fails part way.
const Skinned = struct {
    skeleton: res.SkeletonTemplate,
    skins: [1]gltf.importer.Skin,
    vertices: [2]res.Vertex3D,
    meshes: [1]gltf.importer.Mesh,
    materials: [1]res.MaterialInfo,
    morph_templates: [1]res.MorphTemplate,
    model: gltf.importer.Model,

    const Shape = struct {
        // The joint index every vertex carries. Two joints exist, so 2 is the
        // first that is out of range.
        joint: u16 = 0,
        // A skeleton with no joints at all, which is a skin that cannot pose
        // anything.
        jointless: bool = false,
    };

    fn build(self: *Skinned, allocator: std.mem.Allocator, shape: Shape) !void {
        const joint_slot = [_]u16{ 0, 1 };
        const inverse_bind = [_]zm.Mat{ zm.identity(), zm.identity() };
        self.skeleton = try .init(allocator, .{
            .slot_parent = &.{ res.no_parent, 0 },
            .slot_prefix = &.{ zm.identity(), zm.identity() },
            .bind_translations = &.{ zm.f32x4(0, 0, 0, 1), zm.f32x4(0, 1, 0, 1) },
            .bind_rotations = &.{ zm.f32x4(0, 0, 0, 1), zm.f32x4(0, 0, 0, 1) },
            .bind_scales = &.{ zm.f32x4s(1), zm.f32x4s(1) },
            .inverse_bind = if (shape.jointless) &.{} else &inverse_bind,
            .joint_slot = if (shape.jointless) &.{} else &joint_slot,
        });
        errdefer self.skeleton.deinit(allocator);

        self.skins = .{.{ .skeleton = self.skeleton, .clips = &.{}, .prefix_links = &.{} }};
        self.vertices = .{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
        for (&self.vertices) |*vertex| {
            vertex.joints = @splat(shape.joint);
            vertex.weights = .{ 1, 0, 0, 0 };
        }

        self.meshes = .{meshAt(&self.vertices, 0)};
        self.meshes[0].streams.skinned = true;
        // The document's skin index, which is deliberately not the position of
        // the skin in the imported slice.
        // The run has to match the skeleton the fixture built: a jointless one
        // is what `EmptySkin` is about, and claiming two joints of it would be
        // refused a step earlier for a different reason.
        self.meshes[0].skin = .{
            .skeleton = 0,
            .joint_offset = 0,
            .joint_count = if (shape.jointless) 0 else 2,
        };
        self.materials = .{material(.@"opaque")};

        const defaults = try allocator.alloc(f32, 2);
        defaults[0] = 0;
        defaults[1] = 0;
        self.morph_templates = .{try .init(allocator, .{ .defaults = defaults, .clips = &.{} })};

        self.model = .{
            .meshes = &self.meshes,
            .materials = &self.materials,
            .images = &.{},
            .lights = &.{},
            .skins = &self.skins,
            .node_animation = null,
            .morph_templates = &self.morph_templates,
        };
    }

    fn deinit(self: *Skinned, allocator: std.mem.Allocator) void {
        self.morph_templates[0].deinit(allocator);
        self.skeleton.deinit(allocator);
    }

    fn open(self: *Skinned, allocator: std.mem.Allocator) !lenore.World {
        const resident = [_]*const gpu.Mesh{&mesh_a};
        const registrations = [_]?u32{null};
        return lenore.World.init(allocator, &self.model, &resident, &registrations, .{
            .capacity = capacity,
        });
    }
};

test "a skinned draw takes joint slots and is found by its document index" {
    const allocator = testing.allocator;
    var fixture: Skinned = undefined;
    try fixture.build(allocator, .{});
    defer fixture.deinit(allocator);

    var world = try fixture.open(allocator);
    defer world.deinit();

    try testing.expectEqual(@as(u32, 2), world.joint_total);
    const placed = world.skin_of_mesh[0] orelse return error.TestExpectedSkin;
    try testing.expectEqual(@as(u32, 0), placed.skeleton);
    try testing.expectEqual(@as(u32, 0), placed.joint_offset);
    try testing.expectEqual(@as(u32, 2), placed.joint_count);
    // A morph template exists, so something in this world can move.
    try testing.expectEqual(true, world.castersMove());
}

test "a joint index one past the skin's last is refused" {
    const allocator = testing.allocator;

    // Exactly at the bound. The shader has no check of its own, so this is the
    // only thing between an asset and a read past the joint array.
    var over: Skinned = undefined;
    try over.build(allocator, .{ .joint = 2 });
    defer over.deinit(allocator);
    try testing.expectError(error.JointIndexOutOfRange, over.open(allocator));

    // And the last valid one is accepted, so the check is not simply refusing
    // everything.
    var last: Skinned = undefined;
    try last.build(allocator, .{ .joint = 1 });
    defer last.deinit(allocator);
    var world = try last.open(allocator);
    world.deinit();
}

test "a skin with no joints is refused" {
    const allocator = testing.allocator;
    var fixture: Skinned = undefined;
    try fixture.build(allocator, .{ .jointless = true });
    defer fixture.deinit(allocator);

    try testing.expectError(error.EmptySkin, fixture.open(allocator));
}

test "a skinned mesh naming no skin is refused" {
    const allocator = testing.allocator;
    var fixture: Skinned = undefined;
    try fixture.build(allocator, .{});
    defer fixture.deinit(allocator);
    fixture.meshes[0].skin = null;

    try testing.expectError(error.SkinnedMeshWithoutSkin, fixture.open(allocator));
}

test "a skinned mesh naming a skeleton the document does not have is refused" {
    const allocator = testing.allocator;
    var fixture: Skinned = undefined;
    try fixture.build(allocator, .{});
    defer fixture.deinit(allocator);
    fixture.meshes[0].skin = .{ .skeleton = 9, .joint_offset = 0, .joint_count = 2 };

    try testing.expectError(error.SkinnedMeshWithoutSkin, fixture.open(allocator));
}

test "a failure at any point during init releases everything built before it" {
    const allocator = testing.allocator;
    var fixture: Skinned = undefined;
    try fixture.build(allocator, .{});
    defer fixture.deinit(allocator);

    // Every allocation in turn. What this catches is teardown reading the wrong
    // count: a pose built and not released leaks, and the testing allocator is
    // what reports it. The bound is above the number of allocations init makes,
    // so the last rounds all succeed.
    var fail_at: usize = 0;
    while (fail_at < 32) : (fail_at += 1) {
        var failing: std.testing.FailingAllocator = .init(allocator, .{ .fail_index = fail_at });
        if (fixture.open(failing.allocator())) |built| {
            var world = built;
            world.deinit();
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
}

// A skeleton of `joints` independent slots, one joint each.
fn skeletonWith(allocator: std.mem.Allocator, joints: usize) !res.SkeletonTemplate {
    const parents = try allocator.alloc(res.Slot, joints);
    defer allocator.free(parents);
    const prefixes = try allocator.alloc(zm.Mat, joints);
    defer allocator.free(prefixes);
    const translations = try allocator.alloc(zm.Vec, joints);
    defer allocator.free(translations);
    const rotations = try allocator.alloc(zm.Quat, joints);
    defer allocator.free(rotations);
    const scales = try allocator.alloc(zm.Vec, joints);
    defer allocator.free(scales);
    const inverse_bind = try allocator.alloc(zm.Mat, joints);
    defer allocator.free(inverse_bind);
    const joint_slot = try allocator.alloc(u16, joints);
    defer allocator.free(joint_slot);

    for (0..joints) |index| {
        parents[index] = res.no_parent;
        prefixes[index] = zm.identity();
        translations[index] = zm.f32x4(0, 0, 0, 1);
        rotations[index] = zm.f32x4(0, 0, 0, 1);
        scales[index] = zm.f32x4s(1);
        inverse_bind[index] = zm.identity();
        joint_slot[index] = @intCast(index);
    }
    return res.SkeletonTemplate.init(allocator, .{
        .slot_parent = parents,
        .slot_prefix = prefixes,
        .bind_translations = translations,
        .bind_rotations = rotations,
        .bind_scales = scales,
        .inverse_bind = inverse_bind,
        .joint_slot = joint_slot,
    });
}

test "each skin's joints land in the run the offsets gave it" {
    const allocator = testing.allocator;

    // Two skins of different sizes, so the second one's run does not start at
    // zero. With a single skin every offset is zero and the packing cannot be
    // told from writing everything to the front.
    var small = try skeletonWith(allocator, 2);
    defer small.deinit(allocator);
    var large = try skeletonWith(allocator, 3);
    defer large.deinit(allocator);

    var skins = [_]gltf.importer.Skin{
        .{ .skeleton = small, .clips = &.{}, .prefix_links = &.{} },
        .{ .skeleton = large, .clips = &.{}, .prefix_links = &.{} },
    };
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{ meshAt(&vertices, 0), meshAt(&vertices, 0) };
    for (&meshes, [_]u32{ 0, 1 }, [_]u32{ 2, 3 }) |*mesh, skeleton, joints| {
        mesh.streams.skinned = true;
        mesh.skin = .{ .skeleton = skeleton, .joint_offset = 0, .joint_count = joints };
    }
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &skins,
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
    const registrations = [_]?u32{ null, null };

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
    });
    defer world.deinit();

    try testing.expectEqual(@as(u32, 5), world.joint_total);
    try testing.expectEqual(@as(u32, 0), world.plan.joint_bases[0]);
    try testing.expectEqual(@as(u32, 2), world.plan.joint_bases[1]);

    // A value per joint that says which skin and which slot it came from, so a
    // run written to the wrong offset is identifiable rather than merely
    // different.
    for (world.skeletons, 0..) |*skin, skin_index| {
        for (skin.animator.pose.joint_transforms, 0..) |*joint, slot| {
            joint.* = zm.translation(@floatFromInt(skin_index + 1), @floatFromInt(slot), 0);
        }
    }
    // Poison, so a slot nothing writes is not mistaken for a slot written
    // correctly.
    for (world.joint_storage) |*joint| joint.* = gpu.mat4(zm.translation(-1, -1, -1));

    world.packJoints();

    for (0..2) |slot| {
        try testing.expectEqual(
            gpu.mat4(zm.translation(1, @floatFromInt(slot), 0)),
            world.joint_storage[slot],
        );
    }
    for (0..3) |slot| {
        try testing.expectEqual(
            gpu.mat4(zm.translation(2, @floatFromInt(slot), 0)),
            world.joint_storage[2 + slot],
        );
    }

    try testing.expectEqualSlices(gpu.frame_set.Joint, world.joint_storage[0..5], world.previous_joint_storage);
    const first_pose: [5]gpu.frame_set.Joint = world.joint_storage[0..5].*;
    world.skeletons[1].animator.pose.joint_transforms[0] = zm.translation(9, 8, 7);
    world.packJoints();
    try testing.expectEqualSlices(gpu.frame_set.Joint, &first_pose, world.previous_joint_storage);
    try testing.expectEqual(gpu.mat4(zm.translation(9, 8, 7)), world.joint_storage[2]);
}

// A rigid hierarchy of one slot, offset from the origin, with no clips. It is
// enough to resolve an anchor, which is what geometry needs to reach the world.
fn nodeTemplateAt(allocator: std.mem.Allocator, offset: f32) !res.NodeTemplate {
    const parent = try allocator.alloc(res.Slot, 1);
    parent[0] = res.no_parent;
    const prefix = try allocator.alloc(zm.Mat, 1);
    prefix[0] = zm.identity();
    const translations = try allocator.alloc(zm.Vec, 1);
    translations[0] = zm.f32x4(offset, 0, 0, 1);
    const rotations = try allocator.alloc(zm.Quat, 1);
    rotations[0] = zm.f32x4(0, 0, 0, 1);
    const scales = try allocator.alloc(zm.Vec, 1);
    scales[0] = zm.f32x4s(1);
    const locals = try allocator.alloc(zm.Mat, 1);
    locals[0] = zm.translation(offset, 0, 0);

    return res.NodeTemplate.init(allocator, .{
        .parent = parent,
        .prefix = prefix,
        .bind_translations = translations,
        .bind_rotations = rotations,
        .bind_scales = scales,
        .bind_local = locals,
        .clips = &.{},
        .animated_slots = &.{},
    });
}

test "an anchored draw is measured where its slot puts it" {
    const allocator = testing.allocator;

    var template = try nodeTemplateAt(allocator, 100);
    defer template.deinit(allocator);

    // The vertices are baked around the origin in the anchor's space. Unioning
    // them directly would report a box at the origin; through the anchor they
    // are a hundred units away, which is where the asset puts them.
    var vertices = [_]res.Vertex3D{ vertexAt(.{ -1, 0, 0 }), vertexAt(.{ 1, 0, 0 }) };
    var meshes = [_]gltf.importer.Mesh{meshAt(&vertices, 0)};
    meshes[0].anchor = 0;
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = &template,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
    });
    defer world.deinit();

    try testing.expectApproxEqAbs(@as(f32, 99), world.bounds.min[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 101), world.bounds.max[0], 1e-4);
    // A rigid animator exists, so the shadow map cannot be baked once and
    // reused even though this template has no clip to play.
    try testing.expectEqual(true, world.castersMove());
}

test "a skin that has a clip is playing one when the world opens" {
    const allocator = testing.allocator;

    var skeleton = try skeletonWith(allocator, 2);
    defer skeleton.deinit(allocator);

    const keys = try allocator.alloc(res.Keyframe(zm.Vec), 2);
    keys[0] = .{ .time = 0.0, .value = zm.f32x4(0, 0, 0, 0) };
    keys[1] = .{ .time = 2.0, .value = zm.f32x4(10, 0, 0, 0) };
    const channels = try allocator.alloc(res.AnimationChannel, 1);
    channels[0] = .{ .track = .{ .translation = .{ .keys = keys } }, .target_slot = 0 };
    var clips = [_]res.Animation{try .init(allocator, channels, "slide")};
    defer clips[0].deinit(allocator);

    var skins = [_]gltf.importer.Skin{.{ .skeleton = skeleton, .clips = &clips, .prefix_links = &.{} }};
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{meshAt(&vertices, 0)};
    meshes[0].streams.skinned = true;
    meshes[0].skin = .{ .skeleton = 0, .joint_offset = 0, .joint_count = 2 };
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &skins,
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
    });
    defer world.deinit();

    // A skin left unstarted holds its bind pose forever, which looks exactly
    // like a document with no animation in it.
    try testing.expectEqual(@as(?u16, 0), world.skeletons[0].animator.active_clip);
    // Nothing else in this model can move, so the skin is the only thing that
    // can make this true.
    try testing.expectEqual(true, world.castersMove());
    try testing.expectEqual(@as(usize, 1), world.clipCount());
    try testing.expectEqual(@as(?u16, 0), world.activeClip());
}

test "a world opened with no clip holds the bind pose" {
    const allocator = testing.allocator;

    var template = try nodeTemplateAt(allocator, 0);
    defer template.deinit(allocator);

    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{meshAt(&vertices, 0)};
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = &template,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
        .clip = null,
    });
    defer world.deinit();

    try testing.expectEqual(@as(?u16, null), world.activeClip());
}

test "switching a clip moves the skin and the rigid hierarchy together" {
    const allocator = testing.allocator;

    // Two document animations, present in both clip lists because each list
    // holds one entry per animation in the document. Switching one animator
    // and not the other is the state this replaces.
    var skeleton = try skeletonWith(allocator, 2);
    defer skeleton.deinit(allocator);

    var clips: [2]res.Animation = undefined;
    for (&clips, 0..) |*clip, index| {
        const keys = try allocator.alloc(res.Keyframe(zm.Vec), 2);
        keys[0] = .{ .time = 0.0, .value = zm.f32x4(0, 0, 0, 0) };
        keys[1] = .{ .time = 2.0, .value = zm.f32x4(@floatFromInt(index + 1), 0, 0, 0) };
        const channels = try allocator.alloc(res.AnimationChannel, 1);
        channels[0] = .{ .track = .{ .translation = .{ .keys = keys } }, .target_slot = 0 };
        clip.* = try .init(allocator, channels, "clip");
    }
    defer for (&clips) |*clip| clip.deinit(allocator);

    var skins = [_]gltf.importer.Skin{.{ .skeleton = skeleton, .clips = &clips, .prefix_links = &.{} }};
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{meshAt(&vertices, 0)};
    meshes[0].streams.skinned = true;
    meshes[0].skin = .{ .skeleton = 0, .joint_offset = 0, .joint_count = 2 };
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &skins,
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
        // Not zero, so a world that ignored the option and started the first
        // clip regardless would be visible here.
        .clip = 1,
    });
    defer world.deinit();

    try testing.expectEqual(@as(usize, 2), world.clipCount());
    try testing.expectEqual(@as(?u16, 1), world.activeClip());

    try testing.expectEqual(@as(usize, 1), try world.playClip(0));
    try testing.expectEqual(@as(?u16, 0), world.skeletons[0].animator.active_clip);

    // An index past what the document holds starts nothing rather than
    // failing: a caller cycling clips should not have to know the count twice.
    try testing.expectEqual(@as(usize, 0), try world.playClip(5));
}

test "a registration list of the wrong length is refused" {
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{ meshAt(&vertices, 0), meshAt(&vertices, 0) };
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
    // The right number of meshes and the wrong number of registrations, so the
    // two length checks cannot stand in for one another.
    const registrations = [_]?u32{null};

    try testing.expectError(error.MeshCountMismatch, lenore.World.init(
        testing.allocator,
        &model,
        &resident,
        &registrations,
        .{ .capacity = capacity },
    ));
}

test "a model with no geometry is refused" {
    var model: gltf.importer.Model = .{
        .meshes = &.{},
        .materials = &.{},
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };

    try testing.expectError(error.NoGeometry, lenore.World.init(
        testing.allocator,
        &model,
        &.{},
        &.{},
        .{ .capacity = capacity },
    ));
}

test "a mesh outside the frustum is ordered behind the visible ones" {
    var fixture: Ordered = undefined;
    try fixture.init(testing.allocator, zm.identity(), &.{ null, null, null });
    defer fixture.world.deinit();

    // The solid mesh is the far one, so what survives is the two blended ones
    // and the visible half opens with no solid batch at all.
    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        zm.identity(),
        &.{},
        .{ 0, 0, 0 },
        seesNearHalf(),
        null,
    );

    // Farthest of the two visible first, then the culled solid behind them.
    try testing.expectEqualSlices(u32, &.{ 2, 0, 1 }, fixture.world.plan.ordered);
    // Every mesh names its own material, so each is a batch of its own and the
    // count is two rather than the two draws it happens to equal here.
    try testing.expectEqual(@as(usize, 2), fixture.world.plan.visible_records);
    try testing.expectEqual(@as(usize, 3), fixture.world.plan.records.len);
}

test "a morphed mesh is not culled" {
    // A registration is what says the morph pass writes this mesh, and a morphed
    // mesh's bounds describe its base shape while its vertices have left it.
    var fixture: Ordered = undefined;
    try fixture.init(testing.allocator, zm.identity(), &.{ null, 1, null });
    defer fixture.world.deinit();

    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        zm.identity(),
        &.{},
        .{ 0, 0, 0 },
        seesNearHalf(),
        null,
    );

    // The same view that culled mesh 1 in the test above leaves it visible, and
    // it is solid, so it leads the list.
    try testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, fixture.world.plan.ordered);
    try testing.expectEqual(@as(usize, 3), fixture.world.plan.visible_records);
}

// One joint at the origin, which is all a skinned mesh needs to exist. The pose
// is never advanced here: what is under test is that a skinned mesh is exempt
// from culling, not where skinning puts it.
const OneJoint = struct {
    skins: [1]gltf.importer.Skin,
    meshes: [1]gltf.importer.Mesh,
    materials: [1]res.MaterialInfo,
    vertices: [2]res.Vertex3D,
    model: gltf.importer.Model,
    world: lenore.World,

    fn init(self: *OneJoint, allocator: std.mem.Allocator) !void {
        const template: res.SkeletonTemplate = try .init(allocator, .{
            .slot_parent = &.{res.no_parent},
            .slot_prefix = &.{zm.identity()},
            .bind_translations = &.{zm.f32x4(0, 0, 0, 1)},
            .bind_rotations = &.{zm.qidentity()},
            .bind_scales = &.{zm.f32x4(1, 1, 1, 0)},
            .inverse_bind = &.{zm.identity()},
            .joint_slot = &.{0},
        });
        self.skins = .{.{ .skeleton = template, .clips = &.{}, .prefix_links = &.{} }};

        // Far beyond the near view, which is what makes the exemption visible.
        self.vertices = .{ vertexAt(.{ 0, 0, 40 }), vertexAt(.{ 0, 0, 42 }) };
        self.materials = .{material(.@"opaque")};
        self.meshes = .{meshAt(&self.vertices, 0)};
        self.meshes[0].streams = .{ .skinned = true };
        // One joint, which is what the template above declares.
        self.meshes[0].skin = .{ .skeleton = 0, .joint_offset = 0, .joint_count = 1 };
        self.model = .{
            .meshes = &self.meshes,
            .materials = &self.materials,
            .images = &.{},
            .lights = &.{},
            .skins = &self.skins,
            .node_animation = null,
            .morph_templates = &.{},
        };

        const resident = [_]*const gpu.Mesh{&mesh_a};
        self.world = try lenore.World.init(
            allocator,
            &self.model,
            &resident,
            &.{null},
            .{ .capacity = capacity, .placement = zm.identity() },
        );
    }

    // The world owns the animator it built from the template; the template
    // itself belongs to the model, which here is this fixture.
    fn deinit(self: *OneJoint, allocator: std.mem.Allocator) void {
        self.world.deinit();
        self.skins[0].skeleton.deinit(allocator);
    }
};

test "a skinned mesh is not culled" {
    // The bounds a skinned mesh carries are its bind pose and its vertices are
    // wherever the joints put them, so a frustum test on those bounds can only
    // be wrong. A false negative here is a limb that vanishes.
    var fixture: OneJoint = undefined;
    try fixture.init(testing.allocator);
    defer fixture.deinit(testing.allocator);

    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        zm.identity(),
        &.{},
        .{ 0, 0, 0 },
        seesNearHalf(),
        null,
    );

    try testing.expectEqual(@as(usize, 1), fixture.world.plan.visible_records);
    try testing.expect(!fixture.world.plan.cullable[0]);
}

test "the empty world is torn down by the same teardown as a built one" {
    // The allocator is the check: `deinit` frees fourteen slices and releases
    // every animator, and this hands it a value where all of them are empty. A
    // field left `undefined` by the constructor, or one teardown frees twice,
    // is a leak or a double free reported here rather than a crash in an
    // application that drew no meshes.
    var world: lenore.World = .empty(testing.allocator);
    world.deinit();
}

test "the empty world plans no draws and moves no casters" {
    var world: lenore.World = .empty(testing.allocator);
    defer world.deinit();

    // Nothing animates, so a frame drawing this asks for no shadow bake after
    // the first. That is the whole of what the loop reads out of a world it was
    // given only to satisfy its own contract.
    try testing.expect(!world.castersMove());

    // `rebuild` over no meshes rather than a branch that skips it: the record
    // path a fullscreen application takes is the same one every other frame
    // takes, and this is where that stops being an assumption.
    try world.plan.rebuild(world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 0 }, zm.identity(), null);
    try testing.expectEqual(@as(usize, 0), world.plan.records.len);
    try testing.expectEqual(@as(usize, 0), world.plan.visible_records);
}

test "culling follows the material and the winding follows the instance matrix" {
    var vertices = [_][2]res.Vertex3D{
        .{ vertexAt(.{ 0, 0, 4 }), vertexAt(.{ 0, 0, 6 }) },
        .{ vertexAt(.{ 0, 0, 4 }), vertexAt(.{ 0, 0, 6 }) },
        .{ vertexAt(.{ 0, 0, 4 }), vertexAt(.{ 0, 0, 6 }) },
    };
    var materials = [_]res.MaterialInfo{ material(.@"opaque"), material(.@"opaque") };
    materials[1].rendering.double_sided = true;

    var meshes = [_]gltf.importer.Mesh{
        meshAt(&vertices[0], 0),
        meshAt(&vertices[1], 1),
        meshAt(&vertices[2], 0),
    };
    // A skinned draw whose joints could mirror a vertex without the instance
    // matrix saying so.
    meshes[2].skin = .{ .skeleton = 0, .joint_offset = 0, .joint_count = 2 };

    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a, &mesh_a };

    var world = try lenore.World.init(
        testing.allocator,
        &model,
        &resident,
        &.{ null, null, null },
        .{ .capacity = capacity, .placement = zm.identity() },
    );
    defer world.deinit();

    try testing.expectEqual(scene.FaceCulling.back, world.plan.candidates[0].face_culling);
    // Section 3.9.5: a double-sided material culls neither side.
    try testing.expectEqual(scene.FaceCulling.none, world.plan.candidates[1].face_culling);
    try testing.expectEqual(scene.FaceCulling.none, world.plan.candidates[2].face_culling);

    // An unmirrored placement leaves every draw wound the way glTF defines.
    try world.plan.rebuild(world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 0 }, seesEverything(), null);
    for (world.plan.candidates) |candidate|
        try testing.expectEqual(scene.FrontFace.counter_clockwise, candidate.front_face);

    // Section 3.7.4: a negative determinant is the other winding, and it is the
    // instance matrix that carries it here rather than anything in the mesh.
    try world.plan.rebuild(
        world.meshes,
        null,
        zm.scaling(-1, 1, 1),
        &.{},
        .{ 0, 0, 0 },
        seesEverything(),
        null,
    );
    for (world.plan.candidates) |candidate|
        try testing.expectEqual(scene.FrontFace.clockwise, candidate.front_face);
}

// A level of one solid mesh at the origin and a prop of two meshes, one solid
// and one blended, each with a material of its own.
const WithProp = struct {
    world: lenore.World,
    level_vertices: [2]res.Vertex3D,
    prop_vertices: [2][2]res.Vertex3D,
    level_meshes: [1]gltf.importer.Mesh,
    prop_meshes: [2]gltf.importer.Mesh,
    level_materials: [1]res.MaterialInfo,
    prop_materials: [2]res.MaterialInfo,
    level: gltf.importer.Model,
    prop: gltf.importer.Model,

    fn init(self: *WithProp, allocator: std.mem.Allocator) !void {
        return self.initCopies(allocator, 1);
    }

    fn initCopies(self: *WithProp, allocator: std.mem.Allocator, copies: u32) !void {
        self.level_vertices = .{ vertexAt(.{ -1, -1, -1 }), vertexAt(.{ 1, 1, 1 }) };
        self.prop_vertices = .{
            .{ vertexAt(.{ -0.1, -0.1, -0.1 }), vertexAt(.{ 0.1, 0.1, 0.1 }) },
            .{ vertexAt(.{ -0.1, -0.1, 0.2 }), vertexAt(.{ 0.1, 0.1, 0.4 }) },
        };
        self.level_meshes = .{meshAt(&self.level_vertices, 0)};
        self.prop_meshes = .{
            meshAt(&self.prop_vertices[0], 1),
            meshAt(&self.prop_vertices[1], 0),
        };
        self.level_materials = .{material(.@"opaque")};
        self.prop_materials = .{ material(.blend), material(.@"opaque") };
        self.level = .{
            .meshes = &self.level_meshes,
            .materials = &self.level_materials,
            .images = &.{},
            .lights = &.{},
            .skins = &.{},
            .node_animation = null,
            .morph_templates = &.{},
        };
        self.prop = self.level;
        self.prop.meshes = &self.prop_meshes;
        self.prop.materials = &self.prop_materials;

        const level_resident = [_]*const gpu.Mesh{&mesh_a};
        const prop_resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
        self.world = try lenore.World.init(allocator, &self.level, &level_resident, &.{null}, .{
            .capacity = capacity,
            .props = &.{.{ .model = &self.prop, .meshes = &prop_resident, .instances = copies }},
        });
    }

    fn rebuild(self: *WithProp) !void {
        try self.world.plan.rebuild(
            self.world.meshes,
            null,
            self.world.placement,
            self.world.prop_placements,
            .{ 0, 0, 0 },
            seesEverything(),
            null,
        );
    }

    // Whether any draw in `run` is among what the plan records.
    fn records(self: *const WithProp, run: lenore.world.DrawPlan.Run) bool {
        for (self.world.plan.ordered) |draw| {
            if (draw >= run.first and draw < run.first + run.count) return true;
        }
        return false;
    }
};

test "a prop's draws follow the level's and its materials follow the level's table" {
    var fixture: WithProp = undefined;
    try fixture.init(testing.allocator);
    defer fixture.world.deinit();

    const plan = &fixture.world.plan;
    try testing.expectEqual(@as(usize, 3), plan.candidates.len);
    try testing.expectEqual(@as(usize, 1), plan.prop_runs.len);
    try testing.expectEqual(@as(u32, 1), plan.prop_runs[0].first);
    try testing.expectEqual(@as(u32, 2), plan.prop_runs[0].count);
    // The level has one material, so the prop's local 1 and 0 are 2 and 1.
    try testing.expectEqual(@as(u32, 0), plan.candidates[0].material);
    try testing.expectEqual(@as(u32, 2), plan.candidates[1].material);
    try testing.expectEqual(@as(u32, 1), plan.candidates[2].material);
    // The layer comes from the prop's own table and not from the index it was
    // moved to: the level's material 0 is solid, the prop's local 0 blends.
    try testing.expectEqual(scene.Layer.solid, plan.keys[1].layer);
    try testing.expectEqual(scene.Layer.blended, plan.keys[2].layer);
    // The level's extent alone.
    try testing.expectEqual(res.Vec3{ -1, -1, -1 }, fixture.world.bounds.min);
    try testing.expectEqual(res.Vec3{ 1, 1, 1 }, fixture.world.bounds.max);
}

test "a prop is drawn at the matrix placed for it, and the level is not" {
    var fixture: WithProp = undefined;
    try fixture.init(testing.allocator);
    defer fixture.world.deinit();

    const held = zm.mul(zm.rotationY(0.5), zm.translation(0, 0, 7));
    try fixture.world.placeProp(0, 0, held);
    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        fixture.world.placement,
        fixture.world.prop_placements,
        .{ 0, 0, 0 },
        seesEverything(),
        null,
    );

    // Matched through the material index, which is unique per draw here, so
    // the check does not depend on the order the ring was packed in.
    try testing.expectEqual(@as(usize, 3), fixture.world.plan.ordered.len);
    for (fixture.world.plan.instances[0..fixture.world.plan.ordered.len]) |instance| {
        const expected = if (instance.material_index == 0) zm.identity() else held;
        try testing.expectEqual(gpu.mat4(expected), instance.model);
    }
}

test "a prop is culled through its placement" {
    var fixture: WithProp = undefined;
    try fixture.init(testing.allocator);
    defer fixture.world.deinit();

    // `seesNearHalf` ends at z 12. Beyond it the prop is behind the visible
    // prefix, and in front of it the prop is in it.
    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 50));
    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        fixture.world.placement,
        fixture.world.prop_placements,
        .{ 0, 0, 0 },
        seesNearHalf(),
        null,
    );
    try testing.expect(!fixture.world.plan.keys[1].visible);
    try testing.expect(!fixture.world.plan.keys[2].visible);

    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 5));
    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        fixture.world.placement,
        fixture.world.prop_placements,
        .{ 0, 0, 0 },
        seesNearHalf(),
        null,
    );
    try testing.expect(fixture.world.plan.keys[1].visible);
    try testing.expect(fixture.world.plan.keys[2].visible);
}

test "a prop counts as a moving caster only in the frame it moved" {
    var fixture: WithProp = undefined;
    try fixture.init(testing.allocator);
    defer fixture.world.deinit();

    // Never dereferenced: nothing in this world is morphed, so neither the
    // weights nor the vertex sources ask the prepass anything.
    var morph_pass: gpu.morph.MorphPass = undefined;
    const time: lenore.FrameTime = .{ .elapsed_ns = 0, .interval_ns = 0, .delta = 0, .index = 0 };

    _ = try fixture.world.update(&morph_pass, 0, time, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expect(!fixture.world.castersMove());

    // Placed before `update`, as a component's `update` hook does, and read
    // after it, where the shadow decision is taken.
    try fixture.world.placeProp(0, 0, zm.translation(1, 0, 0));
    _ = try fixture.world.update(&morph_pass, 1, time, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expect(fixture.world.castersMove());

    // The same matrix again is not a move.
    try fixture.world.placeProp(0, 0, zm.translation(1, 0, 0));
    _ = try fixture.world.update(&morph_pass, 0, time, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expect(!fixture.world.castersMove());
}

test "placing a prop that was not given is refused" {
    var fixture: WithProp = undefined;
    try fixture.init(testing.allocator);
    defer fixture.world.deinit();

    try testing.expectError(error.NoSuchProp, fixture.world.placeProp(1, 0, zm.identity()));
    try testing.expectError(error.NoSuchProp, fixture.world.hideProp(1, 0));
}

test "a prop's draws count against the instance capacity" {
    var fixture: WithProp = undefined;
    fixture.level_vertices = .{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    fixture.level_meshes = .{meshAt(&fixture.level_vertices, 0)};
    fixture.level_materials = .{material(.@"opaque")};
    fixture.level = .{
        .meshes = &fixture.level_meshes,
        .materials = &fixture.level_materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    fixture.prop_meshes = .{ meshAt(&fixture.level_vertices, 0), meshAt(&fixture.level_vertices, 0) };
    fixture.prop = fixture.level;
    fixture.prop.meshes = &fixture.prop_meshes;

    const prop_resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
    // One level mesh and two prop meshes against room for two.
    try testing.expectError(error.InstanceCapacityExceeded, lenore.World.init(
        testing.allocator,
        &fixture.level,
        &.{&mesh_a},
        &.{null},
        .{
            .capacity = .{ .instances = 2, .joints = 16 },
            .props = &.{.{ .model = &fixture.prop, .meshes = &prop_resident }},
        },
    ));
}

test "a prop that animates is refused" {
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes = [_]gltf.importer.Mesh{meshAt(&vertices, 0)};
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    try lenore.world.checkProp(&model);

    meshes[0].anchor = 0;
    try testing.expectError(error.PropNotRigid, lenore.world.checkProp(&model));
    meshes[0].anchor = null;

    meshes[0].material = 1;
    try testing.expectError(error.MaterialIndexOutOfRange, lenore.world.checkProp(&model));
    meshes[0].material = 0;

    model.meshes = &.{};
    try testing.expectError(error.PropWithoutGeometry, lenore.world.checkProp(&model));
}

// A rigid level and a skinned prop beside it: one skin of two independent
// joints, and one clip that slides the first joint ten metres along x over two
// seconds. The joints are roots with identity binds, so a joint matrix is the
// copy's placement times whatever the clip adds.
const SkinnedProp = struct {
    skeleton: res.SkeletonTemplate,
    clips: [1]res.Animation,
    skins: [1]gltf.importer.Skin,
    level_vertices: [2]res.Vertex3D,
    prop_vertices: [2]res.Vertex3D,
    level_meshes: [1]gltf.importer.Mesh,
    prop_meshes: [1]gltf.importer.Mesh,
    materials: [1]res.MaterialInfo,
    level: gltf.importer.Model,
    prop: gltf.importer.Model,

    fn build(self: *SkinnedProp, allocator: std.mem.Allocator) !void {
        self.skeleton = try skeletonWith(allocator, 2);
        errdefer self.skeleton.deinit(allocator);
        const keys = try allocator.alloc(res.Keyframe(zm.Vec), 2);
        keys[0] = .{ .time = 0.0, .value = zm.f32x4(0, 0, 0, 0) };
        keys[1] = .{ .time = 2.0, .value = zm.f32x4(10, 0, 0, 0) };
        const channels = try allocator.alloc(res.AnimationChannel, 1);
        channels[0] = .{ .track = .{ .translation = .{ .keys = keys } }, .target_slot = 0 };
        self.clips = .{try .init(allocator, channels, "slide")};

        self.skins = .{.{ .skeleton = self.skeleton, .clips = &self.clips, .prefix_links = &.{} }};
        self.level_vertices = .{ vertexAt(.{ -1, -1, -1 }), vertexAt(.{ 1, 1, 1 }) };
        self.prop_vertices = .{ vertexAt(.{ -0.1, 0, -0.1 }), vertexAt(.{ 0.1, 1, 0.1 }) };
        for (&self.prop_vertices) |*vertex| {
            vertex.joints = .{ 0, 1, 0, 0 };
            vertex.weights = .{ 0.5, 0.5, 0, 0 };
        }
        self.level_meshes = .{meshAt(&self.level_vertices, 0)};
        self.prop_meshes = .{meshAt(&self.prop_vertices, 0)};
        self.prop_meshes[0].streams.skinned = true;
        self.prop_meshes[0].skin = .{ .skeleton = 0, .joint_offset = 0, .joint_count = 2 };
        self.materials = .{material(.@"opaque")};
        self.level = .{
            .meshes = &self.level_meshes,
            .materials = &self.materials,
            .images = &.{},
            .lights = &.{},
            .skins = &.{},
            .node_animation = null,
            .morph_templates = &.{},
        };
        self.prop = self.level;
        self.prop.meshes = &self.prop_meshes;
        self.prop.skins = &self.skins;
    }

    fn deinit(self: *SkinnedProp, allocator: std.mem.Allocator) void {
        self.clips[0].deinit(allocator);
        self.skeleton.deinit(allocator);
    }

    fn open(self: *SkinnedProp, allocator: std.mem.Allocator, copies: u32) !lenore.World {
        return lenore.World.init(allocator, &self.level, &.{&mesh_a}, &.{null}, .{
            .capacity = capacity,
            .props = &.{.{ .model = &self.prop, .meshes = &.{&mesh_a}, .instances = copies }},
        });
    }
};

fn rebuildFrom(world: *lenore.World, eye: res.Vec3) !void {
    try world.plan.rebuild(world.meshes, null, world.placement, world.prop_placements, eye, seesEverything(), null);
}

// The draw of one copy of the fixture's prop, whose model is a single mesh.
fn copyDraw(world: *const lenore.World, copy: usize) u32 {
    return world.plan.prop_runs[copy].first;
}

// The instance record the plan packed for `draw`, wherever the ordering put it.
fn instanceOf(world: *const lenore.World, draw: u32) ?gpu.frame_set.Instance {
    for (world.plan.ordered, world.plan.instances[0..world.plan.ordered.len]) |ordered, instance| {
        if (ordered == draw) return instance;
    }
    return null;
}

test "a skinned prop is accepted, and every copy holds a skeleton of its own" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    try lenore.world.checkProp(&fixture.prop);

    var world = try fixture.open(allocator, 2);
    defer world.deinit();

    try testing.expectEqual(@as(usize, 2), world.prop_skeletons.len);
    // Two copies of a two-joint skin, and nothing skinned in the level.
    try testing.expectEqual(@as(u32, 4), world.joint_total);
    try testing.expect(world.plan.joint_bases[copyDraw(&world, 0)] != world.plan.joint_bases[copyDraw(&world, 1)]);
    // The bind pose's box is not where a posed copy is, so it is never culled.
    try testing.expect(!world.plan.cullable[copyDraw(&world, 0)]);
    try testing.expectEqual(@as(usize, 1), try world.propClipCount(0));
}

test "the draws of one skin read one run of its joints" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    // One skin drawn once per material, as a character is.
    var meshes = [_]gltf.importer.Mesh{ fixture.prop_meshes[0], fixture.prop_meshes[0] };
    fixture.prop.meshes = &meshes;
    var world = try lenore.World.init(allocator, &fixture.level, &.{&mesh_a}, &.{null}, .{
        .capacity = capacity,
        .props = &.{.{ .model = &fixture.prop, .meshes = &.{ &mesh_a, &mesh_a }, .instances = 2 }},
    });
    defer world.deinit();

    // Two copies of a two-joint skeleton, whatever the draws of each.
    try testing.expectEqual(@as(u32, 4), world.joint_total);
    for (world.plan.prop_runs) |run| {
        const bases = world.plan.joint_bases[run.first..][0..run.count];
        try testing.expectEqual(bases[0], bases[1]);
    }
    const second = world.plan.joint_bases[world.plan.prop_runs[1].first];
    try testing.expect(world.plan.joint_bases[world.plan.prop_runs[0].first] != second);

    const placed = zm.translation(3, 0, 5);
    try world.placeProp(0, 1, placed);
    world.poseProps(0);
    world.packJoints();
    try testing.expectEqual(gpu.mat4(placed), world.joint_storage[second]);
    try testing.expectEqual(gpu.mat4(placed), world.joint_storage[second + 1]);
}

test "skins of one skeleton read their own runs of its one upload" {
    const allocator = testing.allocator;

    var skeleton = try skeletonWith(allocator, 5);
    defer skeleton.deinit(allocator);
    var skins = [_]gltf.importer.Skin{.{ .skeleton = skeleton, .clips = &.{}, .prefix_links = &.{} }};
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    // Two skins laid end to end in the skeleton, the first drawn twice.
    var meshes = [_]gltf.importer.Mesh{ meshAt(&vertices, 0), meshAt(&vertices, 0), meshAt(&vertices, 0) };
    for (&meshes, [_]u32{ 0, 2, 0 }, [_]u32{ 2, 3, 2 }) |*mesh, offset, joints| {
        mesh.streams.skinned = true;
        mesh.skin = .{ .skeleton = 0, .joint_offset = offset, .joint_count = joints };
    }
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &skins,
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a, &mesh_a };
    const registrations = [_]?u32{ null, null, null };

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
    });
    defer world.deinit();

    try testing.expectEqual(@as(u32, 5), world.joint_total);
    try testing.expectEqualSlices(u32, &.{ 0, 2, 0 }, world.plan.joint_bases);

    for (world.skeletons[0].animator.pose.joint_transforms, 0..) |*joint, slot|
        joint.* = zm.translation(@floatFromInt(slot), 0, 0);
    world.packJoints();
    for (0..5) |slot| try testing.expectEqual(
        gpu.mat4(zm.translation(@floatFromInt(slot), 0, 0)),
        world.joint_storage[slot],
    );
}

test "a skinned copy is carried to its placement in its joints, under an identity instance" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    var world = try fixture.open(allocator, 2);
    defer world.deinit();

    const placed = zm.translation(3, 0, 5);
    try world.placeProp(0, 0, placed);
    world.poseProps(0);
    try rebuildFrom(&world, .{ 0, 0, 0 });
    world.packJoints();

    const shown = copyDraw(&world, 0);
    const base = world.plan.joint_bases[shown];
    try testing.expectEqual(gpu.mat4(placed), world.joint_storage[base]);
    try testing.expectEqual(gpu.mat4(placed), world.joint_storage[base + 1]);
    const instance = instanceOf(&world, shown) orelse return error.TestExpectedInstance;
    try testing.expectEqual(gpu.mat4(zm.identity()), instance.model);

    // The other copy was never placed: not posed, not recorded.
    const hidden = copyDraw(&world, 1);
    try testing.expectEqual(gpu.mat4(zm.identity()), world.joint_storage[world.plan.joint_bases[hidden]]);
    try testing.expectEqual(@as(?gpu.frame_set.Instance, null), instanceOf(&world, hidden));
}

test "a skinned copy is ordered where it stands, not where it was modelled" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    var world = try fixture.open(allocator, 2);
    defer world.deinit();

    try world.placeProp(0, 0, zm.translation(0, 0, 50));
    try world.placeProp(0, 1, zm.translation(0, 0, 5));
    try rebuildFrom(&world, .{ 0, 0, 0 });

    const far = world.plan.keys[copyDraw(&world, 0)].depth;
    const near = world.plan.keys[copyDraw(&world, 1)].depth;
    try testing.expect(far > near);
}

test "a clip plays on one copy alone, and only while that copy is shown" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    var world = try fixture.open(allocator, 2);
    defer world.deinit();

    try world.placeProp(0, 0, zm.translation(3, 0, 5));
    try world.placeProp(0, 1, zm.translation(-3, 0, 5));
    // Nothing plays yet, and a placement already counted is not a move.
    try testing.expect(!world.castersMove());

    try world.playPropClip(0, 0, 0, .loop);
    world.poseProps(1.0);
    world.packJoints();
    try testing.expectEqual(@as(?u16, 0), world.prop_skeletons[0].animator.active_clip);
    try testing.expectEqual(@as(?u16, null), world.prop_skeletons[1].animator.active_clip);
    // Half way through the slide, from where the copy stands.
    const playing = world.joint_storage[world.plan.joint_bases[copyDraw(&world, 0)]];
    try testing.expectApproxEqAbs(@as(f32, 8), playing[3][0], 1e-4);
    const still = world.joint_storage[world.plan.joint_bases[copyDraw(&world, 1)]];
    try testing.expectEqual(gpu.mat4(zm.translation(-3, 0, 5)), still);
    try testing.expect(world.castersMove());

    // Hidden, the copy's clip waits where it was.
    try world.hideProp(0, 0);
    world.poseProps(0.5);
    try testing.expectApproxEqAbs(@as(f32, 1.0), world.prop_skeletons[0].animator.elapsed, 1e-6);

    try world.placeProp(0, 0, zm.translation(3, 0, 5));
    try world.stopPropClip(0, 0);
    world.props_moved = false;
    world.props_moved_in_frame = false;
    try testing.expect(!world.castersMove());
}

test "a prop clip played once finishes on its last key while a looping copy goes on" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    var world = try fixture.open(allocator, 2);
    defer world.deinit();

    try world.placeProp(0, 0, zm.translation(3, 0, 5));
    try world.placeProp(0, 1, zm.translation(-3, 0, 5));
    try world.playPropClip(0, 0, 0, .once);
    try world.playPropClip(0, 1, 0, .loop);
    world.poseProps(1.5);
    try testing.expect(!try world.propClipFinished(0, 0));

    // Past the two-second slide: the once copy holds its end, ten metres on
    // from where it stands, and the looping one is back near its start.
    world.poseProps(1.0);
    world.packJoints();
    try testing.expect(try world.propClipFinished(0, 0));
    try testing.expect(!try world.propClipFinished(0, 1));
    const held = world.joint_storage[world.plan.joint_bases[copyDraw(&world, 0)]];
    try testing.expectApproxEqAbs(@as(f32, 13), held[3][0], 1e-4);
    const looped = world.joint_storage[world.plan.joint_bases[copyDraw(&world, 1)]];
    try testing.expectApproxEqAbs(@as(f32, -0.5), looped[3][0], 1e-4);
    try testing.expectError(error.NoSuchPropInstance, world.propClipFinished(0, 2));
}

test "a prop joint is where its copy stands, as the last pose left it" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    var world = try fixture.open(allocator, 2);
    defer world.deinit();

    // Half way through the slide the joint is five metres along +X from where
    // the copy stands.
    try world.placeProp(0, 0, zm.translation(3, 0, 5));
    try world.playPropClip(0, 0, 0, .loop);
    world.poseProps(1.0);
    const joint = try world.propJointTransform(0, 0, 0, 0);
    try testing.expectEqual(gpu.mat4(zm.translation(8, 0, 5)), gpu.mat4(joint));

    try testing.expectError(error.NoSuchSkeleton, world.propJointTransform(0, 0, 1, 0));
    try testing.expectError(error.JointIndexOutOfRange, world.propJointTransform(0, 0, 0, 2));
    try testing.expectError(error.NoSuchPropInstance, world.propJointTransform(0, 2, 0, 0));

    var rigid: WithProp = undefined;
    try rigid.init(allocator);
    defer rigid.world.deinit();
    try testing.expectError(error.PropNotSkinned, rigid.world.propJointTransform(0, 0, 0, 0));
}

test "a prop clip is refused on a rigid prop, and past a skinned prop's last" {
    const allocator = testing.allocator;
    var rigid: WithProp = undefined;
    try rigid.init(allocator);
    defer rigid.world.deinit();
    try testing.expectError(error.PropNotSkinned, rigid.world.playPropClip(0, 0, 0, .loop));
    try testing.expectError(error.PropNotSkinned, rigid.world.stopPropClip(0, 0));
    try testing.expectError(error.PropNotSkinned, rigid.world.propClipFinished(0, 0));
    try testing.expectEqual(@as(usize, 0), try rigid.world.propClipCount(0));

    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    var world = try fixture.open(allocator, 2);
    defer world.deinit();
    try testing.expectError(error.NoSuchClip, world.playPropClip(0, 0, 1, .loop));
    try testing.expectEqual(@as(?u16, null), world.prop_skeletons[0].animator.active_clip);
    try testing.expectError(error.NoSuchPropInstance, world.playPropClip(0, 2, 0, .loop));
    try testing.expectError(error.NoSuchProp, world.playPropClip(1, 0, 0, .loop));
    try testing.expectError(error.NoSuchProp, world.propClipCount(1));
}

test "a skinned prop is accepted beside a rigid template, and refused below an animated node" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);

    // The importer builds a rigid template for any animated node, the joints
    // of an animated skin among them, so every animated character has one.
    // Never dereferenced: nothing of a prop reads it.
    var template: res.NodeTemplate = undefined;
    fixture.prop.node_animation = &template;
    try lenore.world.checkProp(&fixture.prop);

    // A skeleton carried by an animated node needs the rigid animator a prop
    // does not get.
    var links = [_]gltf.importer.PrefixLink{.{ .slot = 0, .node_slot = 0 }};
    fixture.skins[0].prefix_links = &links;
    try testing.expectError(error.PropNotRigid, lenore.world.checkProp(&fixture.prop));
}

test "a skinned prop whose vertices name a joint past its skin is refused" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);
    fixture.prop_vertices[1].joints = .{ 2, 0, 0, 0 };
    try testing.expectError(error.JointIndexOutOfRange, fixture.open(allocator, 1));
}

test "a failure at any point while a skinned prop is built releases everything before it" {
    const allocator = testing.allocator;
    var fixture: SkinnedProp = undefined;
    try fixture.build(allocator);
    defer fixture.deinit(allocator);

    // As for the level's skins: the prop skeletons are counted as they are
    // built, and teardown has to follow that count. The bound is above the
    // number of allocations init makes, so the last rounds all succeed.
    var fail_at: usize = 0;
    while (fail_at < 48) : (fail_at += 1) {
        var failing: std.testing.FailingAllocator = .init(allocator, .{ .fail_index = fail_at });
        if (fixture.open(failing.allocator(), 2)) |built| {
            var world = built;
            world.deinit();
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
}

test "every copy of a prop is planned, and the copies share its materials" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 3);
    defer fixture.world.deinit();

    const plan = &fixture.world.plan;
    // One level draw and the prop's two, three times over.
    try testing.expectEqual(@as(usize, 7), plan.candidates.len);
    try testing.expectEqual(@as(usize, 3), plan.prop_runs.len);
    for (plan.prop_runs, 0..) |run, copy| {
        try testing.expectEqual(@as(u32, @intCast(1 + 2 * copy)), run.first);
        try testing.expectEqual(@as(u32, 2), run.count);
        // The prop's local 1 and 0 are 2 and 1 in every copy: its materials
        // follow the level's once.
        try testing.expectEqual(@as(u32, 2), plan.candidates[run.first].material);
        try testing.expectEqual(@as(u32, 1), plan.candidates[run.first + 1].material);
    }
}

test "a copy is recorded by no pass until it is placed" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 3);
    defer fixture.world.deinit();

    try fixture.rebuild();
    // The level's draw alone, and it is visible.
    try testing.expectEqual(@as(usize, 1), fixture.world.plan.ordered.len);
    try testing.expectEqual(@as(u32, 0), fixture.world.plan.ordered[0]);
    try testing.expectEqual(@as(usize, 1), fixture.world.plan.visible_records);

    try fixture.world.placeProp(0, 1, zm.translation(0, 0, 3));
    try fixture.rebuild();
    const runs = fixture.world.plan.prop_runs;
    try testing.expectEqual(@as(usize, 3), fixture.world.plan.ordered.len);
    try testing.expect(!fixture.records(runs[0]));
    try testing.expect(fixture.records(runs[1]));
    try testing.expect(!fixture.records(runs[2]));
    for (fixture.world.plan.instances[0..fixture.world.plan.ordered.len]) |instance| {
        const expected = if (instance.material_index == 0) zm.identity() else zm.translation(0, 0, 3);
        try testing.expectEqual(gpu.mat4(expected), instance.model);
    }
}

test "a hidden copy leaves the shadow bake as well as the camera" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 2);
    defer fixture.world.deinit();

    // Copy 0 out of view and copy 1 in it: both are recorded, copy 0 behind
    // the visible prefix where only the shadow bake reads it.
    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 50));
    try fixture.world.placeProp(0, 1, zm.translation(0, 0, 5));
    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        fixture.world.placement,
        fixture.world.prop_placements,
        .{ 0, 0, 0 },
        seesNearHalf(),
        null,
    );
    const keys = fixture.world.plan.keys;
    try testing.expectEqual(@as(usize, 5), fixture.world.plan.ordered.len);
    try testing.expect(!keys[1].visible and !keys[2].visible);
    try testing.expect(keys[3].visible and keys[4].visible);

    try fixture.world.hideProp(0, 0);
    try fixture.world.plan.rebuild(
        fixture.world.meshes,
        null,
        fixture.world.placement,
        fixture.world.prop_placements,
        .{ 0, 0, 0 },
        seesNearHalf(),
        null,
    );
    const runs = fixture.world.plan.prop_runs;
    try testing.expectEqual(@as(usize, 3), fixture.world.plan.ordered.len);
    try testing.expect(!fixture.records(runs[0]));
    try testing.expect(fixture.records(runs[1]));
}

test "hiding a copy is a move, and hiding a hidden one is not" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 2);
    defer fixture.world.deinit();

    var morph_pass: gpu.morph.MorphPass = undefined;
    const time: lenore.FrameTime = .{ .elapsed_ns = 0, .interval_ns = 0, .delta = 0, .index = 0 };

    try fixture.world.placeProp(0, 1, zm.identity());
    _ = try fixture.world.update(&morph_pass, 0, time, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expect(fixture.world.castersMove());

    try fixture.world.hideProp(0, 1);
    const state = try fixture.world.update(&morph_pass, 1, time, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expect(fixture.world.castersMove());
    // The frame hands the renderer the level's instance record only.
    try testing.expectEqual(@as(usize, 1), state.instances.len);

    try fixture.world.hideProp(0, 1);
    try fixture.world.hideProp(0, 0);
    _ = try fixture.world.update(&morph_pass, 0, time, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expect(!fixture.world.castersMove());
}

test "a copy past a prop's instances is refused" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 2);
    defer fixture.world.deinit();

    try fixture.world.placeProp(0, 1, zm.identity());
    try testing.expectError(error.NoSuchPropInstance, fixture.world.placeProp(0, 2, zm.identity()));
    try testing.expectError(error.NoSuchPropInstance, fixture.world.hideProp(0, 2));
}

test "a prop of no copies is never drawn" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 0);
    defer fixture.world.deinit();

    try testing.expectEqual(@as(usize, 1), fixture.world.plan.candidates.len);
    try testing.expectEqual(@as(usize, 0), fixture.world.plan.prop_runs.len);
    try testing.expectError(error.NoSuchPropInstance, fixture.world.placeProp(0, 0, zm.identity()));
    try fixture.rebuild();
    try testing.expectEqual(@as(usize, 1), fixture.world.plan.ordered.len);
}

test "every copy counts against the instance capacity" {
    var fixture: WithProp = undefined;
    // One level draw and two per copy: four copies are nine against room for
    // eight, three are seven.
    try testing.expectError(error.InstanceCapacityExceeded, fixture.initCopies(testing.allocator, 4));
    try fixture.initCopies(testing.allocator, 3);
    fixture.world.deinit();
}

test "first-frame motion uses each draw's current matrix" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 2);
    defer fixture.world.deinit();
    fixture.world.placement = zm.translation(3, 0, 0);
    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 4));
    try fixture.world.placeProp(0, 1, zm.translation(0, 0, 8));
    try fixture.rebuild();
    for (fixture.world.plan.instances[0..fixture.world.plan.ordered.len]) |instance|
        try testing.expectEqual(instance.model, instance.previous_model);
}

test "motion history follows draw indices when the sorted order changes" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 2);
    defer fixture.world.deinit();
    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 4));
    try fixture.world.placeProp(0, 1, zm.translation(0, 0, 8));
    try fixture.rebuild();
    var old: [5]gpu.Mat4 = undefined;
    var old_order: [5]u32 = undefined;
    @memcpy(&old_order, fixture.world.plan.ordered);
    for (fixture.world.plan.matrices, &old) |matrix, *saved| saved.* = gpu.mat4(matrix);
    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 12));
    try fixture.world.placeProp(0, 1, zm.translation(0, 0, 2));
    try fixture.rebuild();
    try testing.expect(!std.mem.eql(u32, &old_order, fixture.world.plan.ordered));
    for (fixture.world.plan.ordered, fixture.world.plan.instances[0..5]) |draw, instance| {
        try testing.expectEqual(old[draw], instance.previous_model);
        try testing.expectEqual(gpu.mat4(fixture.world.plan.matrices[draw]), instance.model);
    }
    try fixture.rebuild();
    for (fixture.world.plan.instances[0..5]) |instance|
        try testing.expectEqual(instance.model, instance.previous_model);
}

test "a hidden draw shown again starts motion at its new placement" {
    var fixture: WithProp = undefined;
    try fixture.initCopies(testing.allocator, 2);
    defer fixture.world.deinit();
    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 4));
    try fixture.world.placeProp(0, 1, zm.translation(0, 0, 8));
    try fixture.rebuild();
    try fixture.world.hideProp(0, 0);
    try fixture.rebuild();
    try fixture.world.placeProp(0, 0, zm.translation(0, 0, 12));
    try fixture.world.placeProp(0, 1, zm.translation(0, 0, 2));
    try fixture.rebuild();
    const shown = fixture.world.plan.prop_runs[0];
    const continuous = fixture.world.plan.prop_runs[1];
    for (fixture.world.plan.ordered, fixture.world.plan.instances[0..5]) |draw, instance| {
        if (draw >= shown.first and draw < shown.first + shown.count)
            try testing.expectEqual(instance.model, instance.previous_model);
        if (draw >= continuous.first and draw < continuous.first + continuous.count)
            try testing.expectEqual(gpu.mat4(zm.translation(0, 0, 8)), instance.previous_model);
    }
}

// Read for its two counts and its streams and nothing else: a streamed region
// checks ranges against the counts and refuses a skinned mesh, and nothing
// here draws. Every test sets it through `readyStreamedMesh`, so none depends
// on another having run first.
var streamed_mesh: gpu.Mesh = undefined;

// Six hundred indices over four hundred vertices, with no joint stream.
fn readyStreamedMesh() *const gpu.Mesh {
    streamed_mesh.index_count = 600;
    streamed_mesh.vertex_count = 400;
    streamed_mesh.streams = .{};
    return &streamed_mesh;
}

// A level of one solid mesh at the origin and one blended mesh in front of it,
// and a streamed region over `streamed_mesh` drawn with the level's third
// material, which is solid.
const WithStreamed = struct {
    world: lenore.World,
    vertices: [2][2]res.Vertex3D,
    meshes: [2]gltf.importer.Mesh,
    materials: [3]res.MaterialInfo,
    model: gltf.importer.Model,

    fn init(self: *WithStreamed, allocator: std.mem.Allocator, region_capacity: u32) !void {
        self.vertices = .{
            .{ vertexAt(.{ -1, -1, -1 }), vertexAt(.{ 1, 1, 1 }) },
            .{ vertexAt(.{ -1, -1, 4 }), vertexAt(.{ 1, 1, 6 }) },
        };
        self.meshes = .{ meshAt(&self.vertices[0], 0), meshAt(&self.vertices[1], 1) };
        self.materials = .{ material(.@"opaque"), material(.blend), material(.@"opaque") };
        self.model = .{
            .meshes = &self.meshes,
            .materials = &self.materials,
            .images = &.{},
            .lights = &.{},
            .skins = &.{},
            .node_animation = null,
            .morph_templates = &.{},
        };
        const resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
        self.world = try lenore.World.init(allocator, &self.model, &resident, &.{ null, null }, .{
            .capacity = capacity,
            .streamed = .{ .mesh = readyStreamedMesh(), .material = 2, .capacity = region_capacity },
        });
    }

    fn rebuild(self: *WithStreamed, view: zm.Mat, casters: ?zm.Mat) !void {
        try self.world.plan.rebuild(self.world.meshes, null, self.world.placement, &.{}, .{ 0, 0, 0 }, view, casters);
    }
};

// Six indices over four vertices starting at `first`, in a unit-wide box
// running along z from `near` to `far`, or from x 5 to 6 when `aside`.
fn streamedDraw(first: u32, near: f32, far: f32, aside: bool) lenore.world.StreamedDraw {
    const x: res.Vec3 = if (aside) .{ 5, 0, 0 } else .{ -1, 0, 0 };
    return .{
        .range = .{ .first_index = first, .index_count = 6, .vertex_offset = @intCast(first), .vertex_count = 4 },
        .bounds = .{ .min = x + res.Vec3{ 0, -1, near }, .max = x + res.Vec3{ 1, 1, far } },
    };
}

// The ranges of the first streamed batch the plan records, or none.
fn streamedRanges(plan: *const lenore.world.DrawPlan) []const gpu.renderer.DrawRange {
    for (plan.records) |record| {
        if (record.mesh == &streamed_mesh) return record.ranges;
    }
    return &.{};
}

// The cascade box of the tests below: the near half's square, from z 8.1 on.
fn castsFromEight() zm.Mat {
    return zm.mul(zm.translation(0, 0, -8), zm.orthographicLh(4, 4, 0.1, 1.0e6));
}

test "a failure while a region is built releases everything built before it" {
    // Every allocation in turn, as for a skinned world, with the region's four
    // last. The bound is above the number init makes, which the final round
    // succeeding confirms.
    var fail_at: usize = 0;
    var built = false;
    while (fail_at < 48) : (fail_at += 1) {
        var failing: std.testing.FailingAllocator = .init(testing.allocator, .{ .fail_index = fail_at });
        var fixture: WithStreamed = undefined;
        if (fixture.init(failing.allocator(), 16)) {
            fixture.world.deinit();
            built = true;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            built = false;
        }
    }
    try testing.expect(built);
}

test "a streamed region draws nothing until it is given a set" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 16);
    defer fixture.world.deinit();

    try fixture.rebuild(seesEverything(), null);
    const plan = &fixture.world.plan;
    // The level's two draws and nothing else, in the order a world without a
    // region records them: the solid one, which casts with no cascade given,
    // then the blended one, which never casts.
    try testing.expectEqual(@as(usize, 2), plan.records.len);
    for (plan.records) |record| try testing.expectEqual(@as(usize, 0), record.ranges.len);
    try testing.expectEqual(@as(u32, 0), plan.records[0].material_index);
    try testing.expectEqual(@as(u32, 1), plan.records[1].material_index);
    try testing.expectEqual(@as(usize, 2), plan.visible_records);
    try testing.expectEqual(@as(usize, 1), plan.caster_runs.visible);
    try testing.expectEqual(@as(usize, 0), plan.caster_runs.culled);
    // The region's one record is written all the same: identity, the
    // region's material.
    try testing.expectEqual(plan.ordered.len + 1, plan.instance_count);
    const shared = plan.instances[plan.ordered.len];
    try testing.expectEqual(gpu.mat4(zm.identity()), shared.model);
    try testing.expectEqual(gpu.mat4(zm.identity()), shared.previous_model);
    try testing.expectEqual(@as(u32, 2), shared.material_index);
}

test "streamed draws go to their half, casters first, and the plan they make is one the renderer takes" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 16);
    defer fixture.world.deinit();

    // One draw for each answer to the two tests: seen and casting, seen and
    // not, out of view and casting, neither. Given in an order none of them
    // is recorded in.
    const seen_only = streamedDraw(0, 4, 6, false);
    const seen_casting = streamedDraw(6, 9, 11, false);
    const neither = streamedDraw(12, 4, 6, true);
    const casting_only = streamedDraw(18, 30, 32, false);
    try fixture.world.setStreamed(&.{ seen_only, neither, casting_only, seen_casting });
    try fixture.rebuild(seesNearHalf(), castsFromEight());

    const plan = &fixture.world.plan;
    // Both level draws are in view and neither casts from z 8.1: the solid
    // one lies behind it and the blended one never casts. So the visible half
    // is the streamed casters, the streamed others, then the level's solid
    // and blended draws; the culled half is the streamed caster, then the
    // streamed draw that is neither.
    try testing.expectEqual(@as(usize, 6), plan.records.len);
    try testing.expectEqual(@as(usize, 4), plan.visible_records);
    try testing.expectEqual(@as(usize, 1), plan.caster_runs.visible);
    try testing.expectEqual(@as(usize, 1), plan.caster_runs.culled);
    const expected = [_]?lenore.world.StreamedDraw{ seen_casting, seen_only, null, null, casting_only, neither };
    for (plan.records, expected) |record, draw| {
        if (draw) |streamed| {
            try testing.expectEqual(@as(*const gpu.Mesh, &streamed_mesh), record.mesh);
            try testing.expectEqual(@as(usize, 1), record.ranges.len);
            try testing.expectEqual(streamed.range, record.ranges[0]);
            try testing.expectEqual(@as(u32, 2), record.material_index);
            try testing.expectEqual(@as(u32, @intCast(plan.ordered.len)), record.first_instance);
            try testing.expectEqual(@as(u32, 1), record.instance_count);
            try testing.expect(record.cull_mode.back_bit and !record.cull_mode.front_bit);
            try testing.expect(record.front_face == .counter_clockwise);
        } else {
            try testing.expectEqual(@as(*const gpu.Mesh, &mesh_a), record.mesh);
            try testing.expectEqual(@as(usize, 0), record.ranges.len);
        }
    }
    try testing.expectEqual(@as(u32, 0), plan.records[2].material_index);
    try testing.expectEqual(@as(u32, 1), plan.records[3].material_index);

    // The renderer's own checks take the spliced list: solid before blended
    // in view, both caster runs inside their halves, every range inside the
    // mesh, and the shared record inside the frame's instances. That the
    // runs hold every caster rests on the order asserted above.
    const records = [_]?gpu.renderer.MaterialRecord{
        .{ .alpha = .@"opaque", .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
        .{ .alpha = .blend, .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
        .{ .alpha = .@"opaque", .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
    };
    const counts = [_]usize{plan.instance_count};
    const planned = try gpu.renderer.planRecording(.{
        .material_records = &records,
        .frame_instance_counts = &counts,
        .material_buffer_ready = true,
        .environment_ready = true,
        .lightmap_ready = true,
        .bloom_levels = 5,
    }, .{
        .frame_index = 0,
        .batches = plan.records,
        .visible = plan.visible_records,
        .casters = plan.caster_runs,
        .background = .environment,
        .bloom = null,
        .post = .{},
    });
    // The background goes where the blended run opens, after everything solid
    // in view, the streamed batches included.
    try testing.expectEqual(@as(?usize, 3), planned.background_slot);
    try testing.expectEqual(&plan.records[0], &planned.casters[0][0]);
    try testing.expectEqual(&plan.records[4], &planned.casters[1][0]);
}

test "several streamed draws of one half share one batch" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 16);
    defer fixture.world.deinit();

    try fixture.world.setStreamed(&.{
        streamedDraw(0, 4, 6, false),
        streamedDraw(6, 5, 7, false),
        streamedDraw(12, 6, 8, false),
    });
    try fixture.rebuild(seesEverything(), null);
    // Everything is in view and everything casts with no cascade given, so
    // the three are one batch, right after the level's solid draw, which casts
    // too, and ahead of its blended one.
    const plan = &fixture.world.plan;
    try testing.expectEqual(@as(usize, 3), plan.records.len);
    try testing.expectEqual(@as(*const gpu.Mesh, &streamed_mesh), plan.records[1].mesh);
    try testing.expectEqual(@as(usize, 3), plan.records[1].ranges.len);
    try testing.expectEqual(@as(usize, 2), plan.caster_runs.visible);
}

test "a shorter set drops the draws past it" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 16);
    defer fixture.world.deinit();

    try fixture.world.setStreamed(&.{ streamedDraw(0, 4, 6, false), streamedDraw(6, 4, 6, false) });
    try fixture.world.setStreamed(&.{streamedDraw(12, 4, 6, false)});
    try fixture.rebuild(seesEverything(), null);
    const drawn = streamedRanges(&fixture.world.plan);
    try testing.expectEqual(@as(usize, 1), drawn.len);
    try testing.expectEqual(@as(u32, 12), drawn[0].first_index);

    try fixture.world.setStreamed(&.{});
    try fixture.rebuild(seesEverything(), null);
    try testing.expectEqual(@as(usize, 2), fixture.world.plan.records.len);
}

test "a set given after the plan is built leaves that plan's draws as they were" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 16);
    defer fixture.world.deinit();

    try fixture.world.setStreamed(&.{ streamedDraw(0, 4, 6, false), streamedDraw(6, 4, 6, false) });
    try fixture.rebuild(seesEverything(), null);
    const planned = streamedRanges(&fixture.world.plan);
    try testing.expectEqual(@as(usize, 2), planned.len);
    var before: [2]gpu.renderer.DrawRange = undefined;
    @memcpy(&before, planned);

    // As from a hook after `World.update`: the frame being recorded was planned
    // with the set before, and still draws it.
    try fixture.world.setStreamed(&.{ streamedDraw(12, 4, 6, false), streamedDraw(18, 4, 6, false) });
    try testing.expectEqualSlices(gpu.renderer.DrawRange, &before, streamedRanges(&fixture.world.plan));

    try fixture.rebuild(seesEverything(), null);
    const next = streamedRanges(&fixture.world.plan);
    try testing.expectEqual(@as(usize, 2), next.len);
    try testing.expectEqual(@as(u32, 12), next[0].first_index);
    try testing.expectEqual(@as(u32, 18), next[1].first_index);
}

test "a refused set leaves the one before it drawn" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 2);
    defer fixture.world.deinit();

    // Near the end of the indices and well inside the vertices, which is
    // accepted only if the indices are checked against the index count and the
    // vertices against the vertex count, and not the other way round.
    var near_the_last_index = streamedDraw(0, 4, 6, false);
    near_the_last_index.range.first_index = 590;
    try fixture.world.setStreamed(&.{near_the_last_index});

    // The second is flat, as a level stretch of ground is: a box whose minimum
    // meets its maximum on an axis is not inverted.
    var flat = streamedDraw(6, 4, 6, false);
    flat.bounds.max[1] = flat.bounds.min[1];
    const kept = [_]lenore.world.StreamedDraw{ streamedDraw(0, 4, 6, false), flat };
    try fixture.world.setStreamed(&kept);

    // Each refused set opens with a draw that would have been accepted, so a
    // set written as it is checked would leave that one behind.
    var past_the_indices = streamedDraw(0, 4, 6, false);
    past_the_indices.range.first_index = 597;
    try testing.expectError(error.DrawRangeOutOfMesh, fixture.world.setStreamed(&.{ streamedDraw(12, 4, 6, false), past_the_indices }));
    // Past the vertices but inside the index count, the converse of the one
    // accepted above.
    var past_the_vertices = streamedDraw(0, 4, 6, false);
    past_the_vertices.range.vertex_offset = 398;
    try testing.expectError(error.DrawRangeOutOfMesh, fixture.world.setStreamed(&.{ streamedDraw(12, 4, 6, false), past_the_vertices }));
    var not_finite = streamedDraw(0, 4, 6, false);
    not_finite.bounds.max[1] = std.math.nan(f32);
    try testing.expectError(error.StreamedBoundsInvalid, fixture.world.setStreamed(&.{ streamedDraw(12, 4, 6, false), not_finite }));
    var unbounded = streamedDraw(0, 4, 6, false);
    unbounded.bounds.min[0] = -std.math.inf(f32);
    try testing.expectError(error.StreamedBoundsInvalid, fixture.world.setStreamed(&.{ streamedDraw(12, 4, 6, false), unbounded }));
    var far_not_finite = streamedDraw(0, 4, 6, false);
    far_not_finite.bounds.min[2] = std.math.nan(f32);
    try testing.expectError(error.StreamedBoundsInvalid, fixture.world.setStreamed(&.{ streamedDraw(12, 4, 6, false), far_not_finite }));
    // Corners swapped on one axis: finite, and a box the frustum test would
    // read the wrong corner of.
    var inverted = streamedDraw(0, 4, 6, false);
    inverted.bounds.min[2] = 6;
    inverted.bounds.max[2] = 4;
    try testing.expectError(error.StreamedBoundsInvalid, fixture.world.setStreamed(&.{ streamedDraw(12, 4, 6, false), inverted }));
    try testing.expectError(error.StreamedCapacityExceeded, fixture.world.setStreamed(&.{
        streamedDraw(12, 4, 6, false),
        streamedDraw(18, 4, 6, false),
        streamedDraw(24, 4, 6, false),
    }));

    try fixture.rebuild(seesEverything(), null);
    const drawn = streamedRanges(&fixture.world.plan);
    try testing.expectEqual(@as(usize, 2), drawn.len);
    try testing.expectEqual(kept[0].range, drawn[0]);
    try testing.expectEqual(kept[1].range, drawn[1]);
}

test "a world built without a region refuses a set and keeps no record for one" {
    var fixture: Ordered = undefined;
    try fixture.init(testing.allocator, zm.identity(), &.{ null, null, null });
    defer fixture.world.deinit();

    try testing.expectError(error.NoStreamedRegion, fixture.world.setStreamed(&.{streamedDraw(0, 4, 6, false)}));
    try fixture.world.plan.rebuild(fixture.world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expectEqual(fixture.world.plan.ordered.len, fixture.world.plan.instance_count);
}

test "the region costs the instance ring one record whatever its capacity" {
    var vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var meshes: [8]gltf.importer.Mesh = @splat(meshAt(&vertices, 0));
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident: [8]*const gpu.Mesh = @splat(&mesh_a);
    const registrations: [8]?u32 = @splat(null);
    const region: lenore.World.Streamed = .{ .mesh = readyStreamedMesh(), .material = 0, .capacity = 100_000 };

    // Seven draws and the region's record fill the room for eight.
    model.meshes = meshes[0..7];
    var fits = try lenore.World.init(testing.allocator, &model, resident[0..7], registrations[0..7], .{
        .capacity = capacity,
        .streamed = region,
    });
    fits.deinit();

    // Eight draws fill it alone, so the region's record does not fit.
    model.meshes = &meshes;
    try testing.expectError(error.InstanceCapacityExceeded, lenore.World.init(testing.allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
        .streamed = region,
    }));
}

test "the region's material is found across the whole table and must be solid" {
    var fixture: WithProp = undefined;
    // The level's material 0 is solid, the prop's two follow it: 1 blends and
    // 2 is solid.
    try fixture.init(testing.allocator);
    fixture.world.deinit();
    fixture.prop_materials[1].rendering.double_sided = true;

    const level_resident = [_]*const gpu.Mesh{&mesh_a};
    const prop_resident = [_]*const gpu.Mesh{ &mesh_a, &mesh_a };
    const props = [_]lenore.world.PropSource{.{ .model = &fixture.prop, .meshes = &prop_resident }};
    const mesh = readyStreamedMesh();
    var world = try lenore.World.init(testing.allocator, &fixture.level, &level_resident, &.{null}, .{
        .capacity = capacity,
        .props = &props,
        .streamed = .{ .mesh = mesh, .material = 2, .capacity = 4 },
    });
    // The prop's second material is double-sided, so nothing is culled.
    const batch = world.plan.streamed.?.batch;
    try testing.expectEqual(@as(u32, 2), batch.material_index);
    try testing.expect(!batch.cull_mode.back_bit and !batch.cull_mode.front_bit);
    world.deinit();

    try testing.expectError(error.StreamedMaterialBlended, lenore.World.init(testing.allocator, &fixture.level, &level_resident, &.{null}, .{
        .capacity = capacity,
        .props = &props,
        .streamed = .{ .mesh = mesh, .material = 1, .capacity = 4 },
    }));
    try testing.expectError(error.StreamedMaterialOutOfRange, lenore.World.init(testing.allocator, &fixture.level, &level_resident, &.{null}, .{
        .capacity = capacity,
        .props = &props,
        .streamed = .{ .mesh = mesh, .material = 3, .capacity = 4 },
    }));
}

test "a region over a skinned mesh or a mesh without indices is refused" {
    var fixture: WithProp = undefined;
    try fixture.init(testing.allocator);
    fixture.world.deinit();

    var skinned: gpu.Mesh = undefined;
    skinned.streams = .{ .skinned = true };
    try testing.expectError(error.StreamedMeshSkinned, lenore.World.init(testing.allocator, &fixture.level, &.{&mesh_a}, &.{null}, .{
        .capacity = capacity,
        .streamed = .{ .mesh = &skinned, .material = 0, .capacity = 4 },
    }));

    var unindexed: gpu.Mesh = undefined;
    unindexed.streams = .{};
    unindexed.vertex_count = 400;
    unindexed.index_count = 0;
    try testing.expectError(error.StreamedMeshWithoutIndices, lenore.World.init(testing.allocator, &fixture.level, &.{&mesh_a}, &.{null}, .{
        .capacity = capacity,
        .streamed = .{ .mesh = &unindexed, .material = 0, .capacity = 4 },
    }));
}

test "the culled half splices like the visible one, and the shared record follows only what is kept" {
    // Four level draws giving three answers to the camera and cascade tests:
    // in view and not casting (solid at the origin, and a blended one in front
    // of it), out of view and casting (solid from z 30), and neither (solid
    // off to the side). None is in view and casting, so the visible half has
    // no slot casters here; that case is the one-batch test's. Then a prop of
    // two meshes whose one copy stays hidden, so two planned draws are never
    // ordered.
    var vertices = [4][2]res.Vertex3D{
        .{ vertexAt(.{ -1, -1, -1 }), vertexAt(.{ 1, 1, 1 }) },
        .{ vertexAt(.{ -1, -1, 4 }), vertexAt(.{ 1, 1, 6 }) },
        .{ vertexAt(.{ -1, -1, 30 }), vertexAt(.{ 1, 1, 32 }) },
        .{ vertexAt(.{ 5, -1, 4 }), vertexAt(.{ 6, 1, 6 }) },
    };
    var meshes = [_]gltf.importer.Mesh{
        meshAt(&vertices[0], 0),
        meshAt(&vertices[1], 1),
        meshAt(&vertices[2], 0),
        meshAt(&vertices[3], 0),
    };
    var materials = [_]res.MaterialInfo{ material(.@"opaque"), material(.blend), material(.@"opaque") };
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    var prop_vertices = [_]res.Vertex3D{ vertexAt(.{ 0, 0, 0 }), vertexAt(.{ 1, 1, 1 }) };
    var prop_meshes = [_]gltf.importer.Mesh{ meshAt(&prop_vertices, 0), meshAt(&prop_vertices, 0) };
    var prop_materials = [_]res.MaterialInfo{material(.@"opaque")};
    var prop = model;
    prop.meshes = &prop_meshes;
    prop.materials = &prop_materials;
    const resident: [4]*const gpu.Mesh = @splat(&mesh_a);
    const registrations: [4]?u32 = @splat(null);
    const prop_resident: [2]*const gpu.Mesh = @splat(&mesh_a);
    var world = try lenore.World.init(testing.allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
        .props = &.{.{ .model = &prop, .meshes = &prop_resident }},
        .streamed = .{ .mesh = readyStreamedMesh(), .material = 2, .capacity = 16 },
    });
    defer world.deinit();

    const seen_only = streamedDraw(0, 4, 6, false);
    const seen_casting = streamedDraw(6, 9, 11, false);
    const neither = streamedDraw(12, 4, 6, true);
    const casting_only = streamedDraw(18, 30, 32, false);
    try world.setStreamed(&.{ seen_only, neither, casting_only, seen_casting });
    try world.plan.rebuild(world.meshes, null, world.placement, world.prop_placements, .{ 0, 0, 0 }, seesNearHalf(), castsFromEight());

    const plan = &world.plan;
    // The hidden copy's two draws were compacted away, so the shared record
    // sits right after the four kept ones and not after every planned draw.
    try testing.expectEqual(@as(usize, 4), plan.ordered.len);
    try testing.expect(plan.ordered.len < plan.candidates.len);
    try testing.expectEqual(@as(usize, 5), plan.instance_count);
    try testing.expectEqual(gpu.mat4(zm.identity()), plan.instances[4].model);
    try testing.expectEqual(@as(u32, 2), plan.instances[4].material_index);

    // In view: the streamed caster and the streamed other, then the level's
    // solid and blended draws. Behind the boundary: the level's culled
    // caster, the streamed caster and the streamed other, then the level's
    // culled draw that is neither. Each half's casters lead it.
    try testing.expectEqual(@as(usize, 8), plan.records.len);
    try testing.expectEqual(@as(usize, 4), plan.visible_records);
    try testing.expectEqual(@as(usize, 1), plan.caster_runs.visible);
    try testing.expectEqual(@as(usize, 2), plan.caster_runs.culled);
    const expected = [_]?lenore.world.StreamedDraw{ seen_casting, seen_only, null, null, null, casting_only, neither, null };
    for (plan.records, expected) |record, draw| {
        if (draw) |streamed| {
            try testing.expectEqual(@as(*const gpu.Mesh, &streamed_mesh), record.mesh);
            try testing.expectEqual(streamed.range, record.ranges[0]);
            try testing.expectEqual(@as(u32, 4), record.first_instance);
        } else {
            try testing.expectEqual(@as(*const gpu.Mesh, &mesh_a), record.mesh);
            try testing.expectEqual(@as(usize, 0), record.ranges.len);
        }
    }
    // The level's draws by their boxes: the origin and the blended one in
    // view, the one from z 30 and the one aside behind the boundary.
    try testing.expectEqual(@as(u32, 0), plan.records[2].material_index);
    try testing.expectEqual(@as(u32, 1), plan.records[3].material_index);
    try testing.expectEqual(@as(u32, 2), plan.ordered[plan.records[4].first_instance]);
    try testing.expectEqual(@as(u32, 3), plan.ordered[plan.records[7].first_instance]);

    const records = [_]?gpu.renderer.MaterialRecord{
        .{ .alpha = .@"opaque", .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
        .{ .alpha = .blend, .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
        .{ .alpha = .@"opaque", .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
        .{ .alpha = .@"opaque", .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
    };
    const counts = [_]usize{plan.instance_count};
    const planned = try gpu.renderer.planRecording(.{
        .material_records = &records,
        .frame_instance_counts = &counts,
        .material_buffer_ready = true,
        .environment_ready = true,
        .lightmap_ready = true,
        .bloom_levels = 5,
    }, .{
        .frame_index = 0,
        .batches = plan.records,
        .visible = plan.visible_records,
        .casters = plan.caster_runs,
        .background = .environment,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(usize, 2), planned.casters[1].len);
    try testing.expectEqual(&plan.records[4], &planned.casters[1][0]);
}

test "the level's placement moves the level's draws and not the streamed ones" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 16);
    defer fixture.world.deinit();

    // Carried 100 m along z, the level leaves the near half, and a streamed
    // draw where the level was stays in it, drawn with the identity record.
    fixture.world.placement = zm.translation(0, 0, 100);
    try fixture.world.setStreamed(&.{streamedDraw(0, 4, 6, false)});
    try fixture.rebuild(seesNearHalf(), null);
    const plan = &fixture.world.plan;
    try testing.expectEqual(@as(usize, 1), plan.visible_records);
    try testing.expectEqual(@as(*const gpu.Mesh, &streamed_mesh), plan.records[0].mesh);
    const shared = plan.instances[plan.ordered.len];
    try testing.expectEqual(gpu.mat4(zm.identity()), shared.model);
    try testing.expectEqual(gpu.mat4(zm.identity()), shared.previous_model);
}

test "a streamed set moves no caster and leaves the bounds to the level" {
    var fixture: WithStreamed = undefined;
    try fixture.init(testing.allocator, 16);
    defer fixture.world.deinit();

    var morph_pass: gpu.morph.MorphPass = undefined;
    const time: lenore.FrameTime = .{ .elapsed_ns = 0, .interval_ns = 0, .delta = 0, .index = 0 };
    try fixture.world.setStreamed(&.{ streamedDraw(0, 40, 60, false), streamedDraw(6, 4, 6, true) });
    const state = try fixture.world.update(&morph_pass, 0, time, .{ 0, 0, 0 }, seesEverything(), null);
    try testing.expect(!fixture.world.castersMove());
    try testing.expectEqual(res.Vec3{ -1, -1, -1 }, fixture.world.bounds.min);
    try testing.expectEqual(res.Vec3{ 1, 1, 6 }, fixture.world.bounds.max);
    // The frame hands the renderer the shared record with the level's two.
    try testing.expectEqual(@as(usize, 3), state.instances.len);
    try testing.expectEqual(@as(u32, 2), state.instances[2].material_index);
}

var mesh_b: gpu.Mesh = undefined;

test "a level-model draw takes the coarsest level of detail whose error stays under a pixel" {
    const allocator = testing.allocator;

    var box = [_]res.Vertex3D{ vertexAt(.{ -1, -1, -1 }), vertexAt(.{ 1, 1, 1 }) };
    var coarse_vertices = [_]res.Vertex3D{ vertexAt(.{ -1, 0, 0 }), vertexAt(.{ 1, 0, 0 }), vertexAt(.{ 0, 1, 0 }) };
    var coarse_indices = [_]u32{ 0, 1, 2 };
    var lods = [_]gltf.importer.Lod{
        .{ .vertices = &coarse_vertices, .indices = &coarse_indices, .error_metres = 0.01 },
        .{ .vertices = &.{}, .indices = &.{}, .error_metres = 1 },
    };
    var meshes = [_]gltf.importer.Mesh{meshAt(&box, 0)};
    meshes[0].lods = &lods;
    var materials = [_]res.MaterialInfo{material(.@"opaque")};
    var model: gltf.importer.Model = .{
        .meshes = &meshes,
        .materials = &materials,
        .images = &.{},
        .lights = &.{},
        .skins = &.{},
        .node_animation = null,
        .morph_templates = &.{},
    };
    const resident = [_]*const gpu.Mesh{&mesh_a};
    const registrations = [_]?u32{null};

    try testing.expectError(error.LodCountMismatch, lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
        .lod_meshes = &.{&mesh_b},
    }));
    try testing.expectError(error.LodCountMismatch, lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
        .lod_meshes = &.{ &mesh_b, &mesh_b },
    }));

    var world = try lenore.World.init(allocator, &model, &resident, &registrations, .{
        .capacity = capacity,
        .lod_meshes = &.{ &mesh_b, null },
    });
    defer world.deinit();
    const Case = struct { eye_z: f32, mesh: *const gpu.Mesh, visible: bool };
    // A thousand pixels a metre at one metre: the first level's 1 cm is ten
    // pixels at one metre and one at ten.
    world.setLodScale(1000);
    for ([_]Case{
        .{ .eye_z = 0, .mesh = &mesh_a, .visible = true },
        .{ .eye_z = 5, .mesh = &mesh_a, .visible = true },
        .{ .eye_z = 101, .mesh = &mesh_b, .visible = true },
        .{ .eye_z = 10_001, .mesh = &mesh_b, .visible = false },
    }) |case| {
        try world.plan.rebuild(world.meshes, null, zm.identity(), &.{}, .{ 0, 0, case.eye_z }, seesEverything(), null);
        try testing.expectEqual(case.mesh, world.plan.candidates[0].mesh);
        try testing.expectEqual(case.visible, world.plan.keys[0].visible);
    }
    world.setLodScale(null);
    try world.plan.rebuild(world.meshes, null, zm.identity(), &.{}, .{ 0, 0, 10_001 }, seesEverything(), null);
    try testing.expectEqual(@as(*const gpu.Mesh, &mesh_a), world.plan.candidates[0].mesh);
    try testing.expect(world.plan.keys[0].visible);
}

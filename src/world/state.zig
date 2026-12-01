const std = @import("std");
const gltf = @import("lenore-gltf");
const gpu = @import("lenore-gpu");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");
const zm = @import("zmath");

const time_module = @import("../time.zig");
const translate = @import("../translate.zig");

const Allocator = std.mem.Allocator;
const FrameTime = time_module.FrameTime;
const RecordPlan = translate.RecordPlan;

// What is being drawn, and the one update that turns a moment into the record a
// frame is submitted from.
//
// The state here was a scope full of parallel arrays that had to be advanced,
// rebuilt and packed in one order, with nothing but reading order to say so.
// Four of those orderings are structural now: `update` is the only thing that
// advances an animator, the only thing that fills a frame's vertex sources, the
// only thing that rebuilds the plan, and the only producer of the `FrameState`
// that the renderer is handed.

pub const WorldError = error{
    NoGeometry,
    MeshCountMismatch,
    MaterialIndexOutOfRange,
    InstanceCapacityExceeded,
    SkinnedMeshWithoutSkin,
    EmptySkin,
    JointIndexOutOfRange,
    AnchoredMeshWithoutAnimator,
    PropWithoutGeometry,
    PropNotRigid,
    PropCountMismatch,
    TooManyMaterials,
    NoSuchProp,
    NoSuchPropInstance,
    // A joint was asked of a skeleton a prop copy does not have.
    NoSuchSkeleton,
    // The streamed region's material blends. The region has no depth to order
    // a blended draw by, so it holds solid geometry only.
    StreamedMaterialBlended,
    // The streamed region's mesh carries joint indices. Its draws would read
    // the frame's joint array through the shared record, which has no pose of
    // its own.
    StreamedMeshSkinned,
    // A prop clip was asked of a prop whose model has no skin.
    PropNotSkinned,
    // The streamed region's mesh has no index buffer. Every streamed draw is a
    // window of the indices, so such a region could take no set but an empty
    // one; refused at init rather than at every set.
    StreamedMeshWithoutIndices,
    // The streamed region's material is past the end of the table it indexes,
    // the level model's materials and then every prop's. Its own name, so that
    // a region set up wrongly is not mistaken for a model that is.
    StreamedMaterialOutOfRange,
};

// What `setStreamed` refuses. Nothing of the set it was given is written.
pub const StreamedError = gpu.renderer.DrawRangeError || error{
    // The world was built without a streamed region.
    NoStreamedRegion,
    StreamedCapacityExceeded,
    // A box with a NaN or an infinity in it, or with its minimum past its
    // maximum on an axis. The frustum test reads one corner of the box against
    // each plane: a NaN disables every plane that reads it, which then cannot
    // reject the draw, and an inverted box hands a plane the wrong corner,
    // which can reject a draw that is in view. Either culls the draw wrongly.
    StreamedBoundsInvalid,
};

// One streamed draw: a range of the region's mesh, and the box in world space
// its vertices lie in, which is all a draw placed at identity is culled on.
pub const StreamedDraw = struct {
    range: gpu.renderer.DrawRange,
    bounds: res.Aabb,
};

// Geometry streamed in while the world runs, drawn beside the level model and
// the props: ranges of one mesh, each where its vertices already are in the
// world, all solid and of one material. Terrain made resident chunk by chunk is
// what it is shaped by.
//
// A region of the plan of its own rather than more slots in the arrays the
// plan keeps per draw, because what a slot pays for every frame is what such
// geometry does not need. Placed at identity, it has no matrix, no winding to
// settle and no motion history; solid, it has no depth to order; ranges of one
// mesh, it batches into at most four record batches, two to a half and
// adjacent within it, so a pass binds the mesh once for each half it records
// rather than once a draw. A range costs two box tests a frame, a check of its
// counts when the renderer plans the frame, and a draw call in each pass that
// records it, and every range reads one shared instance record. A slot costs
// its matrix, its depth and both ordering passes every frame whether anything
// is in it or not, and while it is present an instance record and, as a
// distinct mesh, a record batch of its own.
pub const StreamedRegion = struct {
    // What every streamed batch is copied from: the mesh, the material and its
    // face culling, the front face identity placement gives, one instance.
    // `first_instance` and `ranges` are filled in each frame.
    batch: gpu.renderer.RecordBatch,
    // The draws `setStreamed` last gave, `live` of them. Every slice here is
    // as long as the region's capacity.
    ranges: []gpu.renderer.DrawRange,
    bounds: []res.Aabb,
    live: usize = 0,
    // This frame's draws: the ones the camera can see in `visible` and the
    // rest in `culled`. Casters are written from the front of each and the
    // others from the back, so one pass over the live draws leaves each half
    // as two runs.
    visible: []gpu.renderer.DrawRange,
    culled: []gpu.renderer.DrawRange,
    runs: Runs = .{},
    // The ranges of the set before, to tell which draws a new set adds: a
    // draw kept from one set to the next keeps its range. Sized at build.
    known: std.AutoHashMapUnmanaged(gpu.renderer.DrawRange, void) = .empty,
    // The box of every draw added since the sun last asked, or null.
    changed: ?res.Aabb = null,

    pub const Runs = struct {
        visible_casters: usize = 0,
        visible_others: usize = 0,
        culled_casters: usize = 0,
        culled_others: usize = 0,
    };

    // The four runs the last `sort` left, in the order the plan records them:
    // casters then others, the camera's half then the culled one.
    pub fn sorted(self: *const StreamedRegion) [4][]const gpu.renderer.DrawRange {
        const end = self.ranges.len;
        return .{
            self.visible[0..self.runs.visible_casters],
            self.visible[end - self.runs.visible_others ..],
            self.culled[0..self.runs.culled_casters],
            self.culled[end - self.runs.culled_others ..],
        };
    }

    fn sort(self: *StreamedRegion, frustum: scene.Frustum, casters: ?scene.Frustum) void {
        const end = self.ranges.len;
        var runs: Runs = .{};
        for (self.ranges[0..self.live], self.bounds[0..self.live]) |range, box| {
            const caster = if (casters) |cascade| cascade.intersectsAabb(box) else true;
            if (frustum.intersectsAabb(box)) {
                if (caster) {
                    self.visible[runs.visible_casters] = range;
                    runs.visible_casters += 1;
                } else {
                    runs.visible_others += 1;
                    self.visible[end - runs.visible_others] = range;
                }
            } else if (caster) {
                self.culled[runs.culled_casters] = range;
                runs.culled_casters += 1;
            } else {
                runs.culled_others += 1;
                self.culled[end - runs.culled_others] = range;
            }
        }
        self.runs = runs;
    }
};

// A model drawn at a matrix the application sets every frame: a held weapon, a
// moving crate, another player's figure.
//
// It shares everything with the model it is drawn beside. Its draws join that
// model's plan, so one ordering puts a blended prop in the same back-to-front
// run as the level's glass and one visible prefix serves the camera. Its
// materials follow the level's in the one table the renderer indexes, and its
// meshes are in the instance ring `FrameCapacity` bounds. Two plans could do
// neither: the renderer takes one batch list with one visible count.
//
// Rigid or skinned, and refused otherwise by `checkProp`. The world's rigid and
// morph animators belong to the level model: an anchor slot and a morph template
// are indices into that model's arrays, and a second model's would need its own.
// A rigid prop moves as a whole by its placement.
//
// A skinned prop is a character: every copy holds a skeleton of its own per skin
// of the model, poses and plays it on its own, and is carried to its placement
// through the skeleton's root rather than its instance record. That keeps the
// rule every skinned draw follows: identity instance, motion in the joints.
//
// One prop may be drawn several times at once: a workbench holding two sensors
// of one kind, a rack of identical crates. Each copy is placed or hidden on its
// own, and they share the meshes and materials, so a copy costs its draws in the
// instance ring and nothing else.
pub const PropSource = struct {
    // Read only by `World.init`, which keeps nothing of it. The resident
    // meshes below are kept, as the level model's are.
    model: *const gltf.importer.Model,
    // The model's meshes made resident, in model order.
    meshes: []const *const gpu.Mesh,
    // How many copies can be drawn at once. Every copy is planned at init, so
    // this is a capacity and not a count: the instance capacity pays for all of
    // them whether they are shown or not. Zero is a prop that is never drawn.
    instances: u32 = 1,
    shadow: PropShadow = .casts,
};

// Which of the camera's passes and the shadow bakes draw a prop.
pub const PropShadow = enum {
    // Both, as every level mesh is.
    casts,
    // The camera only. Placing or hiding such a prop bakes no shadow again.
    none,
    // The shadow bakes only: a coarse stand-in for the shadow of props
    // drawn with `none`, such as a crown's for its leaves.
    only,
};

// What a prop's model is refused for. Asked before a device is reached, so the
// refusal is cheap, and again by `World.init`, which is the one that relies on
// it.
//
// A prop gets no rigid animator, so what it refuses is anything that would need
// one: a mesh anchored to an animated node, and a skeleton hanging below one.
// The document's rigid template alone is not that. The importer builds one
// whenever a channel animates a node, and the joints of every animated skin
// are such nodes, so a character always carries a template that nothing of
// the prop reads.
pub fn checkProp(model: *const gltf.importer.Model) WorldError!void {
    if (model.meshes.len == 0) return error.PropWithoutGeometry;
    if (model.morph_templates.len > 0) return error.PropNotRigid;
    for (model.skins) |*skin| {
        if (skin.prefix_links.len > 0) return error.PropNotRigid;
    }
    for (model.meshes) |*mesh| {
        if (mesh.anchor != null or mesh.morph != null) return error.PropNotRigid;
        if (mesh.material >= model.materials.len) return error.MaterialIndexOutOfRange;
    }
}

// The run of `skeletons` a mesh reads its joints from, or null for a mesh with
// no skin. `skeletons` are its own document's: the level's, or one copy's of a
// prop's.
//
// glTF 2.0 specification, 3.7.3.3: a skinned mesh primitive carries the
// attributes skinning reads, and the node referencing it names the skin they
// index. A document with the stream and no matching skin hands the shader an
// array to index and nothing to fill it with.
fn skinOf(mesh: *const gltf.importer.Mesh, skeletons: []const Skeleton) WorldError!?gltf.importer.SkinPlacement {
    if (!mesh.streams.skinned) return null;
    const placement = mesh.skin orelse return error.SkinnedMeshWithoutSkin;
    if (placement.skeleton >= skeletons.len) return error.SkinnedMeshWithoutSkin;
    if (placement.joint_count == 0) return error.EmptySkin;

    // The run has to be inside the skeleton that holds it. Checked here because
    // `packJoints` copies it every frame with no bound of its own, and because
    // the importer's arithmetic is the only thing between an asset and this.
    const joints = skeletons[placement.skeleton].animator.pose.jointCount();
    if (placement.joint_offset + placement.joint_count > joints)
        return error.JointIndexOutOfRange;

    // The shader has no bound of its own, and the indices came from a file.
    // Answered once here, so the vertex path carries no check. Against the
    // mesh's own run, which is the space the attribute addresses rather than
    // the whole skeleton.
    for (mesh.vertices) |vertex| {
        inline for (0..4) |lane| {
            if (vertex.joints[lane] >= placement.joint_count)
                return error.JointIndexOutOfRange;
        }
    }
    return placement;
}

// A skeleton's joint count in the width the joint array is addressed in. One
// that does not fit cannot fit the array either.
fn skeletonJoints(skeleton: *const Skeleton) error{JointCapacityExceeded}!u32 {
    return std.math.cast(u32, skeleton.animator.pose.jointCount()) orelse error.JointCapacityExceeded;
}

// The one definition of a draw's object-to-world transform. Everything that
// needs it comes through here: the instance record the shader reads, the depth
// key the blended run is ordered by, and the bounds the camera is framed on.
//
// Rigid node animation is the only thing that moves it. Static geometry is baked
// in world space and a skinned mesh's motion is in its joint matrices, so both
// take `placement` alone.
//
// Row vector convention, so the anchor's motion applies before the placement: an
// anchored mesh's vertices are baked in its anchor's space and reach the world
// only through it.
pub fn instanceMatrix(anchor: ?res.Slot, animator: ?*const res.NodeAnimator, placement: zm.Mat) zm.Mat {
    const slot = anchor orelse return placement;
    // An anchor exists only where the importer produced an animation to resolve
    // it against, and `World.init` refuses a model where it does not, so this is
    // not reachable with a missing animator.
    return zm.mul(animator.?.world_transforms[slot], placement);
}

// A point carried into world space by an instance matrix. The w lane is one, so
// the matrix's translation applies.
pub fn placePoint(point: res.Vec3, matrix: zm.Mat) res.Vec3 {
    const carried = zm.mul(zm.f32x4(point[0], point[1], point[2], 1.0), matrix);
    return .{ carried[0], carried[1], carried[2] };
}

// One imported skeleton bound to its playback.
//
// One per connected component of the document's joint forest rather than one per
// skin, which is the importer's shape and not a choice made here: joints that
// share a tree have to be posed together, because one skin's joint may be what
// carries another's. A mesh names the run of joint transforms it reads.
//
// Nothing of glTF is left in it. The animator, its cursor and the pose it writes
// all live in `lenore-resources` beside the node and morph animators, and this
// is now the whole of the engine's side.
pub const Skeleton = struct {
    animator: res.SkeletonAnimator,
    // The root slots whose transform above them the rigid hierarchy carries.
    // Borrowed from the model, which outlives the world for the same reason the
    // meshes are.
    prefix_links: []const gltf.importer.PrefixLink,
};

// Where every draw is this frame, what order they are recorded in, and the
// instance record each one reads.
//
// Rebuilt every frame rather than once. The blended run is ordered by each
// draw's distance from the eye, and rigid node animation moves a draw between
// one frame and the next, so an order computed at load describes the bind pose
// and nothing after it.
//
// Nothing here allocates. Every buffer belongs to the `World` that owns the
// plan, which is what lets this sit in the frame loop.
pub const DrawPlan = struct {
    // In mesh order: the level model's meshes, then every prop's. Everything
    // but `front_face` is settled when the level is built; that one follows the
    // sign of the instance matrix and is rewritten every frame beside the
    // matrix it comes from. `material` is the index into the whole table, a
    // prop's already offset past the materials before it.
    candidates: []RecordPlan.Draw,
    // The centre of each draw in the space its instance matrix maps from. A
    // skinned mesh carries its bind placement here instead, because its instance
    // matrix is identity and the joint matrices hold its motion.
    centres: []const res.Vec3,
    // The box the centre above was taken from, in the same space, kept whole for
    // the frustum test. A box rather than the sphere the centre came from: see
    // `worldAabb`, which is exact for any linear map where scaling a radius is
    // an underestimate under shear.
    local_bounds: []const res.Aabb,
    // Where each prop copy's draws sit in the arrays here, after the level
    // model's meshes: every copy of the first prop, then every copy of the
    // next. Planned once, like everything else in this group.
    prop_runs: []const Run,
    // Whether a mesh's box describes where its vertices are this frame. False
    // for a skinned or morphed mesh, whose box is its bind pose while the
    // vertices have moved, and such a mesh is never culled.
    //
    // The alternative is to bound the animation, which needs the extreme of
    // every pose and every weight rather than one frame's. A false negative here
    // is a limb that vanishes, so the conservative answer is the only one.
    cullable: []const bool,
    // Whether the camera's passes draw it. False only for the meshes of a
    // prop that is a shadow's stand-in (`PropShadow.only`).
    drawn: []const bool,
    joint_bases: []const u32,

    // Written in mesh order. Only `depth` of a key changes per frame; the layer
    // is the material's alpha mode and is set once.
    matrices: []zm.Mat,
    // Whether a draw exists this frame. False only for a hidden prop copy,
    // which neither the camera nor the shadow bake records. The level model's
    // draws are always present.
    present: []bool,
    // Indexed by draw, independent of the sorted instance ring. Hidden draws
    // lose their history so showing a copy starts at its current placement.
    previous_matrices: []zm.Mat = &.{},
    previous_present: []bool = &.{},
    keys: []scene.DrawKey,

    // Written in draw order. `first_instance` of a batch is a position within
    // `order`, so the instance ring is packed in that order too and never by
    // mesh index.
    order: []u32,
    instances: []gpu.frame_set.Instance,
    batch_storage: []RecordPlan.Batch,
    record_storage: []gpu.renderer.RecordBatch,

    // By mesh index, rewritten whenever the frame slot changes.
    vertex_sources: []?gpu.mesh.VertexSource,

    // Null for a world built without one. Its batches are in `records` and
    // not in `batches`, and its one instance record follows the ordered
    // draws' records.
    streamed: ?StreamedRegion = null,

    // Whether the last rebuild placed the level model's draws through a node
    // animator, which can move any of them in any frame.
    level_animated: bool = false,

    // The last rebuild's output.
    ordered: []const u32 = &.{},
    // How much of `instances` the frame uses: one record per ordered draw, and
    // the streamed region's after them.
    instance_count: usize = 0,
    batches: []const RecordPlan.Batch = &.{},
    // `batches` translated, with the streamed region's batches, up to four,
    // spliced in after each half's casters. The two correspond index for index
    // only in a world without a region.
    records: []const gpu.renderer.RecordBatch = &.{},
    // How many of `records` the camera can see. They are a prefix, so a camera
    // pass records that much and a local bake records all of them: a caster
    // outside the view still casts into it.
    visible_records: usize = 0,
    // The sun cascade's casters among `records`: how many open the visible
    // prefix and how many open the rest after it.
    caster_runs: gpu.renderer.CasterRuns = .{ .visible = 0, .culled = 0 },

    // Levels of detail of the level model's draws. Each draw's run of
    // `lod_meshes` and `lod_errors`, its levels finest first; empty for a model
    // without any. `full_meshes` is what each draw holds when no level is
    // chosen.
    lod_runs: []const Run = &.{},
    lod_meshes: []const ?*const gpu.Mesh = &.{},
    lod_errors: []const f32 = &.{},
    full_meshes: []const *const gpu.Mesh = &.{},
    // Pixels a metre covers one metre in front of the camera, at the height
    // the frame is rendered at; null draws every level-model mesh whole. Set
    // through `World.setLodScale` before the frame's update.
    lod_scale: ?f32 = null,
    // How far a level of detail may move a surface on screen, in pixels,
    // before a finer one is drawn instead. `World.setLodPixelError`.
    lod_pixel_error: f32 = default_lod_pixel_error,

    pub const Run = struct {
        first: u32,
        count: u32,
    };

    // Gives each level-model draw with levels of detail the coarsest whose
    // error, seen from the eye at the nearest point of the draw's box, stays
    // within `lod_pixel_error` pixels on screen: the screen-space error test, with
    // an error in metres carried to pixels by the distance and `lod_scale`.
    // From inside the box the distance is zero and the full mesh is drawn.
    //
    // A chosen empty level takes the draw out of the camera's half; the shadow
    // bake still draws it, with the coarsest level before it that has
    // geometry. The bake draws whatever level the camera chose when it ran,
    // and a later change of level does not rebake it.
    fn chooseLods(self: *DrawPlan, eye: res.Vec3) void {
        for (
            self.lod_runs,
            self.full_meshes,
            self.candidates[0..self.lod_runs.len],
            self.keys[0..self.lod_runs.len],
            self.local_bounds[0..self.lod_runs.len],
            self.matrices[0..self.lod_runs.len],
        ) |run, full, *candidate, *key, bounds, matrix| {
            candidate.mesh = full;
            const scale = self.lod_scale orelse continue;
            if (run.count == 0) continue;
            const reach = distanceToBox(eye, scene.worldAabb(bounds, matrix)) * self.lod_pixel_error;
            const stretch = scale * largestScale(matrix);
            const errors = self.lod_errors[run.first..][0..run.count];
            const levels = self.lod_meshes[run.first..][0..run.count];
            var chosen: ?usize = null;
            for (errors, 0..) |error_metres, level| {
                if (error_metres * stretch > reach) break;
                chosen = level;
            }
            const level = chosen orelse continue;
            if (levels[level]) |mesh| {
                candidate.mesh = mesh;
                continue;
            }
            key.visible = false;
            var before = level;
            while (before > 0) {
                before -= 1;
                if (levels[before]) |mesh| {
                    candidate.mesh = mesh;
                    break;
                }
            }
        }
    }

    // `meshes` are the level model's, and `prop_placements` holds one entry
    // per entry of `prop_runs`: the copy's matrix, or null for a hidden one.
    pub fn rebuild(
        self: *DrawPlan,
        meshes: []const gltf.importer.Mesh,
        animator: ?*const res.NodeAnimator,
        placement: zm.Mat,
        prop_placements: []const ?zm.Mat,
        eye: res.Vec3,
        view_projection: zm.Mat,
        // The sun cascade this frame may bake into, or null for every draw.
        casters: ?zm.Mat,
    ) !void {
        const level_draws = if (self.prop_runs.len > 0) self.prop_runs[0].first else self.matrices.len;
        if (meshes.len != level_draws) return error.MeshCountMismatch;
        if (prop_placements.len != self.prop_runs.len) return error.PropCountMismatch;

        // One extraction for the whole list, because the camera is a property of
        // the frame and not of a draw.
        const frustum: scene.Frustum = .fromViewProj(view_projection);
        const caster_frustum: ?scene.Frustum = if (casters) |matrix| .fromViewProj(matrix) else null;

        for (meshes, self.matrices[0..meshes.len]) |*mesh, *matrix| {
            matrix.* = instanceMatrix(mesh.anchor, animator, placement);
        }
        self.level_animated = animator != null;
        // A rigid prop's draws take the copy's placement unchanged. A skinned
        // one's take identity, because the placement is already in its joint
        // matrices (`World.poseProps`). A hidden copy keeps identity only so
        // that the loop below has a finite depth to write; nothing records it.
        for (self.prop_runs, prop_placements) |run, prop| {
            for (
                self.matrices[run.first..][0..run.count],
                self.joint_bases[run.first..][0..run.count],
            ) |*matrix, base| {
                matrix.* = if (base == scene.no_joint_base) prop orelse zm.identity() else zm.identity();
            }
            @memset(self.present[run.first..][0..run.count], prop != null);
        }

        for (
            self.centres,
            self.local_bounds,
            self.cullable,
            self.drawn,
            self.present,
            self.matrices,
            self.keys,
            self.candidates,
        ) |centre, bounds, cullable, drawn, present, matrix, *key, *candidate| {
            // glTF 2.0, section 3.7.4: the determinant of the node's global
            // transform decides the winding. The importer settled the part it
            // baked into the vertices, so what is left is exactly this matrix,
            // and it is per instance and per frame because an animated node or
            // the application's own placement can mirror.
            //
            // A skinned draw's joint matrices can mirror it again per vertex,
            // which no plan can answer for. That is why such a draw keeps its
            // culling off rather than being trusted to one winding.
            candidate.front_face = if (zm.determinant(matrix)[0] < 0)
                .clockwise
            else
                .counter_clockwise;
            key.depth = scene.depthOf(eye, placePoint(centre, matrix));
            // The box is carried into world space rather than the frustum into
            // the mesh's: six planes against one box either way, and this
            // direction needs no inverse.
            const world_box = scene.worldAabb(bounds, matrix);
            key.visible = present and drawn and (!cullable or frustum.intersectsAabb(world_box));
            // A cascade's box runs from the scene's edge toward the sun to its
            // far side, so testing its six planes is testing the square.
            key.caster = candidate.casts and if (caster_frustum) |box| !cullable or box.intersectsAabb(world_box) else true;
        }

        // A skinned copy's centre is its bind pose under an identity instance,
        // which orders it as if it stood where it was modelled. Its placement
        // carries the centre to where the copy is.
        for (self.prop_runs, prop_placements) |run, prop| {
            const copy_placement = prop orelse continue;
            for (run.first..run.first + run.count) |draw| {
                if (self.joint_bases[draw] == scene.no_joint_base) continue;
                self.keys[draw].depth = scene.depthOf(eye, placePoint(self.centres[draw], copy_placement));
            }
        }

        self.chooseLods(eye);

        // Every present draw, with the visible ones first. The culled half is
        // kept because the shadow bake reads it and because an instance record
        // has to exist for anything that bake draws.
        //
        // A hidden copy is not visible, so the ordering puts it in the culled
        // half, and dropping it from there leaves the visible prefix as it was.
        // Compacting in place keeps the order of what remains.
        const ordered = try scene.orderDraws(self.keys, self.order);
        var kept: usize = ordered.visible;
        for (ordered.draws[ordered.visible..]) |draw_index| {
            if (!self.present[draw_index]) continue;
            ordered.draws[kept] = draw_index;
            kept += 1;
        }
        self.ordered = ordered.draws[0..kept];

        for (self.ordered, self.instances[0..self.ordered.len]) |draw_index, *instance| {
            instance.* = .{
                .model = gpu.mat4(self.matrices[draw_index]),
                .previous_model = gpu.mat4(if (self.previous_present.len > 0 and self.previous_present[draw_index])
                    self.previous_matrices[draw_index]
                else
                    self.matrices[draw_index]),
                .joint_base = translate.jointBase(self.joint_bases[draw_index]),
                .material_index = self.candidates[draw_index].material,
            };
        }
        self.instance_count = self.ordered.len;

        var streamed: [4][]const gpu.renderer.DrawRange = @splat(&.{});
        if (self.streamed) |*region| {
            region.sort(frustum, caster_frustum);
            streamed = region.sorted();
            // Every streamed range draws with this one record: identity in
            // this frame and the last, since the vertices are already where
            // they are drawn and do not move.
            self.instances[self.ordered.len] = .{
                .model = gpu.mat4(zm.identity()),
                .previous_model = gpu.mat4(zm.identity()),
                .joint_base = translate.jointBase(scene.no_joint_base),
                .material_index = region.batch.material_index,
            };
            self.instance_count += 1;
        }
        const template: ?gpu.renderer.RecordBatch = if (self.streamed) |region| region.batch else null;

        // The culled casters' run counts only what was kept: a hidden copy is
        // never a caster, since `present` is false for it and the culled
        // compaction above keeps the casters' run in front.
        var culled_casters: usize = 0;
        for (self.ordered[ordered.visible..]) |draw_index| {
            if (!self.keys[draw_index].caster or self.keys[draw_index].layer != .solid) break;
            culled_casters += 1;
        }
        const built = try RecordPlan.buildCut(
            self.candidates,
            self.ordered,
            &.{ ordered.visible_casters, ordered.visible, ordered.visible + culled_casters },
            ordered.visible,
            self.batch_storage,
        );
        self.batches = built.batches;

        // The slots' batches in the four runs the cuts make, with the streamed
        // ones between them: each half's streamed casters right after its own
        // casters, so both caster runs stay whole, and its other streamed
        // batches after those, still ahead of every blended batch in view.
        // With no region the streamed runs are empty and this is the slots'
        // batches as built.
        const cuts = built.cuts;
        var written = try self.recordRun(built.batches[0..cuts[0]], 0);
        written += self.streamedBatch(template, streamed[0], written);
        const visible_caster_records = written;
        written += self.streamedBatch(template, streamed[1], written);
        written += try self.recordRun(built.batches[cuts[0]..cuts[1]], written);
        const visible_records = written;
        written += try self.recordRun(built.batches[cuts[1]..cuts[2]], written);
        written += self.streamedBatch(template, streamed[2], written);
        const culled_caster_records = written - visible_records;
        written += self.streamedBatch(template, streamed[3], written);
        written += try self.recordRun(built.batches[cuts[2]..], written);
        self.records = self.record_storage[0..written];
        self.visible_records = visible_records;
        self.caster_runs = .{ .visible = visible_caster_records, .culled = culled_caster_records };
        if (self.previous_present.len > 0) {
            @memcpy(self.previous_matrices, self.matrices);
            @memcpy(self.previous_present, self.present);
        }
    }

    // Translates a run of the slots' batches into the records at `at`, and
    // returns how many it wrote.
    fn recordRun(self: *DrawPlan, batches: []const RecordPlan.Batch, at: usize) !usize {
        const records = try translate.recordBatches(
            batches,
            self.ordered,
            self.vertex_sources,
            self.record_storage[at..],
        );
        // A batch's draws are its run of `ordered`. A morphed mesh has a
        // vertex source, and batching keys on the mesh, so every draw of the
        // batch shares it.
        for (records) |*record| {
            record.moves = record.vertex_source != null;
            for (self.ordered[record.first_instance..][0..record.instance_count]) |draw| {
                if (self.drawMoves(draw)) record.moves = true;
            }
        }
        return records.len;
    }

    // Whether a draw can change shape or place from one frame to the next:
    // every prop's, which the application places when it likes, a skinned
    // one's, and the level model's under a node animator.
    fn drawMoves(self: *const DrawPlan, draw: u32) bool {
        const level_draws = if (self.prop_runs.len > 0) self.prop_runs[0].first else self.matrices.len;
        if (draw >= level_draws) return true;
        return self.level_animated or self.joint_bases[draw] != scene.no_joint_base;
    }

    // Writes one streamed batch over `ranges` at `at`, reading the instance
    // record after the ordered draws' and drawing every range with it, and
    // returns how many it wrote: none for an empty run.
    fn streamedBatch(self: *DrawPlan, template: ?gpu.renderer.RecordBatch, ranges: []const gpu.renderer.DrawRange, at: usize) usize {
        var batch = template orelse return 0;
        if (ranges.len == 0) return 0;
        batch.first_instance = @intCast(self.ordered.len);
        batch.ranges = ranges;
        self.record_storage[at] = batch;
        return 1;
    }
};

// What one frame draws, and the only value `Renderer.update` and `Renderer.plan`
// are filled from.
//
// It exists so that the three slices cannot come from three different moments.
// Only `World.update` returns one, and it returns one only after it has advanced
// every animator, resolved this frame's vertex sources and rebuilt the plan.
pub const FrameState = struct {
    // One per ordered draw, and with a streamed region one more after them,
    // which every streamed batch reads.
    instances: []const gpu.frame_set.Instance,
    joints: []const gpu.frame_set.Joint,
    previous_joints: []const gpu.frame_set.Joint,
    // Every batch, visible ones first. A camera pass takes `visibleRecords`
    // and a shadow bake takes the whole slice.
    records: []const gpu.renderer.RecordBatch,
    visible_records: usize,
    caster_runs: gpu.renderer.CasterRuns,

    pub fn visibleRecords(self: FrameState) []const gpu.renderer.RecordBatch {
        return self.records[0..self.visible_records];
    }
};

pub const World = struct {
    allocator: Allocator,

    // Borrowed from the model, which outlives the world.
    meshes: []const gltf.importer.Mesh,

    skeletons: []Skeleton,
    // How many of `skeletons` hold a pose that must be released. The slice is
    // allocated whole and filled one at a time, so a failure part way through
    // init leaves these two disagreeing, and teardown has to follow the counter
    // rather than the length.
    skeletons_ready: usize,
    // Where each mesh reads its joints: which skeleton, and the run inside it.
    // The importer resolved it, because a skeleton may carry several skins and
    // the document's skin index alone no longer says where to read. Values
    // rather than pointers: a pointer into `skeletons` would make the world
    // unmovable after init, for a lookup that costs one load either way.
    skin_of_mesh: []?gltf.importer.SkinPlacement,

    // The skinned props' skeletons, one per skin of the prop's model for every
    // copy, so that each copy is posed and plays on its own: every copy of the
    // first prop, then every copy of the next, and inside a copy the model's
    // skins in order. Counted as `skeletons` is, for the same reason.
    prop_skeletons: []Skeleton,
    prop_skeletons_ready: usize,
    // Per prop, in the order the props were given: where its first copy's
    // skeletons start in `prop_skeletons`, and how many one copy holds, which
    // is its model's skin count. Copy `c` starts `c * count` after `first`.
    prop_skeleton_runs: []const DrawPlan.Run,
    // Where each skeleton's joints start in the frame's joint array: the level's
    // skeletons, then every prop skeleton, or `no_joint_base` for one no draw
    // reads. One run per skeleton rather than per draw, so the draws of one skin
    // read one copy of its pose: a character drawn once per material uploads
    // its joints once.
    skeleton_joint_bases: []u32,

    node_animator: ?res.NodeAnimator,
    morph_animators: []res.MorphAnimator,
    morph_ready: usize,
    // Which prepass registration each draw reads through, by mesh index across
    // the level model and the props. Null is a mesh with no shape targets,
    // which is every mesh of most assets and every mesh of a prop.
    morph_registrations: []?u32,

    plan: DrawPlan,
    joint_storage: []gpu.frame_set.Joint,
    previous_joint_storage: []gpu.frame_set.Joint = &.{},
    joints_ready: bool = false,
    joint_total: u32,

    // Where this world puts the model. Identity unless a caller says otherwise:
    // static vertices are already in world space, a skinned mesh's bind
    // placement is in its joint matrices, and an anchored mesh's is in its
    // animator slot. It is kept rather than dropped because it is what an
    // instance matrix composes against, and only one order is correct.
    placement: zm.Mat,

    // Where each prop copy stands, one entry per entry of `plan.prop_runs`, or
    // null while it is hidden. Every copy starts hidden: a prop has no place
    // until the application gives it one.
    prop_placements: []?zm.Mat,
    // Which entries of `prop_placements` belong to each prop, in the order the
    // props were given.
    prop_slots: []const DrawPlan.Run,
    // Whether a placement has changed since `update` last took them, and
    // whether one had when it did. Two flags because the frame that reads the
    // second is the one `update` built: a prop placed from a component's
    // `update` hook moves in that frame, and the shadow decision is taken after
    // `update` has run.
    props_moved: bool,
    props_moved_in_frame: bool,

    // The level model's bind pose, which is what a camera frames on and a
    // shadow fit is built from. An animation can carry a draw outside it. No
    // prop is in it, because a prop has no extent until it is placed, so a prop
    // carried outside this sphere is outside the sun's fit as well. Nor is any
    // streamed draw, which comes and goes while the world runs: an application
    // that streams beyond these bounds gives the sun a box of its own.
    bounds: res.Aabb,
    sphere: res.Sphere,

    pub const Options = struct {
        capacity: gpu.frame_set.Capacity,
        placement: zm.Mat = zm.identity(),
        // Which document animation everything starts on, or null to open at the
        // bind pose with nothing playing.
        //
        // A document index, which is what a skin's and the rigid hierarchy's
        // clip lists are addressed by: both hold one entry per animation in the
        // document, so the same index is the same authored animation in both.
        // Morph templates are the exception and are described at `playClip`.
        clip: ?u16 = 0,
        // Drawn beside the model, each at the matrix `placeProp` last gave it.
        // Their materials follow the model's in the table, in this order.
        props: []const PropSource = &.{},
        // Geometry streamed in while the world runs, or null for none. See
        // `StreamedRegion`.
        streamed: ?Streamed = null,
        // The resident form of every level of detail of the level model's
        // meshes, mesh by mesh and finest first, as `Mesh.lods` lists them:
        // null exactly where a level is empty. Empty for a model without
        // levels.
        lod_meshes: []const ?*const gpu.Mesh = &.{},
    };

    pub const Streamed = struct {
        // Every streamed draw is a range of this mesh. Borrowed, as the
        // level's meshes are, and read by `setStreamed` for its two counts,
        // which are all the extent of its buffers the checks know. Rigid:
        // a skinned one is refused at init.
        mesh: *const gpu.Mesh,
        // Into the whole table: the level model's materials, then every
        // prop's. Its layer and face culling are read from it at init, as a
        // slot's are from its mesh's material.
        material: u32,
        // The most draws `setStreamed` may hold at once. Allocated at init and
        // never grown; the instance ring pays one record for the whole region
        // whatever this is.
        capacity: u32,
    };

    // A world with nothing in it, for an application whose picture is not made
    // of meshes.
    //
    // Not a degenerate case of `init`: that one takes a document and refuses an
    // empty one, because for an asset zero meshes is a model that failed to
    // parse rather than a scene. This is the other thing, and the two are
    // different enough to be different constructors.
    //
    // Every field is the empty value of its own type and none is `undefined`,
    // so `deinit` runs over this unchanged. Freeing a zero-length slice returns
    // immediately (std 0.17.1, `mem/Allocator.zig`, `Allocator.free`), which is
    // what makes that true without a branch anywhere in teardown.
    //
    // The bounds are a degenerate box at the origin, which is the convention
    // `res.Aabb.compute` already states for a mesh with no vertices.
    pub fn empty(allocator: Allocator) World {
        return .{
            .allocator = allocator,
            .meshes = &.{},
            .skeletons = &.{},
            .skeletons_ready = 0,
            .skin_of_mesh = &.{},
            .prop_skeletons = &.{},
            .prop_skeletons_ready = 0,
            .prop_skeleton_runs = &.{},
            .skeleton_joint_bases = &.{},
            .node_animator = null,
            .morph_animators = &.{},
            .morph_ready = 0,
            .morph_registrations = &.{},
            .plan = .{
                .candidates = &.{},
                .centres = &.{},
                .local_bounds = &.{},
                .prop_runs = &.{},
                .cullable = &.{},
                .drawn = &.{},
                .joint_bases = &.{},
                .matrices = &.{},
                .present = &.{},
                .keys = &.{},
                .order = &.{},
                .instances = &.{},
                .batch_storage = &.{},
                .record_storage = &.{},
                .vertex_sources = &.{},
            },
            .joint_storage = &.{},
            .joint_total = 0,
            .placement = zm.identity(),
            .prop_placements = &.{},
            .prop_slots = &.{},
            .props_moved = false,
            .props_moved_in_frame = false,
            .bounds = .{ .min = @splat(0), .max = @splat(0) },
            .sphere = .{ .centre = @splat(0), .radius = 0 },
        };
    }

    // Everything an asset got wrong is answered here, once, before a frame is
    // ever built. Past this point the per-frame path carries no check on
    // document data at all: a joint index, an anchor slot and a material index
    // are all indices into arrays this has already measured.
    pub fn init(
        allocator: Allocator,
        model: *const gltf.importer.Model,
        meshes: []const *const gpu.Mesh,
        morph_registrations: []const ?u32,
        options: Options,
    ) !World {
        if (model.meshes.len == 0) return error.NoGeometry;
        if (meshes.len != model.meshes.len) return error.MeshCountMismatch;
        if (morph_registrations.len != model.meshes.len) return error.MeshCountMismatch;

        for (model.meshes) |*mesh| {
            if (mesh.material >= model.materials.len) return error.MaterialIndexOutOfRange;
        }

        // Summed in `usize` and compared before anything is narrowed: the
        // instance capacity bounds the draws, and every draw index and material
        // index the plan carries is a u32. A copy repeats a prop's draws and
        // not its materials.
        var draws: usize = model.meshes.len;
        var materials: usize = model.materials.len;
        var copies: usize = 0;
        for (options.props) |prop| {
            try checkProp(prop.model);
            if (prop.meshes.len != prop.model.meshes.len) return error.MeshCountMismatch;
            const prop_draws = std.math.mul(usize, prop.model.meshes.len, prop.instances) catch
                return error.InstanceCapacityExceeded;
            draws = std.math.add(usize, draws, prop_draws) catch return error.InstanceCapacityExceeded;
            materials += prop.model.materials.len;
            copies += prop.instances;
        }
        // One record serves every streamed range, so the region costs the
        // instance ring one entry whatever its capacity.
        const records = draws + @intFromBool(options.streamed != null);
        if (records > options.capacity.instances) return error.InstanceCapacityExceeded;
        if (draws > std.math.maxInt(u32)) return error.InstanceCapacityExceeded;
        if (materials > std.math.maxInt(u32)) return error.TooManyMaterials;
        if (options.streamed) |source| {
            if (source.mesh.streams.skinned) return error.StreamedMeshSkinned;
            if (source.mesh.index_count == 0) return error.StreamedMeshWithoutIndices;
        }
        const streamed: ?struct { Streamed, *const res.MaterialInfo } = if (options.streamed) |source|
            .{ source, try streamedMaterial(model, options.props, source.material) }
        else
            null;

        // Every owning field starts empty rather than undefined, because the
        // errdefer below is `deinit` and it reads all of them. A field left
        // undefined here is one that teardown frees on the first failure.
        var self: World = .{
            .allocator = allocator,
            .meshes = model.meshes,
            .skeletons = &.{},
            .skeletons_ready = 0,
            .skin_of_mesh = &.{},
            .prop_skeletons = &.{},
            .prop_skeletons_ready = 0,
            .prop_skeleton_runs = &.{},
            .skeleton_joint_bases = &.{},
            .node_animator = null,
            .morph_animators = &.{},
            .morph_ready = 0,
            .morph_registrations = &.{},
            .plan = .{
                .candidates = &.{},
                .centres = &.{},
                .local_bounds = &.{},
                .prop_runs = &.{},
                .cullable = &.{},
                .drawn = &.{},
                .joint_bases = &.{},
                .matrices = &.{},
                .present = &.{},
                .keys = &.{},
                .order = &.{},
                .instances = &.{},
                .batch_storage = &.{},
                .record_storage = &.{},
                .vertex_sources = &.{},
            },
            .joint_storage = &.{},
            .joint_total = 0,
            .placement = options.placement,
            .prop_placements = &.{},
            .prop_slots = &.{},
            .props_moved = false,
            .props_moved_in_frame = false,
            .bounds = .{ .min = @splat(0), .max = @splat(0) },
            .sphere = .{ .centre = @splat(0), .radius = 0 },
        };
        errdefer self.deinit();

        try self.buildSkeletons(model);
        try self.buildPropSkeletons(options.props);
        try self.buildAnimators(model);
        self.morph_registrations = try allocator.alloc(?u32, draws);
        @memcpy(self.morph_registrations[0..model.meshes.len], morph_registrations);
        @memset(self.morph_registrations[model.meshes.len..], null);
        self.prop_placements = try allocator.alloc(?zm.Mat, copies);
        @memset(self.prop_placements, null);
        const prop_slots = try allocator.alloc(DrawPlan.Run, options.props.len);
        self.prop_slots = prop_slots;
        var slot: usize = 0;
        for (options.props, prop_slots) |prop, *slots| {
            slots.* = .{ .first = @intCast(slot), .count = prop.instances };
            slot += prop.instances;
        }

        // An anchor is a slot inside the rigid template, so geometry cannot
        // carry one unless the importer produced a template to resolve it
        // against. Answered here rather than at the first frame, where a missing
        // animator reads as an asset that simply does not move.
        for (model.meshes) |*mesh| {
            if (mesh.anchor != null and self.node_animator == null)
                return error.AnchoredMeshWithoutAnimator;
        }

        try checkLods(model, options.lod_meshes);
        try self.buildPlan(model, meshes, options.props, draws, streamed != null, options.capacity);
        try self.buildLods(model, meshes, options.lod_meshes);
        if (streamed) |region| try self.buildStreamed(region[0], region[1]);

        // Started last, so nothing is playing while the bounds above are taken:
        // those describe the bind pose, and a camera framed on a mid-clip pose
        // would frame on whichever moment init happened to reach.
        if (options.clip) |clip| {
            _ = try self.playClip(clip);
            // Morph weights are addressed by their own compacted list, so the
            // index above means nothing to them. The first clip is the only
            // one that can be named without the mapping `playClip` describes.
            for (self.morph_animators) |*animator| {
                if (animator.template.clips.len > 0) try animator.play(0);
            }
        }
        return self;
    }

    pub fn deinit(self: *World) void {
        const allocator = self.allocator;

        if (self.plan.streamed) |*region| {
            region.known.deinit(allocator);
            allocator.free(region.culled);
            allocator.free(region.visible);
            allocator.free(region.bounds);
            allocator.free(region.ranges);
        }
        allocator.free(self.prop_slots);
        allocator.free(self.prop_placements);
        allocator.free(self.plan.lod_runs);
        allocator.free(self.plan.lod_meshes);
        allocator.free(self.plan.lod_errors);
        allocator.free(self.plan.full_meshes);
        allocator.free(self.plan.prop_runs);
        allocator.free(self.plan.record_storage);
        allocator.free(self.plan.batch_storage);
        allocator.free(self.plan.vertex_sources);
        allocator.free(self.plan.instances);
        allocator.free(self.plan.order);
        allocator.free(self.plan.keys);
        allocator.free(self.plan.previous_present);
        allocator.free(self.plan.previous_matrices);
        allocator.free(self.plan.present);
        allocator.free(self.plan.matrices);
        allocator.free(self.plan.joint_bases);
        allocator.free(self.plan.drawn);
        allocator.free(self.plan.cullable);
        allocator.free(self.plan.local_bounds);
        allocator.free(self.plan.centres);
        allocator.free(self.plan.candidates);
        allocator.free(self.previous_joint_storage);
        allocator.free(self.joint_storage);

        allocator.free(self.morph_registrations);
        for (self.morph_animators[0..self.morph_ready]) |*animator| animator.deinit(allocator);
        allocator.free(self.morph_animators);
        if (self.node_animator) |*animator| animator.deinit(allocator);

        allocator.free(self.skeleton_joint_bases);
        allocator.free(self.prop_skeleton_runs);
        for (self.prop_skeletons[0..self.prop_skeletons_ready]) |*skeleton| skeleton.animator.deinit(allocator);
        allocator.free(self.prop_skeletons);

        allocator.free(self.skin_of_mesh);
        for (self.skeletons[0..self.skeletons_ready]) |*skeleton| skeleton.animator.deinit(allocator);
        allocator.free(self.skeletons);

        self.* = undefined;
    }

    // The frame's record, and the only place any of it is produced.
    //
    // The order below is the reason this is one function. Animation writes the
    // world transforms the plan reads; the plan produces the instance records
    // and batches; the joint array is packed from the poses animation just
    // evaluated. Any two of those swapped puts a frame on screen built from two
    // different moments, and every check that runs before the first frame stays
    // green while it happens.
    pub fn update(
        self: *World,
        morph_pass: *gpu.morph.MorphPass,
        frame_index: usize,
        frame_time: FrameTime,
        eye: res.Vec3,
        // The same matrix the frame's camera block is filled from. Taking it
        // rather than deriving one here is what keeps the frustum a draw is
        // culled against and the clip space it is drawn into the same camera.
        view_projection: zm.Mat,
        // The sun cascade the frame may bake, whose casters are ordered first
        // in each half; null for every draw.
        casters: ?zm.Mat,
    ) !FrameState {
        if (self.node_animator) |*animator| animator.update(frame_time.delta);
        for (self.morph_animators) |*animator| animator.update(frame_time.delta);

        // Between the two, and that is the whole reason the order is written
        // out here. A skeleton hanging below an animated node reads that node's
        // world transform from the rigid hierarchy, which the line above has
        // just advanced, and its own pass below composes against it. Advancing
        // the skeletons first would pose them against last frame's carrier.
        self.carrySkeletons();
        for (self.skeletons) |*skeleton| skeleton.animator.update(frame_time.delta);
        self.poseProps(frame_time.delta);

        // The weights reach the device through the prepass rather than through
        // an instance record, so this is their only path and it has to follow
        // the advance above.
        for (self.meshes, self.morph_registrations[0..self.meshes.len]) |*mesh, registration| {
            const index = registration orelse continue;
            const template = mesh.morph_template orelse continue;
            try morph_pass.writeWeights(frame_index, index, self.morph_animators[template].weights);
        }

        // Which slot the prepass writes and the draws read moves with the frame
        // index, so this precedes the rebuild that translates it into batches.
        try translate.fillVertexSources(
            morph_pass,
            self.morph_registrations,
            frame_index,
            self.plan.vertex_sources,
        );

        try self.plan.rebuild(
            self.meshes,
            if (self.node_animator) |*animator| animator else null,
            self.placement,
            self.prop_placements,
            eye,
            view_projection,
            casters,
        );
        self.props_moved_in_frame = self.props_moved;
        self.props_moved = false;

        self.packJoints();
        return .{
            .instances = self.plan.instances[0..self.plan.instance_count],
            .joints = self.joint_storage[0..self.joint_total],
            .previous_joints = self.previous_joint_storage[0..self.joint_total],
            .records = self.plan.records,
            .visible_records = self.plan.visible_records,
            .caster_runs = self.plan.caster_runs,
        };
    }

    // The transform above each skeleton that hangs below something the rigid
    // hierarchy moves.
    //
    // glTF 2.0, 3.7.3.2 keeps a skinned mesh node's own transform out of the
    // draw, and that is the rule everyone implements. It says nothing about the
    // chain above the joints, which does move the skeleton: `BrainStem` parents
    // its eighteen joints under a node carrying 1309 keys of translation,
    // rotation and scale, and freezing that node was this model animating its
    // limbs while standing still.
    //
    // Nothing to do for a document with no rigid animation, and nothing to do
    // for the skeletons whose chain really is static: they carry no links.
    fn carrySkeletons(self: *World) void {
        const animator = if (self.node_animator) |*node| node else return;
        for (self.skeletons) |*skeleton| {
            for (skeleton.prefix_links) |link| {
                skeleton.animator.pose.setRootPrefix(
                    link.slot,
                    animator.world_transforms[link.node_slot],
                );
            }
        }
    }

    // Carries every shown copy of a skinned prop to its placement and advances
    // its clip. The placement goes in above each root slot, where the rigid
    // hierarchy's carrier goes for a level skeleton, so it reaches the joint
    // matrices and the copy's draws keep an identity instance.
    //
    // A copy with nothing playing is evaluated anyway, because a new placement
    // reaches the joints only through an evaluation. A hidden copy is skipped
    // and its clip waits where it was until the copy is placed again.
    //
    // Public for the reason `packJoints` is.
    pub fn poseProps(self: *World, delta: f32) void {
        for (self.prop_skeleton_runs, self.prop_slots) |skeletons, slots| {
            if (skeletons.count == 0) continue;
            for (0..slots.count) |copy| {
                const placement = self.prop_placements[slots.first + copy] orelse continue;
                const first = skeletons.first + copy * skeletons.count;
                for (self.prop_skeletons[first..][0..skeletons.count]) |*skeleton| {
                    const pose = &skeleton.animator.pose;
                    for (pose.template.slot_parent, 0..) |parent, slot| {
                        if (parent == res.no_parent) pose.setRootPrefix(@intCast(slot), placement);
                    }
                    if (skeleton.animator.active_clip == null)
                        pose.evaluate()
                    else
                        skeleton.animator.update(delta);
                }
            }
        }
    }

    // Copies each drawn skeleton's joint transforms, whole, into the run the
    // offsets assigned it. A draw reads its skin's part of that run. The offsets
    // were planned once: they are a pure function of the skeletons being drawn,
    // and no draw is added or removed here.
    //
    // Public because `update` is the only caller and `update` needs a device,
    // which would leave the one place three arrays have to agree reachable by
    // nothing a test can run.
    pub fn packJoints(self: *World) void {
        if (self.joints_ready)
            @memcpy(self.previous_joint_storage[0..self.joint_total], self.joint_storage[0..self.joint_total]);
        const level = self.skeletons.len;
        for (self.skeletons, self.skeleton_joint_bases[0..level]) |*skeleton, base|
            self.packSkeleton(skeleton, base);
        // A hidden copy's run is copied as well: it holds the pose the copy was
        // left in, and nothing records it.
        for (self.prop_skeletons, self.skeleton_joint_bases[level..]) |*skeleton, base|
            self.packSkeleton(skeleton, base);
        if (!self.joints_ready)
            @memcpy(self.previous_joint_storage[0..self.joint_total], self.joint_storage[0..self.joint_total]);
        self.joints_ready = true;
    }

    fn packSkeleton(self: *World, skeleton: *const Skeleton, base: u32) void {
        if (base == scene.no_joint_base) return;
        const transforms = skeleton.animator.jointTransforms();
        for (self.joint_storage[base..][0..transforms.len], transforms) |*joint, transform|
            joint.* = gpu.mat4(transform);
    }

    // Starts one document animation everywhere it means something, and returns
    // how many animators took it.
    //
    // Skins and the rigid hierarchy share this index: each holds one clip per
    // animation in the document, so switching them together is what keeps a
    // character's limbs and the prop anchored to its hand on the same authored
    // animation. Switching only one of them was the state this replaces.
    //
    // Morph weights cannot follow it. The importer keeps only the animations
    // that drive a given node's weights and discards which document animation
    // each of them was, so there is no index to match against and the blend
    // stays on whatever it was started with. Aligning the two needs that
    // mapping to survive the import.
    pub fn playClip(self: *World, index: u16) !usize {
        var started: usize = 0;
        if (self.node_animator) |*animator| {
            if (index < animator.template.clips.len) {
                try animator.play(index);
                started += 1;
            }
        }
        for (self.skeletons) |*skeleton| {
            if (index < skeleton.animator.clips.len) {
                try skeleton.animator.play(index, .loop);
                started += 1;
            }
        }
        return started;
    }

    // How many document animations anything in this world can play. Skeletons
    // and the rigid hierarchy agree on it, so either one answers.
    pub fn clipCount(self: *const World) usize {
        if (self.node_animator) |*animator| return animator.template.clips.len;
        if (self.skeletons.len > 0) return self.skeletons[0].animator.clips.len;
        return 0;
    }

    pub fn activeClip(self: *const World) ?u16 {
        if (self.node_animator) |*animator| return animator.active_clip;
        if (self.skeletons.len > 0) return self.skeletons[0].animator.active_clip;
        return null;
    }

    // Starts one of a skinned prop's animations on one copy, from its
    // beginning, on every skin the copy has. The index is the prop document's,
    // as `playClip`'s is the level document's: every skin holds one clip per
    // animation in its document. Checked against every skin before any starts,
    // so a refused clip leaves the copy playing what it was.
    pub fn playPropClip(self: *World, prop: usize, copy: u32, clip: u16, mode: res.SkeletonAnimator.Mode) !void {
        const skeletons = try self.propSkeletons(prop, copy);
        for (skeletons) |*skeleton| {
            if (clip >= skeleton.animator.clips.len) return error.NoSuchClip;
        }
        for (skeletons) |*skeleton| try skeleton.animator.play(clip, mode);
    }

    // Whether a clip started `.once` on this copy has reached its last key.
    // The copy's skins started it together and advance by the same delta, so
    // the first answers for all of them.
    pub fn propClipFinished(self: *World, prop: usize, copy: u32) WorldError!bool {
        return (try self.propSkeletons(prop, copy))[0].animator.finished();
    }

    // Freezes one copy of a skinned prop in its current pose. It still follows
    // its placement.
    pub fn stopPropClip(self: *World, prop: usize, copy: u32) WorldError!void {
        for (try self.propSkeletons(prop, copy)) |*skeleton| skeleton.animator.stop();
    }

    // How many animations a skinned prop's document holds, or zero for a rigid
    // prop. Every copy and every skin of it agree.
    pub fn propClipCount(self: *const World, prop: usize) WorldError!usize {
        if (prop >= self.prop_skeleton_runs.len) return error.NoSuchProp;
        const run = self.prop_skeleton_runs[prop];
        if (run.count == 0 or self.prop_slots[prop].count == 0) return 0;
        return self.prop_skeletons[run.first].animator.clips.len;
    }

    fn propSkeletons(self: *World, prop: usize, copy: u32) WorldError![]Skeleton {
        if (prop >= self.prop_slots.len) return error.NoSuchProp;
        if (copy >= self.prop_slots[prop].count) return error.NoSuchPropInstance;
        const run = self.prop_skeleton_runs[prop];
        if (run.count == 0) return error.PropNotSkinned;
        return self.prop_skeletons[run.first + copy * run.count ..][0..run.count];
    }

    // Puts a prop copy where the frame being built draws it, and shows it if
    // it was hidden: `prop` in the order `Options.props` gave them, `copy`
    // below that prop's `instances`, and a row-vector model-to-world matrix.
    //
    // Read by the plan rebuild in `update`, which the loop runs after every
    // component's `update` hook and after the camera has been read. A prop
    // placed from that hook against this frame's camera is therefore drawn
    // with the camera it was placed against, not one frame behind it.
    pub fn placeProp(self: *World, prop: usize, copy: u32, placement: zm.Mat) WorldError!void {
        const current = try self.propSlot(prop, copy);
        if (current.*) |matrix| {
            // Exact comparison on purpose: a prop set to the same matrix every
            // frame has not moved, and anything else has.
            if (!@reduce(.Or, matrix[0] != placement[0]) and
                !@reduce(.Or, matrix[1] != placement[1]) and
                !@reduce(.Or, matrix[2] != placement[2]) and
                !@reduce(.Or, matrix[3] != placement[3])) return;
        }
        current.* = placement;
        if (self.propCasts(prop)) self.props_moved = true;
    }

    // Stops drawing a prop copy, from the frame being built on, until it is
    // placed again. Timed as `placeProp` is.
    pub fn hideProp(self: *World, prop: usize, copy: u32) WorldError!void {
        const current = try self.propSlot(prop, copy);
        if (current.* == null) return;
        current.* = null;
        if (self.propCasts(prop)) self.props_moved = true;
    }

    // Where one joint of a skinned prop copy stands in the world, as the last
    // `update` posed it: a row-vector matrix from the joint's frame, for
    // whatever an application carries on a bone. `skeleton` counts the copy's
    // skeletons and `joint` that skeleton's joints. A hidden copy's joint is
    // where the copy was left.
    pub fn propJointTransform(self: *World, prop: usize, copy: u32, skeleton: usize, joint: u16) WorldError!zm.Mat {
        const skeletons = try self.propSkeletons(prop, copy);
        if (skeleton >= skeletons.len) return error.NoSuchSkeleton;
        const pose = &skeletons[skeleton].animator.pose;
        if (joint >= pose.jointCount()) return error.JointIndexOutOfRange;
        return pose.world_transforms[pose.template.joint_slot[joint]];
    }

    // Replaces the streamed draws from the next `World.update` on. Timed as
    // `placeProp` is: a set given before it, from a component's `update` hook,
    // is drawn in that frame; one given after it, from a later hook, is drawn
    // from the next frame, the frame being built having already been planned
    // with the set before.
    //
    // The set this one replaces is last recorded by the frame before the first
    // that draws this one, so what its ranges name has to stay where it is
    // until that frame's slot has been waited on again. Every draw is checked
    // before any is written, so a refused set leaves the one before it drawn,
    // in every frame until a set is taken, and what its ranges name has to
    // stay where it is for all of them.
    //
    // A new set is not a caster move, which would rebake every cascade and
    // every local layer on every frame a streamer delivers, in flight every
    // frame. It records the box of the draws it adds instead
    // (`takeStreamedChange`), and the sun rebakes the cascades that box
    // touches, at a bounded rate. Without it, a cascade baked before a chunk
    // refined casts no shadow for what the chunk added until the camera moves
    // the cascade on. A local layer still
    // keeps the set of its last bake until a caster moves.
    pub fn setStreamed(self: *World, draws: []const StreamedDraw) StreamedError!void {
        const region = if (self.plan.streamed) |*region| region else return error.NoStreamedRegion;
        if (draws.len > region.ranges.len) return error.StreamedCapacityExceeded;
        const mesh = region.batch.mesh;
        for (draws) |draw| {
            try gpu.renderer.validateDrawRanges(mesh.index_count, mesh.vertex_count, &.{draw.range});
            if (!validBox(draw.bounds)) return error.StreamedBoundsInvalid;
        }
        region.known.clearRetainingCapacity();
        for (region.ranges[0..region.live]) |range| region.known.putAssumeCapacity(range, {});
        for (draws) |draw| {
            if (region.known.contains(draw.range)) continue;
            region.changed = if (region.changed) |box| .{ .min = @min(box.min, draw.bounds.min), .max = @max(box.max, draw.bounds.max) } else draw.bounds;
        }
        for (draws, region.ranges[0..draws.len], region.bounds[0..draws.len]) |draw, *range, *box| {
            range.* = draw.range;
            box.* = draw.bounds;
        }
        region.live = draws.len;
    }

    // The box of the streamed draws added since the last call, or null when
    // none was.
    pub fn takeStreamedChange(self: *World) ?res.Aabb {
        const region = if (self.plan.streamed) |*region| region else return null;
        defer region.changed = null;
        return region.changed;
    }

    // Whether moving a copy of `prop` can change a shadow. Every draw of a
    // prop takes its `shadow`, so the first copy's first draw answers. Called
    // only after `propSlot` has accepted the prop, so it has a copy.
    fn propCasts(self: *const World, prop: usize) bool {
        const run = self.plan.prop_runs[self.prop_slots[prop].first];
        return run.count > 0 and self.plan.candidates[run.first].casts;
    }

    fn propSlot(self: *World, prop: usize, copy: u32) WorldError!*?zm.Mat {
        if (prop >= self.prop_slots.len) return error.NoSuchProp;
        const slots = self.prop_slots[prop];
        if (copy >= slots.count) return error.NoSuchPropInstance;
        return &self.prop_placements[slots.first + copy];
    }

    // Whether anything the frame draws can move. A world where nothing does lets
    // the renderer bake its shadow map once instead of every frame.
    //
    // A prop counts in the frame it was moved and not otherwise, so a prop that
    // stands still costs no bake.
    pub fn castersMove(self: *const World) bool {
        // Only a casting prop's move counts (`placeProp`), so a held weapon
        // placed with `PropShadow.none` re-bakes nothing.
        if (self.props_moved_in_frame) return true;
        if (self.node_animator != null) return true;
        if (self.morph_animators.len > 0) return true;
        for (self.skeletons) |*skeleton| {
            if (skeleton.animator.clips.len > 0) return true;
        }
        // A shown copy of a casting skinned prop moves whenever a clip plays on
        // it; standing in a frozen pose it moves only when placed again, which
        // the flag above has counted.
        for (self.prop_skeleton_runs, self.prop_slots, 0..) |skeletons, slots, prop| {
            if (skeletons.count == 0 or slots.count == 0 or !self.propCasts(prop)) continue;
            for (0..slots.count) |copy| {
                if (self.prop_placements[slots.first + copy] == null) continue;
                const first = skeletons.first + copy * skeletons.count;
                for (self.prop_skeletons[first..][0..skeletons.count]) |*skeleton| {
                    if (skeleton.animator.active_clip != null) return true;
                }
            }
        }
        return false;
    }

    fn buildSkeletons(self: *World, model: *const gltf.importer.Model) !void {
        const allocator = self.allocator;

        // The whole slice at once, so teardown frees the allocation it was
        // given. `skeletons_ready` is what says how much of it holds an
        // animator.
        self.skeletons = try allocator.alloc(Skeleton, model.skins.len);
        for (model.skins, self.skeletons) |*source, *skeleton| {
            skeleton.* = .{
                // Every clip the document gave this skeleton, not the first:
                // which one plays is playback's choice and the world offers no
                // way to make it here.
                .animator = try .init(allocator, &source.skeleton, source.clips),
                .prefix_links = source.prefix_links,
            };
            self.skeletons_ready += 1;
        }

        self.skin_of_mesh = try allocator.alloc(?gltf.importer.SkinPlacement, model.meshes.len);
        for (model.meshes, self.skin_of_mesh) |*mesh, *slot| slot.* = try skinOf(mesh, self.skeletons);
    }

    // Every copy of a skinned prop gets a skeleton per skin of its model, built
    // from the same template and clips, so the copies share the asset and hold
    // a pose each. A prop's document has no rigid hierarchy (`checkProp`), so
    // nothing carries a prop skeleton but its placement.
    fn buildPropSkeletons(self: *World, props: []const PropSource) !void {
        const allocator = self.allocator;

        var total: usize = 0;
        for (props) |prop| {
            const copy_skeletons = std.math.mul(usize, prop.model.skins.len, prop.instances) catch
                return error.InstanceCapacityExceeded;
            total = std.math.add(usize, total, copy_skeletons) catch return error.InstanceCapacityExceeded;
        }
        if (total > std.math.maxInt(u32)) return error.InstanceCapacityExceeded;

        // Whole at once, filled one at a time, and torn down by the counter,
        // as `skeletons` is.
        self.prop_skeletons = try allocator.alloc(Skeleton, total);
        const runs = try allocator.alloc(DrawPlan.Run, props.len);
        self.prop_skeleton_runs = runs;
        for (props, runs) |prop, *run| {
            // Below `total`, which was checked against u32 above.
            run.* = .{ .first = @intCast(self.prop_skeletons_ready), .count = @intCast(prop.model.skins.len) };
            for (0..prop.instances) |_| {
                for (prop.model.skins) |*source| {
                    self.prop_skeletons[self.prop_skeletons_ready] = .{
                        .animator = try .init(allocator, &source.skeleton, source.clips),
                        .prefix_links = &.{},
                    };
                    self.prop_skeletons_ready += 1;
                }
            }
        }
    }

    fn buildAnimators(self: *World, model: *const gltf.importer.Model) !void {
        const allocator = self.allocator;

        // One rigid animator over the whole document: the template is one
        // hierarchy holding every dynamic node the default scene reaches, and a
        // mesh names the slot inside it that moves the mesh. Init propagates the
        // bind pose, so the world transforms are readable before a clip is ever
        // played.
        // The animator keeps this address for as long as it runs, so the model
        // has to outlive the world. It is the model that owns the box, which is
        // why passing the pointer on is enough and copying it would not be.
        if (model.node_animation) |template| {
            self.node_animator = try res.NodeAnimator.init(allocator, template);
        }

        self.morph_animators = try allocator.alloc(res.MorphAnimator, model.morph_templates.len);
        for (model.morph_templates, self.morph_animators) |*template, *animator| {
            animator.* = try res.MorphAnimator.init(allocator, template);
            self.morph_ready += 1;
        }
    }

    // How many pixels a metre covers one metre from the camera, for choosing
    // levels of detail from the next update on; null draws every mesh whole.
    pub fn setLodScale(self: *World, scale: ?f32) void {
        self.plan.lod_scale = scale;
    }

    // Raises the error a level of detail may show, in pixels, trading detail
    // at a distance for geometry; a positive number.
    pub fn setLodPixelError(self: *World, pixels: f32) error{InvalidLodPixelError}!void {
        if (!(pixels > 0) or !std.math.isFinite(pixels)) return error.InvalidLodPixelError;
        self.plan.lod_pixel_error = pixels;
    }

    fn buildLods(
        self: *World,
        model: *const gltf.importer.Model,
        meshes: []const *const gpu.Mesh,
        lod_meshes: []const ?*const gpu.Mesh,
    ) !void {
        if (lod_meshes.len == 0) return;
        const allocator = self.allocator;
        const runs = try allocator.alloc(DrawPlan.Run, model.meshes.len);
        self.plan.lod_runs = runs;
        self.plan.lod_meshes = try allocator.dupe(?*const gpu.Mesh, lod_meshes);
        const errors = try allocator.alloc(f32, lod_meshes.len);
        self.plan.lod_errors = errors;
        self.plan.full_meshes = try allocator.dupe(*const gpu.Mesh, meshes);
        var first: u32 = 0;
        for (model.meshes, runs) |mesh, *run| {
            run.* = .{ .first = first, .count = @intCast(mesh.lods.len) };
            for (mesh.lods, errors[first..][0..mesh.lods.len]) |lod, *error_metres| error_metres.* = lod.error_metres;
            first += run.count;
        }
    }

    fn buildPlan(
        self: *World,
        model: *const gltf.importer.Model,
        meshes: []const *const gpu.Mesh,
        props: []const PropSource,
        count: usize,
        // Whether a streamed region is drawn beside the slots, which costs one
        // more instance record and up to four more record batches.
        streamed: bool,
        capacity: gpu.frame_set.Capacity,
    ) !void {
        const allocator = self.allocator;
        const level_count = model.meshes.len;

        const candidates = try allocator.alloc(RecordPlan.Draw, count);
        self.plan.candidates = candidates;
        const centres = try allocator.alloc(res.Vec3, count);
        self.plan.centres = centres;
        const local_bounds = try allocator.alloc(res.Aabb, count);
        self.plan.local_bounds = local_bounds;
        const cullable = try allocator.alloc(bool, count);
        self.plan.cullable = cullable;
        const drawn = try allocator.alloc(bool, count);
        self.plan.drawn = drawn;
        @memset(drawn[0..level_count], true);
        const joint_bases = try allocator.alloc(u32, count);
        self.plan.joint_bases = joint_bases;
        var copies: usize = 0;
        for (props) |prop| copies += prop.instances;
        const prop_runs = try allocator.alloc(DrawPlan.Run, copies);
        self.plan.prop_runs = prop_runs;
        self.plan.matrices = try allocator.alloc(zm.Mat, count);
        self.plan.previous_matrices = try allocator.alloc(zm.Mat, count);
        self.plan.previous_present = try allocator.alloc(bool, count);
        @memset(self.plan.previous_present, false);
        self.plan.present = try allocator.alloc(bool, count);
        @memset(self.plan.present, true);
        self.plan.keys = try allocator.alloc(scene.DrawKey, count);
        self.plan.order = try allocator.alloc(u32, count);
        self.plan.instances = try allocator.alloc(gpu.frame_set.Instance, count + @intFromBool(streamed));
        self.plan.vertex_sources = try allocator.alloc(?gpu.mesh.VertexSource, count);
        self.plan.batch_storage = try allocator.alloc(RecordPlan.Batch, count);
        self.plan.record_storage = try allocator.alloc(gpu.renderer.RecordBatch, count + @as(usize, if (streamed) 4 else 0));
        self.plan.ordered = &.{};
        self.plan.batches = &.{};
        self.plan.records = &.{};
        @memset(self.plan.vertex_sources, null);

        for (
            model.meshes,
            meshes,
            candidates[0..level_count],
            self.plan.keys[0..level_count],
        ) |*mesh, resident, *candidate, *key| {
            candidate.* = drawFor(mesh, resident, model.materials, 0);
            key.* = keyFor(mesh, model.materials);
        }

        // Kept per mesh as well as unioned, because the blended run is ordered
        // by each draw's own distance from the eye and recomputing these beside
        // the plan would walk every vertex a second time.
        for (
            model.meshes,
            centres[0..level_count],
            local_bounds[0..level_count],
            cullable[0..level_count],
            0..,
        ) |
            *mesh,
            *centre,
            *box,
            *may_cull,
            index,
        | {
            var placed: res.Aabb = .compute(mesh.vertices);
            if (self.skin_of_mesh[index]) |skin|
                placed = scene.worldAabb(
                    placed,
                    self.skeletons[skin.skeleton].animator.jointTransforms()[skin.joint_offset],
                );
            centre.* = scene.sphereAroundAabb(placed).centre;
            box.* = placed;
            // A skinned mesh's box is its bind pose and a morphed mesh's is its
            // base shape, and in both cases the vertices leave it. Neither is
            // culled, so neither can vanish while it is on screen.
            may_cull.* = self.skin_of_mesh[index] == null and
                self.morph_registrations[index] == null;

            // The bind pose is what the bounds describe. An anchored mesh
            // reaches world space only through its animator slot, so unioning
            // its baked vertices directly would measure geometry sitting at the
            // anchor's origin instead of where the asset puts it.
            const bind = instanceMatrix(
                mesh.anchor,
                if (self.node_animator) |*animator| animator else null,
                self.placement,
            );
            const in_world = scene.worldAabb(placed, bind);
            self.bounds = if (index == 0) in_world else scene.unionAabb(self.bounds, in_world);
        }
        self.sphere = scene.sphereAroundAabb(self.bounds);

        // Which skeleton each draw reads and where its skin starts in it, and the
        // joint count of every skeleton some draw reads, indexed as
        // `skeleton_joint_bases` is. A draw's base is turned out once every
        // skeleton has its run.
        const DrawSkin = struct { skeleton: usize, joint_offset: u32 };
        const level_skeletons = self.skeletons.len;
        const skeleton_joints = try allocator.alloc(?u32, level_skeletons + self.prop_skeletons.len);
        defer allocator.free(skeleton_joints);
        @memset(skeleton_joints, null);
        const draw_skins = try allocator.alloc(?DrawSkin, count);
        defer allocator.free(draw_skins);
        @memset(draw_skins, null);
        for (self.skin_of_mesh, draw_skins[0..level_count]) |maybe_skin, *read| {
            const skin = maybe_skin orelse continue;
            skeleton_joints[skin.skeleton] = try skeletonJoints(&self.skeletons[skin.skeleton]);
            read.* = .{ .skeleton = skin.skeleton, .joint_offset = skin.joint_offset };
        }

        // Every prop's draws follow the level's, in prop order, one run per
        // copy. A prop's materials follow the level's once, whatever its copies,
        // because every copy reads the same table entries. `init` summed both
        // and checked them against u32, so the narrowing casts below cannot
        // truncate.
        var first: usize = level_count;
        var material_base: usize = model.materials.len;
        var run_index: usize = 0;
        for (props, self.prop_skeleton_runs) |prop, skeletons| {
            const draws = prop.model.meshes.len;
            for (prop_runs[run_index..][0..prop.instances], 0..) |*run, copy| {
                run.* = .{ .first = @intCast(first), .count = @intCast(draws) };
                const copy_first = skeletons.first + copy * skeletons.count;
                const copy_skeletons = self.prop_skeletons[copy_first..][0..skeletons.count];
                for (
                    prop.model.meshes,
                    prop.meshes,
                    candidates[first..][0..draws],
                    self.plan.keys[first..][0..draws],
                    centres[first..][0..draws],
                    local_bounds[first..][0..draws],
                    cullable[first..][0..draws],
                    drawn[first..][0..draws],
                    draw_skins[first..][0..draws],
                ) |*mesh, resident, *candidate, *key, *centre, *box, *may_cull, *camera, *read| {
                    candidate.* = drawFor(mesh, resident, prop.model.materials, @intCast(material_base));
                    candidate.casts = prop.shadow != .none;
                    key.* = keyFor(mesh, prop.model.materials);
                    box.* = .compute(mesh.vertices);
                    camera.* = prop.shadow != .only;
                    // Rigid, so the box is where the vertices are under
                    // whatever placement the frame gives it.
                    may_cull.* = true;
                    if (try skinOf(mesh, copy_skeletons)) |skin| {
                        // As a level skin's: the bind pose, where the
                        // vertices do not stay, so it is never culled.
                        box.* = scene.worldAabb(
                            box.*,
                            copy_skeletons[skin.skeleton].animator.jointTransforms()[skin.joint_offset],
                        );
                        may_cull.* = false;
                        const skeleton = level_skeletons + copy_first + skin.skeleton;
                        skeleton_joints[skeleton] = try skeletonJoints(&copy_skeletons[skin.skeleton]);
                        read.* = .{ .skeleton = skeleton, .joint_offset = skin.joint_offset };
                    }
                    centre.* = scene.sphereAroundAabb(box.*).centre;
                }
                first += draws;
            }
            run_index += prop.instances;
            material_base += prop.model.materials.len;
        }

        // Planned once: the offsets are a pure function of the skeletons being
        // drawn, and no draw is added or removed after this.
        self.skeleton_joint_bases = try allocator.alloc(u32, skeleton_joints.len);
        self.joint_total = try scene.assignJointOffsets(
            skeleton_joints,
            self.skeleton_joint_bases,
            @intCast(capacity.joints),
        );
        for (draw_skins, joint_bases) |maybe_skin, *base| {
            const skin = maybe_skin orelse {
                base.* = scene.no_joint_base;
                continue;
            };
            // Inside the skeleton's run, which `skinOf` checked the skin's run
            // against.
            base.* = self.skeleton_joint_bases[skin.skeleton] + skin.joint_offset;
        }
        self.joint_storage = try allocator.alloc(gpu.frame_set.Joint, capacity.joints);
        self.previous_joint_storage = try allocator.alloc(gpu.frame_set.Joint, self.joint_total);
    }

    fn buildStreamed(self: *World, source: Streamed, material: *const res.MaterialInfo) !void {
        const allocator = self.allocator;
        // Every slice starts empty and is replaced as it is allocated, so a
        // failure part way through leaves `deinit` freeing what exists.
        self.plan.streamed = .{
            .batch = .{
                .mesh = source.mesh,
                .material_index = source.material,
                // As `drawFor` reads it for a slot: doubleSided false means the
                // back faces are culled.
                .cull_mode = if (material.rendering.double_sided) .{} else .{ .back_bit = true },
                // Identity placement mirrors nothing.
                .front_face = .counter_clockwise,
                .first_instance = 0,
                .instance_count = 1,
            },
            .ranges = &.{},
            .bounds = &.{},
            .visible = &.{},
            .culled = &.{},
        };
        const region = &self.plan.streamed.?;
        region.ranges = try allocator.alloc(gpu.renderer.DrawRange, source.capacity);
        region.bounds = try allocator.alloc(res.Aabb, source.capacity);
        region.visible = try allocator.alloc(gpu.renderer.DrawRange, source.capacity);
        region.culled = try allocator.alloc(gpu.renderer.DrawRange, source.capacity);
        try region.known.ensureTotalCapacity(allocator, source.capacity);
    }
};

// The streamed region's material, from the one table the renderer holds: the
// level model's materials, then every prop's in prop order. Refused past the
// table's end, and refused when it blends.
fn streamedMaterial(
    model: *const gltf.importer.Model,
    props: []const PropSource,
    index: u32,
) WorldError!*const res.MaterialInfo {
    var rest: usize = index;
    const material = found: {
        if (rest < model.materials.len) break :found &model.materials[rest];
        rest -= model.materials.len;
        for (props) |prop| {
            if (rest < prop.model.materials.len) break :found &prop.model.materials[rest];
            rest -= prop.model.materials.len;
        }
        return error.StreamedMaterialOutOfRange;
    };
    if (material.rendering.alpha_mode == .blend) return error.StreamedMaterialBlended;
    return material;
}

fn validBox(box: res.Aabb) bool {
    inline for (0..3) |axis| {
        if (!std.math.isFinite(box.min[axis]) or !std.math.isFinite(box.max[axis])) return false;
        if (box.min[axis] > box.max[axis]) return false;
    }
    return true;
}

// One draw's fixed state, from its mesh and the material table it indexes.
// `material_base` is where that table starts in the one the renderer holds.
fn drawFor(
    mesh: *const gltf.importer.Mesh,
    resident: *const gpu.Mesh,
    materials: []const res.MaterialInfo,
    material_base: u32,
) RecordPlan.Draw {
    return .{
        .mesh = resident,
        .material = material_base + mesh.material,
        // Section 3.9.5: doubleSided false means the back faces are culled, and
        // true means neither side is. What makes reading it safe is that the
        // winding is settled on both sides of the load: the importer
        // reverses a mirrored primitive's corners, and `rebuild` carries the
        // instance matrix's sign into `front_face` for the recorder to set.
        //
        // Skinned geometry is the exception and keeps both sides. Its joint
        // matrices can mirror a vertex without the instance matrix saying so,
        // and they are per vertex, so no state on this draw can answer for its
        // winding. Dropping a side there would drop parts of a character rather
        // than the back of a surface.
        .face_culling = if (mesh.skin != null or materials[mesh.material].rendering.double_sided)
            .none
        else
            .back,
        // Overwritten every frame by `rebuild` before anything reads it. Named
        // rather than left undefined so that a plan built and never rebuilt is
        // still a plan and not a trap.
        .front_face = .counter_clockwise,
    };
}

fn keyFor(mesh: *const gltf.importer.Mesh, materials: []const res.MaterialInfo) scene.DrawKey {
    return .{
        .layer = switch (materials[mesh.material].rendering.alpha_mode) {
            .@"opaque", .mask => .solid,
            .blend => .blended,
        },
        .depth = undefined,
    };
}

// What a level of detail may move a surface by on screen before a finer one
// is drawn instead, unless the application says otherwise: one pixel, where
// the change is below what the eye can tell from aliasing.
pub const default_lod_pixel_error: f32 = 1;

// Answered at init so the frame's choice indexes without a check: one entry
// per level, null exactly for an empty one, and errors that are numbers and
// never fall from one level to the next, which the choice's early stop needs.
fn checkLods(model: *const gltf.importer.Model, lod_meshes: []const ?*const gpu.Mesh) !void {
    var total: usize = 0;
    for (model.meshes) |mesh| total += mesh.lods.len;
    if (lod_meshes.len != total) return error.LodCountMismatch;
    if (total > std.math.maxInt(u32)) return error.LodCountMismatch;
    var at: usize = 0;
    for (model.meshes) |mesh| {
        if (mesh.lods.len > 0 and (mesh.anchor != null or mesh.skin != null or mesh.morph != null))
            return error.LodOnMovingMesh;
        var floor: f32 = 0;
        for (mesh.lods) |lod| {
            if ((lod.indices.len == 0) != (lod_meshes[at] == null)) return error.LodCountMismatch;
            if (!(lod.error_metres >= floor) or !std.math.isFinite(lod.error_metres)) return error.LodErrorInvalid;
            floor = lod.error_metres;
            at += 1;
        }
    }
}

fn distanceToBox(point: res.Vec3, box: res.Aabb) f32 {
    const nearest = @min(@max(point, box.min), box.max);
    const offset = point - nearest;
    return @sqrt(@reduce(.Add, offset * offset));
}

// The most the matrix stretches a length, from its basis rows: zmath maps a
// row vector, so the first three rows are where the axes go.
fn largestScale(matrix: zm.Mat) f32 {
    var most: f32 = 0;
    for (0..3) |row| most = @max(most, zm.length3(matrix[row])[0]);
    return most;
}

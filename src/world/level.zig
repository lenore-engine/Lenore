const std = @import("std");
const gltf = @import("lenore-gltf");
const gpu = @import("lenore-gpu");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const zm = @import("zmath");

const env = @import("../3d/environment.zig");
const images = @import("../3d/images.zig");
const time_module = @import("../time.zig");
const world_module = @import("state.zig");

const Allocator = std.mem.Allocator;
const PhaseTimer = time_module.PhaseTimer;
const World = world_module.World;

// One model, resident, and the props drawn beside it.
//
// The split against the engine is lifetime and nothing else. Everything here
// belongs to the model that was opened and dies with it; the device, the caches
// and the renderer outlive it, because a viewer that walks a corpus opens one
// device and many models. That is why the renderer is not here: it takes a
// material capacity rather than a count, so it is sized once for the largest
// model a run will meet and written into per level.
//
// What is not solved: the morph prepass has no way to give a registration back,
// so a second level registers on top of the first. Walking a corpus through one
// prepass needs that, and it belongs to `lenore-gpu`.

pub const LevelError = error{
    LightmapExtentMismatch,
    NoMaterials,
    TooManyMeshes,
    TooManyMaterials,
    UploadedMeshMissing,
    UploadedTextureSetMissing,
};

// Where opening a model spent itself. The phases are the engine's; what they
// are called in a report is the caller's.
pub const Timings = struct {
    upload_ns: u64 = 0,
    // Full waits on the graphics queue the upload took. The number that says
    // whether the staging ceiling is set too low for this model.
    upload_stalls: u32 = 0,
    world_ns: u64 = 0,
    environment_ns: u64 = 0,
    lightmap_ns: u64 = 0,
};

// What the level needs from the device that outlives it.
pub const Deps = struct {
    io: std.Io,
    clock: platform.Clock,
    context: *const gpu.Context,
    memory: *gpu.MemoryAllocator,
    staging: *gpu.StagingPool,
    setup_pool: *const gpu.commands.OneShotPool,
    textures: *gpu.TextureCache,
    morph_pass: *gpu.morph.MorphPass,
};

pub const Options = struct {
    capacity: gpu.frame_set.Capacity,
    placement: zm.Mat = zm.identity(),
    clip: ?u16 = 0,
    // Models drawn beside this one, each at the matrix the application gives it
    // through `World.placeProp`. They are uploaded in the same batch, their
    // materials follow this model's in the one table the renderer indexes, and
    // their draws share its plan and its instance capacity.
    props: []const Prop = &.{},
    // Geometry the application streams in while the level runs, drawn as
    // ranges of one mesh through `World.setStreamed`. The mesh is the
    // application's and nothing here uploads it; the material is an index into
    // the same table, this model's materials then every prop's.
    streamed: ?world_module.World.Streamed = null,
};

pub const Prop = struct {
    // Borrowed, and it has to outlive the level for the reason the level's own
    // model does: `install` reads its materials.
    model: *const gltf.importer.Model,
    // What this model's images are cached under, in front of the keys its
    // document gives them. Read only while the level is opened. It has to tell
    // this model apart from every other one resident at the same time, and two
    // levels opening the same prop under the same name share its images.
    name: []const u8,
    // How many copies of the model can be drawn at once, each placed or hidden
    // through the world on its own. They share the upload, the images and the
    // materials; each costs only its draws in the instance capacity.
    instances: u32 = 1,
    shadow: world_module.PropShadow = .casts,
};

// What a level keeps of each prop beyond its draws, which the world holds.
const LoadedProp = struct {
    model: *const gltf.importer.Model,
    instances: u32,
    shadow: world_module.PropShadow,
    image_loader: images.ImageLoader,
    image_records: []images.ImageRecord,
    image_report: images.Report,

    const empty: LoadedProp = .{
        .model = undefined,
        .instances = 0,
        .shadow = .casts,
        .image_loader = .{ .uses = &.{}, .bound = &.{} },
        .image_records = &.{},
        .image_report = .{ .records = &.{} },
    };

    fn deinit(self: *LoadedProp, allocator: Allocator) void {
        allocator.free(self.image_records);
        self.image_loader.deinit(allocator);
    }
};

const LoadedLightmap = struct {
    source: gpu.lightmap.Lightmap,
    keys: [2][]u8,

    fn release(self: *const LoadedLightmap, allocator: Allocator, textures: *gpu.TextureCache) void {
        for (self.keys) |key| {
            textures.release(key);
            allocator.free(key);
        }
    }
};

pub const Level = struct {
    allocator: Allocator,

    storage: gpu.resources.ResourceStorage,
    uploaded: gpu.upload.Uploaded,
    // Resolved after every insertion that can grow storage. Nothing is added
    // during the frame loop, so these stay valid for the level's life.
    meshes: []*const gpu.Mesh,
    // Every level of detail of the model's meshes, in `Mesh.lods` order, null
    // for an empty level. Their meshes follow the props' in `meshes`.
    lod_meshes: []?*const gpu.Mesh = &.{},

    image_loader: images.ImageLoader,
    image_records: []images.ImageRecord,
    image_report: images.Report,

    // In the order `Options.props` gave them, which is also the order of their
    // meshes in `meshes` and of their materials in `packed_materials`.
    props: []LoadedProp,

    // The packed array every fragment indexes. One buffer for the whole scene
    // rather than one per material: what selects a record is the index the
    // instance carries, not which descriptor set is bound.
    packed_materials: []gpu.materials.MaterialData,
    morph_registrations: []?u32,
    // Meshes whose shape targets did not fit the prepass. They draw at their
    // bind shape, which is a model too large for the viewer rather than a fault
    // in it, so the count is reported and not fatal.
    morph_overflow: usize,

    world: World,
    environment: ?env.Loaded,

    // Light computed somewhere other than this frame, for the surfaces that
    // carry a second UV set. Irradiance and its signed directional correction
    // are separate images with the same extent. The engine neither produces
    // them nor knows how they were produced: an application sets them before
    // the level is installed, and what they name may be images baked offline or
    // ones a pass is still writing into.
    //
    // Null is a level lit entirely by the lights it declares, which is what
    // every application that does not bake gets without saying anything.
    lightmap: ?LoadedLightmap = null,

    timings: Timings,

    // A level that holds nothing, for an application that draws without an
    // asset: a fullscreen effect, or a simulation that produces its own
    // geometry.
    //
    // The loop still needs one. It advances a world, decides a shadow bake from
    // it and hands it to every driver hook, and an application writing its own
    // loop instead would be a second copy of the twenty decisions this engine
    // exists to have only once.
    //
    // Nothing here touches the device, so it takes no `Deps` and cannot fail.
    // The frame that draws it records no batches and the whole picture comes
    // from whatever the driver records.
    pub fn empty(allocator: Allocator) Level {
        return .{
            .allocator = allocator,
            .storage = .empty,
            .uploaded = .{ .meshes = .empty, .texture_sets = .empty, .texture_keys = .empty },
            .meshes = &.{},
            .image_loader = .{ .uses = &.{}, .bound = &.{} },
            .image_records = &.{},
            .image_report = .{ .records = &.{} },
            .props = &.{},
            .packed_materials = &.{},
            .morph_registrations = &.{},
            .morph_overflow = 0,
            .world = .empty(allocator),
            .environment = null,
            .timings = .{},
        };
    }

    pub fn init(
        allocator: Allocator,
        deps: Deps,
        model: *const gltf.importer.Model,
        options: Options,
    ) !Level {
        if (model.materials.len == 0) return error.NoMaterials;
        if (model.meshes.len > std.math.maxInt(u32)) return error.TooManyMeshes;
        if (model.materials.len > std.math.maxInt(u32)) return error.TooManyMaterials;
        for (options.props) |prop| try world_module.checkProp(prop.model);

        var timer: PhaseTimer = .begin(deps.clock);

        // Every owning field starts empty, because the errdefer below is
        // `deinit` and it reads all of them.
        var self: Level = .{
            .allocator = allocator,
            .storage = .empty,
            .uploaded = .{ .meshes = .empty, .texture_sets = .empty, .texture_keys = .empty },
            .meshes = &.{},
            .image_loader = .{ .uses = &.{}, .bound = &.{} },
            .image_records = &.{},
            .image_report = .{ .records = &.{} },
            .props = &.{},
            .packed_materials = &.{},
            .morph_registrations = &.{},
            .morph_overflow = 0,
            .world = undefined,
            .environment = null,
            .timings = .{},
        };
        // `world` is the one field teardown cannot be handed empty, so it is
        // tracked rather than guessed.
        var world_built = false;
        errdefer self.release(deps.textures, world_built);

        self.image_loader = try .init(allocator, model, "");
        self.image_records = try allocator.alloc(images.ImageRecord, model.images.len);
        @memset(self.image_records, .{});
        self.image_report = .{ .records = self.image_records };

        self.props = try allocator.alloc(LoadedProp, options.props.len);
        @memset(self.props, .empty);
        var material_count: usize = model.materials.len;
        for (options.props, self.props) |source, *prop| {
            prop.model = source.model;
            prop.instances = source.instances;
            prop.shadow = source.shadow;
            prop.image_loader = try .init(allocator, source.model, source.name);
            prop.image_records = try allocator.alloc(images.ImageRecord, source.model.images.len);
            @memset(prop.image_records, .{});
            prop.image_report = .{ .records = prop.image_records };
            material_count += source.model.materials.len;
        }

        try self.upload(deps, model);
        self.timings.upload_ns = timer.split();

        self.packed_materials = try allocator.alloc(gpu.materials.MaterialData, material_count);
        var packed_index: usize = 0;
        for (model.materials) |*source| {
            self.packed_materials[packed_index] = .fromInfo(source);
            packed_index += 1;
        }
        for (self.props) |*prop| {
            for (prop.model.materials) |*source| {
                self.packed_materials[packed_index] = .fromInfo(source);
                packed_index += 1;
            }
        }

        try self.registerMorph(deps, model);

        const prop_sources = try allocator.alloc(world_module.PropSource, self.props.len);
        defer allocator.free(prop_sources);
        var first_mesh: usize = model.meshes.len;
        for (self.props, prop_sources) |*prop, *source| {
            const count = prop.model.meshes.len;
            source.* = .{
                .model = prop.model,
                .meshes = self.meshes[first_mesh..][0..count],
                .instances = prop.instances,
                .shadow = prop.shadow,
            };
            first_mesh += count;
        }
        self.world = try .init(
            allocator,
            model,
            self.meshes[0..model.meshes.len],
            self.morph_registrations,
            .{
                .capacity = options.capacity,
                .placement = options.placement,
                .clip = options.clip,
                .props = prop_sources,
                .streamed = options.streamed,
                .lod_meshes = self.lod_meshes,
            },
        );
        world_built = true;
        self.timings.world_ns = timer.split();
        return self;
    }

    // Releases a level the engine never took. The cache is named because a
    // level holds references into it and gives them back here, not because
    // ownership is split: the images belong to the cache, which counts them,
    // and a level that drew no asset gives back none.
    //
    // A level that was installed goes back through `Engine.unload` instead,
    // which has three other owners to ask first. The two are not
    // interchangeable in either direction: unloading one the renderer never
    // took would clear material records belonging to whatever is installed.
    pub fn deinit(self: *Level, textures: *gpu.TextureCache) void {
        self.release(textures, true);
    }

    fn release(self: *Level, textures: *gpu.TextureCache, world_built: bool) void {
        const allocator = self.allocator;

        if (self.environment) |*loaded| loaded.release(textures);
        if (self.lightmap) |*loaded| loaded.release(allocator, textures);
        if (world_built) self.world.deinit();

        allocator.free(self.morph_registrations);
        allocator.free(self.packed_materials);
        allocator.free(self.image_records);
        self.image_loader.deinit(allocator);
        for (self.props) |*prop| prop.deinit(allocator);
        allocator.free(self.props);
        allocator.free(self.meshes);
        allocator.free(self.lod_meshes);

        self.uploaded.deinit(allocator, &self.storage, textures);
        self.storage.deinit(allocator);
        self.* = undefined;
    }

    // Reads the prefiltered environment this level is lit and backed by.
    //
    // Outside the upload batch, and not for want of room: the batch is a
    // transaction, and an environment that fails to load should not roll the
    // scene back with it.
    pub fn openEnvironment(self: *Level, deps: Deps, directory: []const u8) !void {
        var timer: PhaseTimer = .begin(deps.clock);
        self.environment = try env.load(
            self.allocator,
            deps.io,
            deps.context,
            deps.staging,
            deps.textures,
            deps.setup_pool,
            directory,
        );
        self.timings.environment_ns = timer.split();
    }

    // Takes a lighting cache into device memory and binds it as this level's.
    //
    // The formats are fixed rather than asked for. Irradiance is RGBA16F because
    // an eight-bit value clamps at one, which is a small fraction of what a lit
    // surface receives. Direction is packed RGB10 so three coefficients cost
    // four bytes per texel; the coefficients are signed but the format is the
    // unsigned one, because the signed form of this packed format is optional
    // for sampled images and RDNA3 does not offer it. The producer stores the
    // same signed lattice biased by half its range, which keeps decoding affine
    // and so lets hardware bilinear filtering stay correct. Byte counts that
    // disagree with either format are refused by the upload path rather than
    // uploaded askew.
    //
    // The keys are the caller's because identity is: the cache returns the image
    // already under that name, and two different bakes under one name is a
    // mistake only the caller can see. They are copied because release happens
    // with the level, after the caller's slices may have gone away.
    //
    // Call before `install`, which is what writes the descriptor.
    pub fn uploadLightmap(
        self: *Level,
        deps: Deps,
        keys: [2][]const u8,
        irradiance: gpu.Raw,
        direction: gpu.Raw,
    ) !void {
        if (irradiance.width != direction.width or irradiance.height != direction.height)
            return error.LightmapExtentMismatch;

        var owned_keys: [2][]u8 = undefined;
        owned_keys[0] = try self.allocator.dupe(u8, keys[0]);
        errdefer self.allocator.free(owned_keys[0]);
        owned_keys[1] = try self.allocator.dupe(u8, keys[1]);
        errdefer self.allocator.free(owned_keys[1]);

        var timer: PhaseTimer = .begin(deps.clock);
        var setup: gpu.Transfer = try .begin(
            deps.context,
            deps.setup_pool.handle,
            deps.staging,
        );
        defer setup.deinit();

        const irradiance_bound = try deps.textures.acquireRaw(
            keys[0],
            irradiance,
            .r16g16b16a16_sfloat,
            gpu.lightmap.sampler_config,
            &setup,
        );
        errdefer deps.textures.release(keys[0]);
        const direction_bound = try deps.textures.acquireRaw(
            keys[1],
            direction,
            .a2b10g10r10_unorm_pack32,
            gpu.lightmap.sampler_config,
            &setup,
        );
        errdefer deps.textures.release(keys[1]);

        // Both references have to outlive this submission: releasing either one
        // sooner destroys an image a recorded copy still names.
        try setup.finish();

        if (self.lightmap) |*loaded| loaded.release(self.allocator, deps.textures);
        self.lightmap = .{
            .source = .{ .irradiance = irradiance_bound, .direction = direction_bound },
            .keys = owned_keys,
        };
        self.timings.lightmap_ns = timer.split();
    }

    pub const InstallTarget = union(enum) {
        reference: *gpu.Renderer,
        frame_zero: *gpu.frame3d.Frame,
    };

    // Writes this level into the device objects that outlive it: one descriptor
    // set per material and the packed record buffer. Only the reference target
    // installs environment and lightmap bindings.
    //
    // Separate from `init` because those objects are the engine's and are sized
    // for a capacity rather than for this model, so opening a level and
    // installing one are different moments.
    pub fn install(
        self: *const Level,
        model: *const gltf.importer.Model,
        target: InstallTarget,
        materials: *gpu.materials.MaterialStorage,
        textures: *gpu.TextureCache,
    ) !void {
        // One set per material, in the table's order: the model's, then each
        // prop's. `World.init` refused a table whose indices outgrow a u32.
        var index: u32 = 0;
        const sets = self.uploaded.texture_sets.items;
        for (model.materials) |*material| {
            try self.installMaterial(target, sets, index, material);
            index += 1;
        }
        for (self.props) |*prop| {
            for (prop.model.materials) |*material| {
                try self.installMaterial(target, sets, index, material);
                index += 1;
            }
        }

        // Nothing has been submitted for this level yet, so the cold-path
        // requirement that no frame be reading the buffer is met by there being
        // no frame.
        try materials.upload(self.packed_materials);
        const renderer = switch (target) {
            .frame_zero => |frame| {
                frame.setMaterialBuffer(materials);
                return;
            },
            .reference => |renderer| renderer,
        };
        renderer.setMaterialBuffer(materials);

        // Without an environment every image-based term is exactly zero rather
        // than approximately so, which is a supported state and not a degraded
        // one.
        renderer.setEnvironment(if (self.environment) |*loaded|
            loaded.environment
        else
            try gpu.environment.Environment.neutral(textures));

        // Without a cache the term is exactly zero rather than approximately so,
        // on the same footing as the environment above. The descriptor is
        // written either way, because one a fragment can reach has to name a
        // real image whether or not the value is used.
        renderer.setLightmap(if (self.lightmap) |loaded|
            loaded.source
        else
            try gpu.lightmap.Lightmap.none(textures));
    }

    fn installMaterial(
        self: *const Level,
        target: InstallTarget,
        sets: []const gpu.resources.TextureSetHandle,
        index: u32,
        material: *const res.MaterialInfo,
    ) !void {
        if (index >= sets.len) return error.UploadedTextureSetMissing;
        const set = self.storage.textureSet(sets[index]) orelse return error.UploadedTextureSetMissing;
        switch (target) {
            .reference => |renderer| try renderer.setMaterialTextures(index, set, .forMaterial(material)),
            .frame_zero => |frame| try frame.setMaterialTextures(index, set, material.rendering.alpha_mode),
        }
    }

    // Whether the environment is something to draw behind the model. With none
    // loaded the cube behind it is the black fallback, so a background draw
    // would put black over a black clear.
    pub fn hasEnvironment(self: *const Level) bool {
        return self.environment != null;
    }

    fn upload(self: *Level, deps: Deps, model: *const gltf.importer.Model) !void {
        const allocator = self.allocator;

        var batch = try gpu.upload.Batch.begin(
            allocator,
            deps.context,
            deps.memory,
            &self.storage,
            deps.textures,
            deps.staging,
            deps.setup_pool.handle,
        );
        {
            errdefer batch.deinit();

            for (model.meshes) |*mesh| try addMesh(&batch, mesh);
            for (self.props) |*prop| {
                for (prop.model.meshes) |*mesh| try addMesh(&batch, mesh);
            }
            for (model.meshes) |*mesh| {
                for (mesh.lods) |*lod| {
                    if (lod.indices.len > 0) try addLod(&batch, mesh, lod);
                }
            }

            // Images before materials. An image is decoded once and uploaded
            // once per slot interpretation; a pass over materials would decode
            // once per naming instead.
            try self.image_loader.load(
                allocator,
                deps.io,
                deps.clock,
                &batch,
                model,
                &self.image_report,
            );
            for (self.props) |*prop| {
                try prop.image_loader.load(
                    allocator,
                    deps.io,
                    deps.clock,
                    &batch,
                    prop.model,
                    &prop.image_report,
                );
            }

            // Nothing is decoded or uploaded here: a slot names an image the
            // passes above made resident and the sampler this use wants. In
            // the material table's order, which `install` walks.
            for (model.materials) |*material| {
                _ = try batch.addTextureSet(try self.image_loader.textureSet(model, material));
            }
            for (self.props) |*prop| {
                for (prop.model.materials) |*material| {
                    _ = try batch.addTextureSet(try prop.image_loader.textureSet(prop.model, material));
                }
            }
            // Read before finishing, which consumes the batch. Only a
            // reservation raises the count, so it is already final.
            self.timings.upload_stalls = batch.transfer.flushes;
            self.uploaded = try batch.finish();
        }

        // Every mesh the batch took: the model's, the props', then the
        // model's levels of detail.
        self.meshes = try allocator.alloc(*const gpu.Mesh, self.uploaded.meshes.items.len);
        for (self.uploaded.meshes.items, self.meshes) |handle, *resident| {
            resident.* = self.storage.mesh(handle) orelse return error.UploadedMeshMissing;
        }

        var lod_count: usize = 0;
        for (model.meshes) |*mesh| lod_count += mesh.lods.len;
        self.lod_meshes = try allocator.alloc(?*const gpu.Mesh, lod_count);
        var uploaded = model.meshes.len;
        for (self.props) |*prop| uploaded += prop.model.meshes.len;
        var at: usize = 0;
        for (model.meshes) |*mesh| {
            for (mesh.lods) |*lod| {
                self.lod_meshes[at] = if (lod.indices.len > 0) self.meshes[uploaded] else null;
                if (lod.indices.len > 0) uploaded += 1;
                at += 1;
            }
        }
    }

    fn registerMorph(self: *Level, deps: Deps, model: *const gltf.importer.Model) !void {
        self.morph_registrations = try self.allocator.alloc(?u32, model.meshes.len);
        @memset(self.morph_registrations, null);

        // The model's meshes only: a prop has no shape targets.
        for (
            model.meshes,
            self.meshes[0..model.meshes.len],
            self.morph_registrations,
        ) |*mesh, resident, *registration| {
            if (mesh.morph == null) continue;
            registration.* = deps.morph_pass.register(deps.memory, resident) catch |err| switch (err) {
                error.MeshCapacityExceeded, error.WeightCapacityExceeded => {
                    self.morph_overflow += 1;
                    continue;
                },
                else => return err,
            };
        }
    }
};

// A level of detail draws under its mesh's material and streams, and never
// morphs: only a static mesh is given levels.
fn addLod(batch: *gpu.upload.Batch, mesh: *const gltf.importer.Mesh, lod: *const gltf.importer.Lod) !void {
    _ = try batch.addMesh(u32, .{
        .vertices = lod.vertices,
        .indices = lod.indices,
        .streams = mesh.streams,
        .morph = null,
    });
}

fn addMesh(batch: *gpu.upload.Batch, mesh: *const gltf.importer.Mesh) !void {
    _ = try batch.addMesh(u32, .{
        .vertices = mesh.vertices,
        .indices = mesh.indices,
        .streams = mesh.streams,
        // A mesh with no targets passes null and gets no morph buffer, which is
        // what `MorphPass.register` refuses as NotMorphed.
        .morph = if (mesh.morph) |deltas| .{
            .positions = deltas.positions,
            .normals = deltas.normals,
            .target_count = deltas.target_count,
        } else null,
    });
}

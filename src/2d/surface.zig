const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const font = @import("../text/fonts.zig");
const shaders = @import("../shaders.zig");

const Allocator = std.mem.Allocator;
const log = std.log.scoped(.surface2d);

// Drawing a two-dimensional application: the device its surfaces share, and one
// surface's half of drawing.
//
// `Device` holds what is the same for every surface: the context, device
// memory, the faces, the images whose texels change while they are drawn, and
// the images the application uploads. `Surface` holds what one surface needs of
// its own: a swapchain, the overlay pass drawing straight into it and the frames
// in flight. A popup or a second window is a second `Surface` on the same
// `Device`, so it costs a swapchain and not a second device.
//
// There is no scene and no tone operator under the overlay, which is what
// separates this from `Engine`. The draw list is display colour already, so the
// presentable image is cleared and the list is the whole picture.
//
// A frame is drawn when the caller asks for one and at no other time. Nothing
// here runs on a clock.

// Two, so that a frame can be built while the one before it is still being
// read by the device. A surface that redraws once a minute never has two in
// flight, and one that animates does.
const frames_in_flight = 2;

// The glyph atlas and three an application adds: an icon atlas, a sheet of
// thumbnails, and one to spare. Each costs every surface a descriptor.
pub const max_dynamic_images = 4;

// Rectangles a frame may keep out of its glow (`Surface.quiet`): a picker's
// page of pictures and some to spare. Past it a rectangle glows as the rest.
pub const max_quiet = 32;
// Past any surface's side, and well inside an i32 either way.
const quiet_reach: f32 = 1 << 24;

// Every image here is RGBA8, one texel to a `u32`.
const texel_bytes = 4;
const texel_format: gpu.vk.Format = .r8g8b8a8_unorm;

// "surface2d." and the twenty digits of the largest u64.
const key_capacity = 32;

pub const DeviceOptions = struct {
    // The application's name as the graphics instance is created with it.
    application: [:0]const u8,
    // A handful of images and panels. Each is one block, so these are also the
    // least the process holds.
    memory: gpu.memory.Config = .{
        .device_buffer_block_size = 4 << 20,
        .device_image_block_size = 8 << 20,
        .upload_buffer_block_size = 4 << 20,
        .readback_buffer_block_size = 1 << 20,
    },
    // What every `addImage` and every row a dynamic image gains travels
    // through, a run of whole rows at a time. Past it the transfer waits for
    // the queue and reuses it, so the size trades waits for memory.
    staging: gpu.staging.Config = .{
        .block_capacity = 64 << 10,
        .max_blocks = 4,
    },
    fonts: font.Capacity = .{ .atlas_size = 512 },
    // The application's dynamic images, added after the glyph atlas in this
    // order. Declared through `DynamicImages`, which names each one's id.
    dynamics: []const DynamicSpec = &.{},
};

pub const SurfaceOptions = struct {
    // `premultiplied` shows what is behind the surface wherever the picture
    // leaves it uncovered. `ignored` is an ordinary opaque window.
    alpha: gpu.swapchain.Alpha = .premultiplied,
    // Mailbox, because a frame here is an answer to a change and not a beat:
    // nothing is gained by holding the picture for the next refresh, and a
    // present that waits on the compositor would wait for as long as the
    // surface is not shown.
    present: gpu.swapchain.PresentModePreference = .mailbox,
    // What a pixel the draw list leaves uncovered shows, premultiplied.
    // Nothing by default, so a transparent surface shows the desktop there.
    clear: [4]f32 = .{ 0, 0, 0, 0 },
    capacity: gpu.ui.Capacity = .{},
    // Light spilled around whatever is bright in the picture, by the bloom
    // chain. Null draws the overlay straight into the presentable image, as
    // without it nothing else is needed. With it the overlay goes through an
    // image of its own, which costs that image and the chain, about one and
    // two thirds of the surface's pixels at eight bytes each.
    //
    // The picture is display colour, so the threshold is in display colour
    // where one is white (`gpu.overlay_glow.OverlayGlow`). On a premultiplied surface the
    // glow outside what was drawn reaches the desktop as added light. The
    // same pass draws scanlines, if they are asked for, over the result.
    glow: ?gpu.overlay_glow.Settings = null,
};

// Rows of a dynamic image, top first.
pub const Rows = struct {
    first: u32,
    count: u32,

    // The rows a box of written texels lies in.
    pub fn of(box: res.Box) Rows {
        return .{ .first = box.y, .count = box.height };
    }

    // The one run covering `held`, if any, and `more`. Both lie inside one
    // image, so neither end overflows.
    fn span(held: ?Rows, more: Rows) Rows {
        const before = held orelse return more;
        const first = @min(before.first, more.first);
        const end = @max(before.first + before.count, more.first + more.count);
        return .{ .first = first, .count = end - first };
    }
};

// An image whose texels live in host memory and change while it is drawn: a
// glyph atlas, an icon atlas, a sheet of thumbnails. RGBA8, premultiplied, rows
// tightly packed at the image's width.
//
// Taken rather than pushed. A frame asks whether anything changed and carries
// the changed rows as one copy, because a run of whole rows is contiguous in
// both the texels and the image.
pub const DynamicSource = struct {
    // A glyph atlas or a mask is coverage, a sheet of thumbnails is colour
    // (`gpu.ui.ImageKind`).
    kind: gpu.ui.ImageKind,
    context: *anyopaque,
    // The rows changed since the last call, which clears them, or null.
    take_dirty: *const fn (context: *anyopaque) ?Rows,
    // Every texel, width * height * 4 bytes.
    pixels: *const fn (context: *const anyopaque) []const u8,
};

// A dynamic image of a `Device`: the glyph atlas, then the application's in
// the order `DeviceOptions.dynamics` lists them.
pub const DynamicImage = enum(u8) {
    glyph_atlas = 0,
    _,
};

pub const DynamicSpec = struct {
    width: u32,
    height: u32,
    source: DynamicSource,
};

// An application's dynamic images by name. `Specs` holds one per name, and its
// `values` are `DeviceOptions.dynamics`: the array is laid out in the order
// `id` counts, so a name and its image cannot come apart.
//
//   const Images = lenore.surface.DynamicImages(enum { pictures });
//   const specs: Images.Specs = .init(.{ .pictures = ... });
//   ... .dynamics = &specs.values ...
//   surface.dynamicHandle(Images.id(.pictures))
pub fn DynamicImages(comptime Names: type) type {
    const Array = std.enums.EnumArray(Names, DynamicSpec);
    if (Array.len + 1 > max_dynamic_images) @compileError(std.fmt.comptimePrint(
        "{d} dynamic images and the glyph atlas, and a device holds {d}",
        .{ Array.len, max_dynamic_images },
    ));
    return struct {
        pub const Specs = Array;

        pub fn id(comptime name: Names) DynamicImage {
            return comptime @fromBackingInt(1 + Array.Indexer.indexOf(name));
        }
    };
}

// An uploaded image of a `Device`. The low half is the slot and the high half
// the slot's generation, so an id kept past `removeImage` names nothing rather
// than whatever took the slot next.
pub const ImageId = enum(u64) {
    _,

    fn of(index: u32, age: u32) ImageId {
        return @fromBackingInt(@as(u64, age) << 32 | index);
    }

    fn slot(self: ImageId) u32 {
        return @truncate(@backingInt(self));
    }

    fn generation(self: ImageId) u32 {
        return @truncate(@backingInt(self) >> 32);
    }
};

const Dynamic = struct {
    image: gpu.Image,
    width: u32,
    height: u32,
    source: DynamicSource,
    // Rows taken from the source and not yet known to be on the device. Kept
    // until a transfer carrying them has finished, so a failed one leaves
    // them for the next frame rather than losing them.
    pending: ?Rows = null,
};

const Uploaded = struct {
    key_buffer: [key_capacity]u8,
    key_len: u8,
    bound: gpu.texture_cache.Bound,
    generation: u32,
    live: bool,
    // Surfaces that have it registered. A surface's pass names the view, so
    // it is destroyed only once this is zero.
    bindings: u32,

    fn key(self: *const Uploaded) []const u8 {
        return self.key_buffer[0..self.key_len];
    }
};

pub const FrameError = error{
    // A dynamic source reported rows outside its image, or texels that are not
    // its image's size.
    InvalidDynamicRows,
};

pub const Device = struct {
    allocator: Allocator,

    context: gpu.Context,
    memory: gpu.MemoryAllocator,
    staging: gpu.StagingPool,
    setup_pool: gpu.commands.OneShotPool,
    // No surface's frame opens a slot of this. Each surface counts its own
    // frames, and a slot opened by one would destroy what another's frame may
    // still read. A release therefore drains the device and collects every
    // slot at once (`removeImage`), which is a cold path.
    retirement: gpu.retirement.ResourceRetirement,
    textures: gpu.TextureCache,

    // What a solid fill samples, as each surface registers it.
    white: gpu.texture_cache.Bound,

    fonts: font.Fonts,
    // Every dynamic image is sampled through this. A glyph quad is placed on
    // whole pixels and sized in whole texels, so the filter only ever reads
    // texel centres, and an icon or a thumbnail is drawn one texel to a pixel
    // too. Clamped because an atlas pads its entries with unwritten texels and
    // a repeat would wrap the far edge into them.
    pixel_sampler: gpu.vk.Sampler,

    dynamics: [max_dynamic_images]Dynamic,
    dynamic_count: u8,

    images: std.ArrayList(Uploaded),
    next_key: u64,

    surfaces: u32,

    // In place, because everything below the context holds its address, and
    // the glyph atlas's source holds `fonts`'.
    pub fn init(self: *Device, allocator: Allocator, io: std.Io, host: *platform.Platform, options: DeviceOptions) !void {
        self.allocator = allocator;
        self.dynamic_count = 0;
        self.images = .empty;
        self.next_key = 0;
        self.surfaces = 0;

        self.context = try .init(allocator, options.application, host.nativeDisplay());
        errdefer self.context.deinit();

        self.memory = try .init(&self.context, allocator, io, options.memory);
        errdefer _ = self.memory.deinit();

        self.staging = try .init(&self.context, &self.memory, allocator, options.staging);
        errdefer self.staging.deinit();

        self.setup_pool = try .init(&self.context);
        errdefer self.setup_pool.deinit(&self.context);

        self.retirement = try .init(allocator, frames_in_flight);
        errdefer self.retirement.deinit(allocator);

        var setup: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        self.textures = textures: {
            errdefer setup.deinit();
            break :textures try .init(&self.context, &self.memory, allocator, &setup, &self.retirement);
        };
        errdefer _ = self.textures.deinit();
        {
            errdefer setup.deinit();
            try setup.finish();
        }
        setup.deinit();

        self.white = try self.textures.fallback(.white, .{});

        self.pixel_sampler = try self.textures.sampler(.{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mipmap_mode = .nearest,
            .anisotropic = false,
        });

        self.fonts = try .init(allocator, options.fonts);
        errdefer self.fonts.deinit(allocator);

        errdefer for (self.dynamics[0..self.dynamic_count]) |*dynamic| dynamic.image.deinit();
        const atlas_size = options.fonts.atlas_size;
        try self.addDynamic(.{ .width = atlas_size, .height = atlas_size, .source = .{
            .kind = .coverage,
            .context = &self.fonts,
            .take_dirty = takeGlyphRows,
            .pixels = glyphPixels,
        } });
        for (options.dynamics) |spec| try self.addDynamic(spec);

        log.info("device: {s}", .{self.context.deviceName()});
    }

    // After every surface on it.
    pub fn deinit(self: *Device) void {
        std.debug.assert(self.surfaces == 0);
        self.context.waitIdle() catch |err| log.err("the device did not drain: {t}", .{err});

        for (self.images.items) |*uploaded| {
            if (uploaded.live) self.textures.release(uploaded.key());
        }
        self.images.deinit(self.allocator);
        for (self.dynamics[0..self.dynamic_count]) |*dynamic| dynamic.image.deinit();
        self.fonts.deinit(self.allocator);
        if (self.textures.deinit() == .leak) log.err("texture references outstanding", .{});
        self.retirement.deinit(self.allocator);
        self.setup_pool.deinit(&self.context);
        self.staging.deinit();
        if (self.memory.deinit() == .leak) log.err("device memory leaked", .{});
        self.context.deinit();
        self.* = undefined;
    }

    // An image whose texels `spec.source` keeps, from `init`: every surface
    // registers every dynamic image as it opens, so the set is fixed before
    // the first one does.
    fn addDynamic(self: *Device, spec: DynamicSpec) !void {
        if (self.dynamic_count == max_dynamic_images) return error.TooManyDynamicImages;

        var image: gpu.Image = try .init(&self.context, &self.memory, .{
            .width = spec.width,
            .height = spec.height,
            .format = texel_format,
            .usage = .{ .sampled_bit = true, .transfer_dst_bit = true },
        });
        errdefer image.deinit();

        // Into the layout a frame expects to find it in. What the image holds
        // is undefined until the source reports rows, and sound: a texel is
        // sampled only where the application has drawn something, and it draws
        // only what it wrote.
        var setup: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer setup.deinit();
        image.recordLayoutTransition(setup.commandBuffer(), .to_transfer_destination);
        image.recordLayoutTransition(setup.commandBuffer(), .toShaderRead(.{ .fragment_shader_bit = true }));
        try setup.finish();

        self.dynamics[self.dynamic_count] = .{ .image = image, .width = spec.width, .height = spec.height, .source = spec.source };
        self.dynamic_count += 1;
    }

    // Uploads `source` as an image surfaces can register with `bindImage`.
    //
    // RGBA8 with premultiplied alpha, registered as a colour image: what is
    // behind it is covered by its alpha. Mips are the caller's, as `gpu.Raw`
    // takes them, and `sampler` decides whether they are read.
    //
    // The upload is waited for, so this is a cold path.
    pub fn addImage(self: *Device, source: gpu.Raw, sampler: res.SamplerConfig) !ImageId {
        const index = for (self.images.items, 0..) |uploaded, slot| {
            if (!uploaded.live) break slot;
        } else index: {
            try self.images.append(self.allocator, .{
                .key_buffer = undefined,
                .key_len = 0,
                .bound = undefined,
                .generation = 0,
                .live = false,
                .bindings = 0,
            });
            break :index self.images.items.len - 1;
        };
        const slot: u32 = @intCast(index);

        const uploaded = &self.images.items[index];
        // Fits by `key_capacity`, which is this prefix and the widest u64.
        const key = std.fmt.bufPrint(&uploaded.key_buffer, "surface2d.{d}", .{self.next_key}) catch unreachable;
        self.next_key += 1;

        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireRaw(key, source, texel_format, sampler, &transfer);
        errdefer self.textures.release(key);
        try transfer.finish();

        uploaded.key_len = @intCast(key.len);
        uploaded.bound = bound;
        uploaded.live = true;
        uploaded.bindings = 0;
        return .of(slot, uploaded.generation);
    }

    // Destroys an image `addImage` gave. Every surface that registered it has
    // let go of it first. An id that names nothing is ignored.
    pub fn removeImage(self: *Device, id: ImageId) !void {
        const uploaded = self.uploadedOf(id) orelse return;
        std.debug.assert(uploaded.bindings == 0);

        // Vulkan specification, vkDestroyImage: submitted work using the image
        // must have completed. No frame opens a slot of `retirement`, so the
        // drain is what establishes it, and every slot is collected after it.
        try self.context.waitIdle();
        self.textures.release(uploaded.key());
        for (0..frames_in_flight) |slot| self.retirement.beginFrame(slot);

        uploaded.live = false;
        uploaded.generation +%= 1;
    }

    // The face the host answers `request` with, at `pixels`. Null when the
    // host has none, which costs the application its text and not its surface.
    pub fn openSystemFont(
        self: *Device,
        io: std.Io,
        request: platform.SystemFontRequest,
        pixels: u32,
    ) !?font.FontId {
        var path: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const found = platform.findSystemFont(&path, request) catch |err| {
            log.warn("the host's font lookup failed: {t}", .{err});
            return null;
        } orelse return null;

        log.info("font: {s}, face {d} at {d} px", .{ found.path, found.index, pixels });
        return self.fonts.addFile(
            self.allocator,
            io,
            .cwd(),
            found.path,
            found.index,
            pixels,
            .fromHost(found.rendering),
        ) catch |err| switch (err) {
            error.OutOfMemory, error.TooManyFaces => |budget| return budget,
            else => {
                log.warn("the font did not open: {t}", .{err});
                return null;
            },
        };
    }

    // Closes a face `openSystemFont` gave. Its glyphs and those of every face
    // still open are drawn from a cleared atlas afterwards, which the next
    // frame uploads as it rasterises them.
    pub fn closeFont(self: *Device, id: font.FontId) void {
        self.fonts.remove(self.allocator, id) catch |err| {
            log.warn("closing a font left glyphs to rasterise when drawn: {t}", .{err});
        };
    }

    // Shapes into the caller's scratch and returns the run to draw from it.
    pub fn shape(
        self: *Device,
        id: font.FontId,
        source: []const u8,
        glyphs: []res.ShapedGlyph,
        placements: []res.GlyphPlacement,
    ) !res.GlyphRun {
        return self.fonts.shape(self.allocator, id, source, glyphs, placements);
    }

    // Carries whatever the dynamic images gained to the device, as whole rows,
    // before a surface records the frame that samples them.
    //
    // The rows are taken once, by whichever surface draws first, and the
    // images are shared, so every surface samples the result. They go through
    // the device's staging pool in a submission of their own that is waited
    // for, and that wait is for the whole graphics queue (`gpu.Transfer`): a
    // frame that brings new texels waits for the frames still in flight, and
    // one that brings none submits nothing. What it buys is one bounded
    // staging pool for the device, where a copy recorded into each surface's
    // frame needs staging of its own per surface and per frame in flight.
    //
    // Rows a failed transfer did not carry stay pending and go with the next
    // frame's (`Dynamic.pending`); rows a source reports outside its image,
    // or a source whose texels are not its image's size, are dropped with
    // the error.
    fn uploadDynamics(self: *Device) !void {
        const dynamics = self.dynamics[0..self.dynamic_count];
        var any = false;
        for (dynamics) |*dynamic| {
            if (dynamic.source.take_dirty(dynamic.source.context)) |dirty| {
                if (dirty.first > dynamic.height or dirty.count > dynamic.height - dirty.first)
                    return error.InvalidDynamicRows;
                if (dirty.count != 0) dynamic.pending = .span(dynamic.pending, dirty);
            }
            if (dynamic.pending == null) continue;
            if (dynamic.source.pixels(dynamic.source.context).len != @as(usize, dynamic.width) * texel_bytes * dynamic.height) {
                dynamic.pending = null;
                return error.InvalidDynamicRows;
            }
            any = true;
        }
        if (!any) return;

        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        for (dynamics) |*dynamic| {
            const rows = dynamic.pending orelse continue;
            try uploadRows(dynamic, &transfer, dynamic.source.pixels(dynamic.source.context), rows);
        }
        try transfer.finish();
        for (dynamics) |*dynamic| dynamic.pending = null;
    }

    fn uploadedOf(self: *Device, id: ImageId) ?*Uploaded {
        if (id.slot() >= self.images.items.len) return null;
        const uploaded = &self.images.items[id.slot()];
        if (!uploaded.live or uploaded.generation != id.generation()) return null;
        return uploaded;
    }
};

// Copies `rows` of `pixels` into the image a run at a time, as much as the
// staging pool gives. Rows the caller checked lie inside the image.
//
// Each run is a copy between two barriers of its own. The first makes it wait
// for the fragment reads of every frame submitted before it, all on the one
// queue; the second makes every later frame's sampling wait for it. A
// reservation may flush, which submits what was recorded and begins another
// command buffer, and it does so only between runs, so whatever reaches the
// queue leaves the image as frames sample it, whether or not a later run
// fails. `transfer.commandBuffer()` is read after each reservation for that
// reason.
fn uploadRows(dynamic: *const Dynamic, transfer: *gpu.Transfer, pixels: []const u8, rows: Rows) !void {
    const row_bytes = @as(usize, dynamic.width) * texel_bytes;
    const end = rows.first + rows.count;
    var row = rows.first;
    while (row < end) {
        const reservation = try transfer.reserve(.{
            .size = @as(u64, end - row) * row_bytes,
            .alignment = texel_bytes,
            .granularity = row_bytes,
        });
        // Whole rows: the pool gives the whole request or a multiple of its
        // granularity.
        const copied: u32 = @intCast(reservation.bytes.len / row_bytes);
        @memcpy(reservation.bytes, pixels[@as(usize, row) * row_bytes ..][0..reservation.bytes.len]);
        const commands = transfer.commandBuffer();
        dynamic.image.recordLayoutTransition(commands, .fromShaderRead(.{ .fragment_shader_bit = true }));
        try dynamic.image.recordCopyFrom(reservation.source, commands, .{
            .buffer_offset = reservation.offset,
            .mip_level = 0,
            .first_row = row,
            .row_count = copied,
        });
        dynamic.image.recordLayoutTransition(commands, .toShaderRead(.{ .fragment_shader_bit = true }));
        row += copied;
    }
}

fn takeGlyphRows(context: *anyopaque) ?Rows {
    const fonts: *font.Fonts = @ptrCast(@alignCast(context));
    return .of(fonts.takeDirty() orelse return null);
}

fn glyphPixels(context: *const anyopaque) []const u8 {
    const fonts: *const font.Fonts = @ptrCast(@alignCast(context));
    return fonts.coverage();
}

comptime {
    // The glyph atlas is staged as a dynamic image, which assumes a glyph's
    // coverage is one RGBA8 texel.
    std.debug.assert(font.atlas_channels == texel_bytes);
}

pub const Surface = struct {
    device: *Device,

    surface: gpu.Surface,
    swapchain: gpu.Swapchain,
    frames: [frames_in_flight]gpu.Frame,
    frame_index: usize,
    clear: [4]f32,

    // Null when the options asked for no glow.
    glow: ?gpu.overlay_glow.OverlayGlow,
    // This frame's rectangles that give no glow, in framebuffer pixels, as
    // `quiet` added them; emptied as each frame starts.
    quiet_rects: [max_quiet]gpu.vk.Rect2D,
    quiet_count: usize,
    // How the glow's composite plays the frames (`play`); none at first.
    tape: gpu.overlay_glow.Tape = .{},
    ui_pass: gpu.ui.UiPass,
    // The device's white image and glyph atlas as this surface's pass names
    // them.
    white: res.ImageHandle,
    glyph_atlas: res.ImageHandle,

    // One per dynamic image of the device, in its order.
    dynamic_handles: [max_dynamic_images]res.ImageHandle,

    // The uploaded images this surface's pass names, and by what.
    bound: std.ArrayList(Binding),

    // Set when the surface no longer matches the swapchain, and acted on at
    // the start of the next frame, where nothing is in flight to wait for.
    stale: bool,
    // What the surface last said its size was, for that replacement.
    pending_extent: ?platform.Extent2D,

    const Binding = struct {
        id: ImageId,
        handle: res.ImageHandle,
    };

    // In place, because the frames and the pass hold the context's address
    // through `device`.
    pub fn init(
        self: *Surface,
        device: *Device,
        window: *platform.Window,
        initial: platform.Extent2D,
        options: SurfaceOptions,
    ) !void {
        const context = &device.context;
        const allocator = device.allocator;
        self.device = device;
        self.frame_index = 0;
        self.clear = options.clear;
        self.quiet_count = 0;
        self.bound = .empty;
        self.stale = false;
        self.pending_extent = null;

        self.surface = try .init(context, window.nativeHandles());
        errdefer self.surface.deinit(context);

        self.swapchain = try .init(context, self.surface, allocator, initial, options.present, options.alpha);
        errdefer self.swapchain.deinit();

        var created: usize = 0;
        errdefer for (self.frames[0..created]) |slot| slot.deinit(context);
        for (&self.frames) |*slot| {
            slot.* = try .init(context);
            created += 1;
        }

        const swapchain_extent = self.swapchain.currentExtent();
        self.glow = if (options.glow) |settings| try .init(
            context,
            &device.memory,
            allocator,
            .{ .width = swapchain_extent.width, .height = swapchain_extent.height },
            self.swapchain.surface_format.format,
            settings,
            shaders.bloom,
            shaders.overlay_glow,
        ) else null;
        errdefer if (self.glow) |*glow| glow.deinit();

        self.ui_pass = try .init(
            context,
            &device.memory,
            allocator,
            frames_in_flight,
            options.capacity,
            shaders.ui,
            if (self.glow != null) gpu.overlay_glow.target_format else self.swapchain.surface_format.format,
        );
        errdefer self.ui_pass.deinit();

        self.white = try self.ui_pass.registry.add(context, allocator, device.white.view, device.white.sampler, .coverage);

        for (device.dynamics[0..device.dynamic_count], 0..) |*dynamic, index| {
            self.dynamic_handles[index] = try self.ui_pass.registry.add(
                context,
                allocator,
                dynamic.image.view,
                device.pixel_sampler,
                dynamic.source.kind,
            );
        }
        self.glyph_atlas = self.dynamic_handles[@backingInt(DynamicImage.glyph_atlas)];

        device.surfaces += 1;
    }

    // Before the window it presents to.
    pub fn deinit(self: *Surface) void {
        const device = self.device;
        const context = &device.context;
        // Every submission that names the swapchain's images or this
        // surface's pass has to finish first, and the device's queue is
        // the only thing that knows when the last of them did.
        context.waitIdle() catch |err| log.err("the device did not drain: {t}", .{err});

        for (self.bound.items) |binding| {
            if (device.uploadedOf(binding.id)) |uploaded| uploaded.bindings -= 1;
        }
        self.bound.deinit(device.allocator);
        self.ui_pass.deinit();
        if (self.glow) |*glow| glow.deinit();
        for (self.frames) |slot| slot.deinit(context);
        self.swapchain.deinit();
        self.surface.deinit(context);
        device.surfaces -= 1;
        self.* = undefined;
    }

    pub fn extent(self: *const Surface) platform.Extent2D {
        return self.swapchain.currentExtent();
    }

    // The surface changed size. Nothing is rebuilt here: the swapchain is
    // replaced at the start of the next frame.
    pub fn resized(self: *Surface, to: platform.Extent2D) void {
        if (!self.swapchain.matchesExtent(to)) self.stale = true;
        self.pending_extent = to;
    }

    // What a draw list names the device's dynamic image `image` by.
    pub fn dynamicHandle(self: *const Surface, image: DynamicImage) res.ImageHandle {
        return self.dynamic_handles[@backingInt(image)];
    }

    // Registers an image `Device.addImage` gave, for draw lists to name.
    pub fn bindImage(self: *Surface, id: ImageId) !res.ImageHandle {
        const device = self.device;
        const uploaded = device.uploadedOf(id) orelse return error.StaleImage;

        // A slot `unbindImage` freed was drained before it was, so its set is
        // not named by any pending submission and the write is sound
        // (Vulkan specification, vkUpdateDescriptorSets).
        const handle = try self.ui_pass.registry.add(
            &device.context,
            device.allocator,
            uploaded.bound.view,
            uploaded.bound.sampler,
            .colour,
        );
        errdefer self.ui_pass.registry.remove(handle);
        try self.bound.append(device.allocator, .{ .id = id, .handle = handle });
        uploaded.bindings += 1;
        return handle;
    }

    // Lets go of a handle `bindImage` gave. A handle that names nothing is
    // ignored.
    pub fn unbindImage(self: *Surface, handle: res.ImageHandle) !void {
        const index = for (self.bound.items, 0..) |binding, at| {
            if (binding.handle == handle) break at;
        } else return;

        // The slot's set is written again by the next bind, which no pending
        // submission may be using (Vulkan specification,
        // vkUpdateDescriptorSets).
        try self.device.context.waitIdle();
        self.ui_pass.registry.remove(handle);
        const binding = self.bound.swapRemove(index);
        if (self.device.uploadedOf(binding.id)) |uploaded| uploaded.bindings -= 1;
    }

    // Keeps `rect` of the frame being drawn out of its glow, called from the
    // `draw` of `frame`: a picture whose own bright pixels are not to light
    // what is round them. In framebuffer pixels, as the canvas is; it lights
    // nothing on a surface without glow. Light drawn over the picture inside
    // it does not glow either, and its outermost couple of pixels still
    // spill a little (`gpu.bloom.BloomPass.record`). Past `max_quiet` in one
    // frame a rectangle glows as the rest.
    pub fn quiet(self: *Surface, rect: res.Rect) void {
        if (self.glow == null or self.quiet_count == max_quiet) return;
        // Clamped where an i32 and a u32 both hold the result; a NaN fails
        // the comparison below.
        const x0 = std.math.clamp(@round(rect.x), -quiet_reach, quiet_reach);
        const y0 = std.math.clamp(@round(rect.y), -quiet_reach, quiet_reach);
        const x1 = std.math.clamp(@round(rect.x + rect.width), -quiet_reach, quiet_reach);
        const y1 = std.math.clamp(@round(rect.y + rect.height), -quiet_reach, quiet_reach);
        if (!(x1 > x0 and y1 > y0)) return;
        self.quiet_rects[self.quiet_count] = .{
            .offset = .{ .x = @trunc(x0), .y = @trunc(y0) },
            .extent = .{ .width = @trunc(x1 - x0), .height = @trunc(y1 - y0) },
        };
        self.quiet_count += 1;
    }

    // Plays the frames from the next on as `tape` (`gpu.overlay_glow.Tape`),
    // until it is played otherwise; all zero plays them as drawn. It shows
    // nothing on a surface without glow, whose frames skip the composite.
    pub fn play(self: *Surface, tape: gpu.overlay_glow.Tape) void {
        self.tape = tape;
    }

    // Draws one frame. `draw` fills the canvas; everything it adds is in
    // framebuffer pixels with the origin at the top left.
    //
    // Returns false when the frame was not presented because the surface had
    // moved on, in which case the caller draws again.
    pub fn frame(self: *Surface, context: anytype, comptime draw: anytype) !bool {
        const device = &self.device.context;
        if (self.stale) {
            // Every submission that names the old images has to finish first
            // (Vulkan specification, vkDestroySwapchainKHR).
            try device.waitIdle();
            try self.swapchain.recreate(self.pending_extent orelse self.swapchain.currentExtent());
            if (self.glow) |*glow| {
                const recreated = self.swapchain.currentExtent();
                try glow.recreate(.{ .width = recreated.width, .height = recreated.height });
            }
            self.stale = false;
        }

        const slot = self.frames[self.frame_index];
        try slot.waitForGpu(device);

        const target_extent = self.swapchain.currentExtent();
        self.quiet_count = 0;
        var canvas: imui.Canvas = try .init(self.ui_pass.storage(self.frame_index));
        try canvas.begin(.{
            .x = 0,
            .y = 0,
            .width = @floatFromInt(target_extent.width),
            .height = @floatFromInt(target_extent.height),
        });
        try draw(context, self, &canvas);
        // What the draw rasterised into a dynamic image, before the frame
        // that samples it is submitted.
        try self.device.uploadDynamics();

        const acquired = self.swapchain.acquireNextImage(slot.image_acquired) catch |err| switch (err) {
            error.OutOfDateKHR => {
                self.stale = true;
                return false;
            },
            else => return err,
        };
        if (acquired.state == .suboptimal) self.stale = true;

        const commands = try slot.beginCommands(device);

        const image = self.swapchain.images[acquired.image_index];
        const target: gpu.post.Target = .{
            .image = image.image,
            .view = image.view,
            .extent = .{ .width = target_extent.width, .height = target_extent.height },
        };
        if (self.glow) |*glow| {
            glow.begin(commands, self.clear);
            self.ui_pass.record(commands, self.frame_index, canvas.commands(), target.extent);
            glow.end(commands, target, self.quiet_rects[0..self.quiet_count], self.tape);
        } else {
            gpu.post.beginCleared(device, commands, target, self.clear);
            self.ui_pass.record(commands, self.frame_index, canvas.commands(), target.extent);
            gpu.post.end(device, commands, target);
        }

        try slot.submit(device, .{
            .wait = slot.image_acquired,
            // The first thing done to the image is rendering into it, and the
            // opening barrier names this stage.
            .wait_stage = .{ .color_attachment_output_bit = true },
            .signal = try self.swapchain.renderFinishedSemaphore(acquired.image_index),
            // After the transition to the presentable layout as well.
            .signal_stage = .{ .all_commands_bit = true },
        });

        const presented = self.swapchain.present(acquired.image_index) catch |err| switch (err) {
            error.OutOfDateKHR => {
                self.stale = true;
                self.frame_index = (self.frame_index + 1) % frames_in_flight;
                return false;
            },
            else => return err,
        };
        if (presented == .suboptimal) self.stale = true;

        self.frame_index = (self.frame_index + 1) % frames_in_flight;
        return true;
    }
};

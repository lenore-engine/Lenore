const std = @import("std");
const gpu = @import("lenore-gpu");
const scene = @import("lenore-scene");
const build_options = @import("build_options");

const log = std.log.scoped(.lenore);

// The temporal pass's two fillers. `resolve` is the engine's own draw;
// `fsr` is AMD FSR 3.1 (`lenore-fsr`) writing the same picture from compute.
// FSR needs storage images without a declared format, the HDR format as one,
// and quad subgroup operations in compute; without them `initRenderer` fails.
pub const Upscaler = enum { resolve, fsr };

// Whether the engine was built with FSR (`zig build -Dfsr`). Without it
// `lenore-fsr` is not part of the build, and `.fsr` fails `initRenderer`
// rather than falling back to the resolve without saying so.
pub const fsr_available = build_options.fsr;
const fsr = if (fsr_available) @import("lenore-fsr") else struct {};

// FSR's tuning, and nothing to tune in a build without it.
pub const FsrTuning = if (fsr_available) fsr.Tuning else struct {};

// FSR's settings that may change between frames.
pub const FsrLook = struct {
    // Contrast-adaptive sharpening after the upscale, 0 to 1, or none.
    sharpness: ?f32 = null,
    tuning: FsrTuning = .{},
    // The upscaler's internal state in place of the picture.
    debug_view: bool = false,
};

// What the upscaler is created against. It lives as long as the engine's
// device, and `profile` and `fp16` are the renderer options of the same names.
pub const Device = struct {
    allocator: std.mem.Allocator,
    context: *const gpu.Context,
    memory: *gpu.MemoryAllocator,
    frames: u32,
    profile: bool,
    fp16: bool,
};

// One frame's dispatch, in the engine's terms.
pub const Frame = struct {
    // The frame slot; it selects the upscaler's descriptor sets and constant
    // blocks, and it must not be in flight.
    slot: u32,
    // The device-space offset the frame was rasterized with.
    jitter: [2]f32,
    delta_seconds: f32,
    projection: scene.Projection,
    look: FsrLook,
};

// The engine's FSR, when built and asked for (`Options.upscaler`). Empty in a
// build without it, and every use sits behind `comptime fsr_available`.
pub const State = if (fsr_available) struct {
    // Null when the resolve fills the picture. Rebuilt on a resize, at the
    // new extents.
    upscaler: ?*fsr.Upscaler = null,
    // The tuning the upscaler holds, so a change in the look is applied once.
    tuning: fsr.Tuning = .{},
    // The next dispatch discards the history: the first one, a resize, a cut.
    reset: bool = false,

    pub fn start(self: *@This(), device: Device, renderer: *const gpu.Renderer, tuning: fsr.Tuning) !void {
        std.debug.assert(self.upscaler == null);
        self.upscaler = try create(device, renderer, tuning);
        self.tuning = tuning;
        self.reset = true;
    }

    // Created for the extents it serves, so a resize replaces it. The caller
    // has drained the device. A failure leaves no upscaler and the picture
    // unwritten; the error is the caller's.
    pub fn rebuild(self: *@This(), device: Device, renderer: *const gpu.Renderer, tuning: fsr.Tuning) !void {
        const old = self.upscaler orelse return;
        old.deinit();
        self.upscaler = null;
        try self.start(device, renderer, tuning);
    }

    pub fn deinit(self: *@This()) void {
        if (self.upscaler) |upscaler| upscaler.deinit();
        self.upscaler = null;
    }

    // FSR states the cycle its accumulation is tuned for, longer as the ratio
    // grows. Null when the resolve fills the picture and takes the look's.
    pub fn jitterPhases(self: *const @This(), render_width: u32, output_width: u32) ?u32 {
        if (self.upscaler == null) return null;
        return fsr.jitterPhaseCount(render_width, output_width);
    }

    // FSR in place of the resolve: the same inputs, written into the image the
    // passes after it read. False when nothing was recorded and the resolve
    // takes the frame.
    //
    // The states are what the passes around it leave and expect, stated here
    // beside the call rather than inferred: the main pass hands colour,
    // motion and coverage to the fragment stage and depth to fragment and
    // compute (`gpu.main_pass.endBarriers`, `gpu.motion.endBarrier`,
    // `gpu.reactive.endBarrier`); bloom, the meter and the post pass read the
    // picture from fragment and compute.
    pub fn record(self: *@This(), commands: gpu.vk.CommandBuffer, renderer: *const gpu.Renderer, frame: Frame) !bool {
        const upscaler = self.upscaler orelse return false;
        const perspective = switch (frame.projection) {
            .perspective => |perspective| perspective,
            // ffx_upscale.h: the dispatch takes a vertical field of view, and
            // none of its creation or dispatch flags describes a parallel
            // projection.
            .orthographic => return false,
        };
        // Exists whenever an upscaler does: both come from the same option.
        const images = renderer.temporalImages().?;
        if (!std.meta.eql(frame.look.tuning, self.tuning)) {
            upscaler.setTuning(frame.look.tuning);
            self.tuning = frame.look.tuning;
        }

        const fragment_read: fsr.Access = .{
            .layout = .shader_read_only_optimal,
            .stage = .{ .fragment_shader_bit = true },
            .access = .{ .shader_sampled_read_bit = true },
        };
        const any_read: fsr.Access = .{
            .layout = .shader_read_only_optimal,
            .stage = .{ .fragment_shader_bit = true, .compute_shader_bit = true },
            .access = .{ .shader_sampled_read_bit = true },
        };
        const colour = input(images.colour, .{ .color_bit = true }, fragment_read);
        const depth = input(images.depth, .{ .depth_bit = true }, any_read);
        const motion = input(images.motion, .{ .color_bit = true }, fragment_read);
        const reactive = input(images.reactive, .{ .color_bit = true }, fragment_read);
        const output: fsr.External = .{
            .image = images.resolved.image,
            .sampled_view = images.resolved.view,
            .storage_view = images.resolved.view,
            .format = images.resolved.format,
            .width = images.resolved.extent.width,
            .height = images.resolved.extent.height,
            // Last frame's readers; what they read is replaced whole.
            .before = .{ .layout = .undefined, .stage = any_read.stage, .access = .{} },
            .after = any_read,
        };

        const render = images.colour.extent;
        try upscaler.dispatch(commands, frame.slot, .{
            .colour = &colour,
            .depth = &depth,
            .motion = &motion,
            .reactive = &reactive,
            .output = &output,
        }, .{
            .render = render,
            .output = images.resolved.extent,
            // The resolve's convention too: render pixels, x right and y down,
            // the sample sitting at the texel centre minus this.
            .jitter = gpu.temporal.jitterPixels(frame.jitter, render),
            // Motion is current minus previous in UV units; FidelityFX reads
            // `uv + motion * scale / render` as last frame's position.
            .motion_scale = .{ -@as(f32, @floatFromInt(render.width)), -@as(f32, @floatFromInt(render.height)) },
            .delta_ms = frame.delta_seconds * 1000,
            .reset = self.reset,
            .camera_near = perspective.near,
            .camera_far = perspective.far,
            .camera_fov_y = perspective.fov_y,
            .sharpness = frame.look.sharpness,
            .debug_view = frame.look.debug_view,
        });
        self.reset = false;
        return true;
    }

    fn create(device: Device, renderer: *const gpu.Renderer, tuning: fsr.Tuning) !*fsr.Upscaler {
        const images = renderer.temporalImages() orelse return error.NoTemporalPass;
        if (!fsr.supportsStorageWithoutFormat(device.context, images.resolved.format)) {
            log.err("FSR: {t} cannot be written as a storage image without a format here", .{images.resolved.format});
            return error.UpscalerOutputUnsupported;
        }
        return fsr.Upscaler.init(device.allocator, device.context, device.memory, .{
            .max_render = images.colour.extent,
            .depth_inverted = true,
            .max_output = images.resolved.extent,
            .frames = device.frames,
            .tuning = tuning,
            // Its passes, beside the frame's: the same request.
            .profile = device.profile,
            .fp16 = device.fp16,
        });
    }

    fn input(image: gpu.renderer.TemporalImage, aspect_mask: gpu.vk.ImageAspectFlags, state: fsr.Access) fsr.External {
        return .{
            .image = image.image,
            .sampled_view = image.view,
            .format = image.format,
            .aspect = aspect_mask,
            .width = image.extent.width,
            .height = image.extent.height,
            .before = state,
            .after = state,
        };
    }
} else struct {};

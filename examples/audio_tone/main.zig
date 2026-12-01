const std = @import("std");
const platform = @import("lenore-platform");

const checking = @import("builtin").mode.runtimeSafety();
var debug_allocator: std.heap.DebugAllocator(.{}) = .init;
const sample_rate = 48000;
const duration_frames = 3 * sample_rate;
const fade_frames = sample_rate / 100;

const Tone = struct {
    phase: f64 = 0,
    frame: u32 = 0,
    tail_ns: u64 = 0,
    done: std.atomic.Value(bool) = .init(false),

    fn render(context: ?*anyopaque, planes: []const []f32, frames: u32, timing: ?platform.AudioTiming) void {
        const self: *Tone = @ptrCast(@alignCast(context.?));
        for (0..frames) |i| {
            var value: f32 = 0;
            if (self.frame < duration_frames) {
                const ramp = @min(@min(self.frame, duration_frames - 1 - self.frame), fade_frames);
                const gain = @as(f64, @floatFromInt(ramp)) / fade_frames;
                // 10^(-18/20) is the peak amplitude for -18 dBFS.
                value = @floatCast(@sin(self.phase) * 0.12589254117941673 * gain);
                self.phase += 2 * std.math.pi * 440 / @as(f64, sample_rate);
                if (self.phase >= 2 * std.math.pi) self.phase -= 2 * std.math.pi;
                self.frame += 1;
            }
            for (planes) |plane| plane[i] = value;
        }
        if (self.frame == duration_frames and !self.done.load(.monotonic)) {
            // Without a snapshot, allow the full bounded tail before closing.
            const tail_seconds = if (timing) |snapshot| tail: {
                const pending_frames = @as(f64, @floatFromInt(snapshot.queued_frames)) +
                    @as(f64, @floatFromInt(snapshot.buffered_frames)) + frames;
                break :tail @max(0, snapshot.delay_seconds) + pending_frames / sample_rate;
            } else 10;
            // Bound a corrupt timing report before converting to integer time.
            self.tail_ns = @intFromFloat(@min(tail_seconds, 10) * std.time.ns_per_s);
            self.done.store(true, .release);
        }
    }
};

const Error = platform.AudioError || platform.AudioActiveError || std.Io.Cancelable || error{ AudioFailed, AudioTimeout };

pub fn main() Error!void {
    const gpa = if (checking) debug_allocator.allocator() else std.heap.smp_allocator;
    defer if (checking) {
        if (debug_allocator.deinit() == .leak) std.log.err("memory leaked", .{});
    };
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const clock: platform.Clock = .init(threaded.io());
    var tone: Tone = .{};
    var output: platform.AudioOutput = undefined;
    output.open(.{
        .name = "lenore-audio-tone",
        .format = .{ .rate = sample_rate, .channels = &.{ .front_left, .front_right } },
        .quantum = 256,
        .render = Tone.render,
        .context = &tone,
    }) catch |err| {
        std.log.err("cannot open PipeWire audio output: {t}", .{err});
        return err;
    };
    defer output.close();
    // A bounded wait also handles an absent server or an unlinked stream.
    const deadline = clock.now() + 10 * std.time.ns_per_s;
    while (!tone.done.load(.acquire)) {
        const failure = output.processFailure();
        if (output.state() == .failed or (failure != .none and failure != .time_query_failed)) {
            std.log.err("PipeWire output failed: state={t}, process={t}", .{ output.state(), output.processFailure() });
            return error.AudioFailed;
        }
        if (clock.now() >= deadline) {
            std.log.err("PipeWire did not finish the tone within ten seconds", .{});
            return error.AudioTimeout;
        }
        try clock.sleepUntil(clock.now() + 20 * std.time.ns_per_ms);
    }
    // Allow the final rendered samples to pass through the graph before close.
    try clock.sleepUntil(clock.now() + tone.tail_ns);
    try output.setActive(false);
}

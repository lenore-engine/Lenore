const std = @import("std");
const platform = @import("lenore-platform");
const dsp = @import("lenore-audio");
const Audio = @import("lenore").Audio;
const checking = @import("builtin").mode.runtimeSafety();
var debug_allocator: std.heap.DebugAllocator(.{}) = .init;
const rate = 48000;
const Error = @import("lenore").audio.Error || dsp.modal.Error || platform.AudioActiveError || std.Io.Cancelable || error{ AudioFailed, AudioTimeout, UnexpectedEvent };

fn checkDevice(audio: *Audio, clock: platform.Clock, deadline: u64) Error!void {
    const failure = audio.output.processFailure();
    if (audio.output.state() == .failed or (failure != .none and failure != .time_query_failed)) return error.AudioFailed;
    if (clock.now() >= deadline) return error.AudioTimeout;
}

pub fn main() Error!void {
    const allocator = if (checking) debug_allocator.allocator() else std.heap.smp_allocator;
    defer if (checking) {
        if (debug_allocator.deinit() == .leak) std.log.err("memory leaked", .{});
    };
    var threaded: std.Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();
    const clock: platform.Clock = .init(threaded.io());
    var bank = try dsp.modal.Bank.init(allocator, 5, rate);
    defer bank.deinit();
    const frequencies = [_]f64{ 431, 701, 1087, 1733, 2591 };
    for (frequencies, 0..) |frequency, i| {
        const order: f64 = @floatFromInt(i);
        try bank.setMode(i, frequency, 0.08 / (1 + order * 0.2), @floatCast(0.15 / (1 + order)));
    }
    try bank.strike(1, &.{ 1, 1, 1, 1, 1 }, &.{ 0, 0, 0, 0, 0 });
    const samples = try allocator.alloc(f32, rate);
    defer allocator.free(samples);
    @memset(samples, 0);
    bank.render(samples);
    const planes = [_][]const f32{samples};
    var audio: Audio = undefined;
    try audio.open(allocator, .{ .quantum = 256, .mixer = .{ .sample_rate = rate, .output_channels = 2, .max_frames = 256 } });
    // On every error the device is joined before planes or samples go away.
    defer audio.close();
    const clip = try audio.addClip(.{ .planes = &planes, .frames = rate, .sample_rate = rate });
    var voices: [5]dsp.mixer.VoiceId = undefined;
    var seen: [5]bool = @splat(false);
    var played: usize = 0;
    var completed: usize = 0;
    var events: [64]dsp.mixer.Event = undefined;
    const start = clock.now();
    // A ten-second deadline bounds missing-server and missing-link cases too.
    const deadline = start + 10 * std.time.ns_per_s;
    while (completed < voices.len) {
        try checkDevice(&audio, clock, deadline);
        if (played < voices.len and clock.now() >= start + played * 300 * std.time.ns_per_ms) {
            const step: f32 = @floatFromInt(played);
            voices[played] = try audio.play(clip, .{ .pan = -1 + step * 0.5, .gain = 1 - step * 0.15 });
            played += 1;
        }
        for (audio.pollEvents(&events)) |event| switch (event) {
            .finished => |id| {
                var found = false;
                for (voices[0..played], 0..) |voice, i| {
                    if (voice != id) continue;
                    if (seen[i]) return error.UnexpectedEvent;
                    seen[i] = true;
                    completed += 1;
                    found = true;
                    break;
                }
                if (!found) return error.UnexpectedEvent;
            },
            .clip_released => return error.UnexpectedEvent,
            .peak => {},
        };
        if (completed < voices.len) try clock.sleepUntil(clock.now() + 10 * std.time.ns_per_ms);
    }
    try audio.releaseClip(clip);
    while (true) {
        try checkDevice(&audio, clock, deadline);
        for (audio.pollEvents(&events)) |event| switch (event) {
            .clip_released => |id| {
                if (id.slot != clip.slot or id.generation != clip.generation) return error.UnexpectedEvent;
                try audio.setActive(false);
                return;
            },
            .finished => return error.UnexpectedEvent,
            .peak => {},
        };
        try clock.sleepUntil(clock.now() + 10 * std.time.ns_per_ms);
    }
}

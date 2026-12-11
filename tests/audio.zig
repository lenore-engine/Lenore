const std = @import("std");
const lenore = @import("lenore");

// The platform has an audio output on Linux and Windows
// (`lenore-platform/src/audio.zig`), and naming `lenore.Audio` anywhere else is
// a compile error. Skipped there at comptime, so the rest of each body is never
// analysed for such a target.
const os = @import("builtin").target.os.tag;
const has_audio = os == .linux or os == .windows;

test "audio device surface is compiled without opening a device" {
    if (comptime !has_audio) return error.SkipZigTest;
    std.testing.refAllDecls(lenore.Audio);
}

test "audio rejects mismatched channels before allocating or opening" {
    if (comptime !has_audio) return error.SkipZigTest;
    var audio: lenore.Audio = undefined;
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try std.testing.expectError(error.InvalidConfig, audio.open(failing.allocator(), .{
        .channels = &.{.front_left},
    }));
    try std.testing.expect(!failing.has_induced_failure);
}

const std = @import("std");
const lenore = @import("lenore");

test "audio device surface is compiled without opening a device" {
    std.testing.refAllDecls(lenore.Audio);
}

test "audio rejects mismatched channels before allocating or opening" {
    var audio: lenore.Audio = undefined;
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try std.testing.expectError(error.InvalidConfig, audio.open(failing.allocator(), .{
        .channels = &.{.front_left},
    }));
    try std.testing.expect(!failing.has_induced_failure);
}

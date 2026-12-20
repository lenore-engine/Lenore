const std = @import("std");
const lenore = @import("lenore");
const zm = @import("zmath");

test "the screen shadow direction overrides the sun and rejects invalid overrides" {
    var look: lenore.Look = .{};
    const sun = [3]f32{ 0, 0, 1 };
    const camera = zm.identity();
    const extent = [2]i32{ 640, 480 };
    try std.testing.expect(look.screenShadowFrame(sun, camera, extent) == null);
    look.screen_shadows.enabled = true;
    try std.testing.expect(look.screenShadowFrame(null, camera, extent) == null);
    const fallback = look.screenShadowFrame(sun, camera, extent).?;
    const override = [3]f32{ 0, 1, 0 };
    look.screen_shadows.toward = override;
    const custom = look.screenShadowFrame(sun, camera, extent).?;
    try std.testing.expect(!std.meta.eql(fallback.light_coordinate, custom.light_coordinate));
    try std.testing.expectEqual(custom.light_coordinate, look.screenShadowFrame(null, camera, extent).?.light_coordinate);
    look.screen_shadows.toward = .{ 0, std.math.floatMax(f32), 0 };
    try std.testing.expectEqual(custom.light_coordinate, look.screenShadowFrame(sun, camera, extent).?.light_coordinate);
    for ([_][3]f32{ .{ 0, 0, 0 }, .{ 0, std.math.inf(f32), 0 }, .{ 0, 0, std.math.nan(f32) } }) |invalid| {
        look.screen_shadows.toward = invalid;
        try std.testing.expect(look.screenShadowFrame(sun, camera, extent) == null);
    }
    look.screen_shadows.toward = override;
    look.screen_shadows.samples = 1025;
    try std.testing.expect(look.screenShadowFrame(sun, camera, extent) == null);
}

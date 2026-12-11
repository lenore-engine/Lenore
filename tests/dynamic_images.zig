const std = @import("std");
const lenore = @import("lenore");

const testing = std.testing;

const Images = lenore.surface.DynamicImages(enum { icons, thumbnails });

fn source(kind: @FieldType(lenore.surface.DynamicSource, "kind")) lenore.surface.DynamicSource {
    const Stub = struct {
        fn takeDirty(_: *anyopaque) ?lenore.surface.Rows {
            return null;
        }
        fn pixels(_: *const anyopaque) []const u8 {
            return &.{};
        }
    };
    var context: u8 = 0;
    return .{ .kind = kind, .context = &context, .take_dirty = Stub.takeDirty, .pixels = Stub.pixels };
}

test "an application's dynamic images follow the glyph atlas in the order their specs are laid" {
    try testing.expectEqual(@as(u8, 1), @backingInt(Images.id(.icons)));
    try testing.expectEqual(@as(u8, 2), @backingInt(Images.id(.thumbnails)));

    const specs: Images.Specs = .init(.{
        .thumbnails = .{ .width = 2, .height = 2, .source = source(.colour) },
        .icons = .{ .width = 1, .height = 1, .source = source(.coverage) },
    });
    // The device adds `values` in order after the glyph atlas, so the spec at
    // an id's index minus one is that name's, whatever order `init` named them.
    const dynamics: []const lenore.surface.DynamicSpec = &specs.values;
    try testing.expectEqual(@as(u32, 1), dynamics[@backingInt(Images.id(.icons)) - 1].width);
    try testing.expectEqual(@as(u32, 2), dynamics[@backingInt(Images.id(.thumbnails)) - 1].width);
}

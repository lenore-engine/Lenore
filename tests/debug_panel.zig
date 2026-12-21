const std = @import("std");
const lenore = @import("lenore");

const testing = std.testing;
const Layout = lenore.debug.PanelLayout;

test "a panel without a font cannot be toggled open" {
    var panel: lenore.debug.Panel = .{ .font = null };
    panel.toggle();
    try testing.expect(!panel.open);
    try testing.expectEqual(@as(f32, 0), panel.bottom());
}

test "rows are a line plus padding high, under each other, in the chosen corner" {
    const right: Layout = .of(.{ 1280, 720 }, 18, 3, .right, 400);
    try testing.expectEqual(@as(f32, 24), right.row_height);
    try testing.expectEqual(@as(f32, 1280 - 8 - 400), right.plate.x);
    // Padding, three rows and the two gaps between them, padding.
    try testing.expectEqual(@as(f32, 6 + 3 * 24 + 2 * 2 + 6), right.plate.height);
    try testing.expectEqual(right.whole(0).y + 24 + 2, right.whole(1).y);

    const left: Layout = .of(.{ 1280, 720 }, 18, 3, .left, 400);
    try testing.expectEqual(@as(f32, 8), left.plate.x);
}

test "a window too short for the rows shrinks them to fit" {
    const layout: Layout = .of(.{ 800, 200 }, 18, 20, .right, 400);
    try testing.expect(layout.row_height < 24);
    try testing.expect(layout.plate.y + layout.plate.height <= 200 - 8 + 0.001);
}

test "a window narrower than the plate narrows it and keeps every rect valid" {
    const layout: Layout = .of(.{ 100, 50 }, 18, 40, .right, 400);
    try testing.expectEqual(@as(f32, 100 - 2 * 8), layout.plate.width);
    try testing.expect(layout.plate.isValid());
    for (0..40) |row| {
        const index: u32 = @intCast(row);
        try testing.expect(layout.box(index).isValid());
        for (0..16) |choice| try testing.expect(layout.choice(index, choice, 16).isValid());
    }

    const nothing: Layout = .of(.{ 0, 0 }, 18, 0, .left, 400);
    try testing.expect(nothing.plate.isValid());
    try testing.expectEqual(@as(f32, 0), nothing.row_height);
}

test "choices split the control and a checkbox is square at its start" {
    const layout: Layout = .of(.{ 1280, 720 }, 18, 1, .left, 400);
    const control = layout.control(0);
    const first = layout.choice(0, 0, 4);
    const last = layout.choice(0, 3, 4);
    try testing.expectEqual(control.x, first.x);
    try testing.expectApproxEqAbs(control.x + control.width, last.x + last.width, 0.001);
    const box = layout.box(0);
    try testing.expectEqual(box.height, box.width);
    try testing.expectEqual(control.x, box.x);
}

test "tabs split the whole row, caption included" {
    const layout: Layout = .of(.{ 1280, 720 }, 18, 1, .left, 400);
    const row = layout.whole(0);
    const first = layout.tab(0, 0, 3);
    const last = layout.tab(0, 2, 3);
    try testing.expectEqual(row.x, first.x);
    try testing.expectApproxEqAbs(row.x + row.width, last.x + last.width, 0.001);
    try testing.expectEqual(row.height, first.height);
}

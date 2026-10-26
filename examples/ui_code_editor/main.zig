const std = @import("std");
const imui = @import("lenore-imui");
const lenore = @import("lenore");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const text = @import("lenore-text");

const key: imui.IdKey = .{ .string = "code" };
const snippet =
    \\setcps(0.5)
    \\
    \\stack(
    \\  note("<c4 [e4 g4]> b3*2").s("square"),
    \\  s("bd*4, hh*8").gain(0.4)
    \\)
;

fn colour(comptime hex: []const u8) res.PremultipliedColor {
    return imui.SrgbColor.fromHex(hex).premultiplied();
}

const Driver = struct {
    pub const hooks: lenore.Hooks(Driver) = .{ .ui_regions = regions, .ui_draw = draw, .event = event };
    buffer: [32768]u8 = undefined,
    starts: [32769]usize = undefined,
    scratch: [65536]u8 = undefined,
    undo_bytes: [32][65536]u8 = undefined,
    history: [32]imui.UndoEntry = undefined,
    state: imui.TextAreaState = undefined,
    first: bool = true,
    reveal: bool = false,

    fn init(self: *Driver) !void {
        @memcpy(self.buffer[0..snippet.len], snippet);
        for (&self.history, &self.undo_bytes) |*entry, *bytes| entry.* = .{ .bytes = bytes };
        self.state = try .init(snippet, &self.starts, &self.scratch, &self.history);
    }

    fn rect(engine: *lenore.Engine) res.Rect {
        const extent = engine.swapchain.currentExtent();
        return .{ .x = 16, .y = 16, .width = @max(0, @as(f32, @floatFromInt(extent.width)) - 32), .height = @max(0, @as(f32, @floatFromInt(extent.height)) - 32) };
    }

    pub fn regions(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        try ui.register(key, rect(engine), .{ .focusable = true, .scrollable = true, .multiline = true });
        if (self.first) {
            try ui.focus(key);
            self.first = false;
        }
    }

    // Letter shortcuts are the host's because imui's key vocabulary contains
    // navigation only. Ignore the consumed flag: these keys have no UI edit.
    pub fn event(self: *Driver, engine: *lenore.Engine, e: platform.Event, _: bool) !void {
        switch (e.payload) {
            .key => |k| {
                if (k.action == .release) return;
                if (k.physical == .escape) {
                    engine.requestExit();
                    return;
                }
                if (!k.modifiers.control) return;
                if (engine.ui.input.focused != engine.ui.widgets.ids.id(key)) return;
                switch (k.physical) {
                    .z, .y, .a => {},
                    else => return,
                }
                // Apply earlier events before the shortcut. Later events stay
                // queued for editArea, preserving order inside a stalled frame.
                const pending = try engine.ui.widgets.takeEdits(key);
                _ = try imui.applyAreaEdits(&self.buffer, &self.state, pending, true);
                switch (k.physical) {
                    .z => self.reveal = if (k.modifiers.shift) try self.state.redo(&self.buffer) else try self.state.undo(&self.buffer),
                    .y => self.reveal = try self.state.redo(&self.buffer),
                    .a => {
                        self.state.selectAll();
                        self.reveal = true;
                    },
                    else => {},
                }
            },
            else => {},
        }
    }

    pub fn draw(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        const font = engine.interface_font orelse return;
        const metrics = try engine.fontMetrics(font);
        var measure_glyphs: [8]res.ShapedGlyph = undefined;
        var measure_places: [8 * res.SubpixelBuckets.most.count()]res.GlyphPlacement = undefined;
        const measured = try engine.shapeText(font, "M", &measure_glyphs, &measure_places);
        const style: imui.TextAreaStyle = .{
            .field = .{
                .box = .{ .normal_fill = colour("171b22"), .hovered_fill = colour("171b22"), .held_fill = colour("171b22"), .disabled_fill = colour("171b22"), .border = colour("394454"), .border_width = 1 },
                .normal_text = colour("e0e6ee"),
                .disabled_text = colour("8993a2"),
                .selection = colour("334d70"),
                .caret = colour("ffffff"),
                .padding = 10,
            },
            .line_height = metrics.lineHeight(),
            .cell_width = text.advance(measured.glyphs),
            .gutter_text = colour("778399"),
        };
        _ = try ui.editArea(key, rect(engine), style, &self.buffer, &self.state, true);
        if (self.reveal) {
            try imui.updateAreaView(&self.buffer, &self.state, rect(engine), style, .{}, true);
            self.reveal = false;
        }
        const visible = try imui.areaVisibleLines(self.state, rect(engine), style);
        const canvas = try ui.drawList();
        // Scratch is reused per visible line, so storage grows with the longest
        // line rather than the viewport. The outer checkpoint covers the box
        // and all lines if shaping or geometry capacity fails part way through.
        const mark = canvas.checkpoint();
        errdefer canvas.restore(mark);
        try imui.drawTextArea(canvas, rect(engine), style, self.state, &.{}, &.{}, try ui.interaction(key), true, engine.ui_white);
        var glyphs: [32768]res.ShapedGlyph = undefined;
        var placements: [32768 * res.SubpixelBuckets.most.count()]res.GlyphPlacement = undefined;
        var number_glyphs: [24]res.ShapedGlyph = undefined;
        var number_places: [24 * res.SubpixelBuckets.most.count()]res.GlyphPlacement = undefined;
        for (visible.start..visible.end) |i| {
            const run = try engine.shapeText(font, self.buffer[self.starts[i]..self.state.lineEnd(i)], &glyphs, &placements);
            var digits: [24]u8 = undefined;
            const number_bytes = try std.fmt.bufPrint(&digits, "{d}", .{i + 1});
            const number = try engine.shapeText(font, number_bytes, &number_glyphs, &number_places);
            const line: imui.AreaLine = .{
                .index = i,
                .label = .{ .run = run, .metrics = metrics, .advance = text.advance(run.glyphs), .atlas = engine.glyphAtlas() },
                .number = .{ .run = number, .metrics = metrics, .advance = text.advance(number.glyphs), .atlas = engine.glyphAtlas() },
            };
            try imui.drawTextAreaLines(canvas, rect(engine), style, self.state, &.{line}, &.{}, try ui.interaction(key), true, engine.ui_white);
        }
    }
};

pub fn main() !void {
    const allocator = std.heap.smp_allocator;
    var engine: lenore.Engine = undefined;
    try engine.init(allocator, .{
        .title = "Lenore: code editor",
        .extent = .{ .width = 1280, .height = 720 },
        .frame_capacity = .{ .instances = 0, .joints = 0 },
        .morph_capacity = .{ .meshes = 0, .weights = 0 },
        .material_capacity = 0,
        .interface_font = .{ .points = 14, .request = .{ .family = "monospace" } },
    });
    defer engine.deinit();
    var level: lenore.Level = .empty(allocator);
    defer level.deinit(&engine.textures);
    const driver = try allocator.create(Driver);
    defer allocator.destroy(driver);
    driver.* = .{};
    try driver.init();
    try engine.run(&level, .{driver});
}

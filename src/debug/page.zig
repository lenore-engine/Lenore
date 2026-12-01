// A debug page: coloured text straight over the scene, in columns down the
// left and right edges and up from the bottom right. The engine fills what it
// measures (the frame rate, the GPU by pass, the extents, the machine) and a
// game adds sections of its own through `show`.
//
// Drawn from the application's `ui_draw` hook, in the swapchain's extent. It
// registers no region, so a click goes through it to the game. A frame's page
// allocates nothing: every line is written into fixed buffers.
const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const res = @import("lenore-resources");

const engine_module = @import("../engine.zig");
const font_module = @import("../text/fonts.zig");
const Machine = @import("machine.zig").Machine;

const Engine = engine_module.Engine;
const FontId = font_module.FontId;

pub const Color = imui.SrgbColor;

pub const colours = struct {
    pub const dim = Color.fromHex("929eaa");
    pub const bright = Color.fromHex("e4ecf4");
    pub const cyan = Color.fromHex("68e5ef");
    pub const orange = Color.fromHex("ffad76");
    pub const pink = Color.fromHex("ffa2d5");
    pub const green = Color.fromHex("93d6a0");
    pub const yellow = Color.fromHex("ead58c");
    pub const red = Color.fromHex("e89d9d");
    pub const blue = Color.fromHex("9ebfed");
};

const shadow = Color.fromHex("080b10").withAlpha(0.85);
// One per GPU pass, in pass order, repeating past the last.
const pass_palette = [_]Color{
    Color.fromHex("89c6ef"), Color.fromHex("e8ac82"), Color.fromHex("c0a2ed"),
    Color.fromHex("8ed4af"), Color.fromHex("e6cf83"), Color.fromHex("e594b9"),
    Color.fromHex("89d5d9"), Color.fromHex("b7ce8c"), Color.fromHex("a7aff0"),
    Color.fromHex("e5b7ce"), Color.fromHex("d1b38b"), Color.fromHex("80bad0"),
    Color.fromHex("d0a0b1"), Color.fromHex("b5c8d8"), Color.fromHex("d5d99d"),
    Color.fromHex("b8a0cd"), Color.fromHex("9cd0cd"),
};

// Logical units.
const row_height: f32 = 18;
const gap: f32 = 7;
const bar_height: f32 = 3;
// The height of a line that holds only bars.
const strip_height: f32 = 6;
// The GPU bar's width at 100% of the frame.
const pass_bar_width: f32 = 300;
// Bytes of one line, which also bounds its glyphs.
const capacity = 384;
const max_spans = 16;

// The size the page's font is opened at, in points.
pub const font_points = 14;

// The system's monospace face at `pixels`, or null where none opens, for the
// caller to fall back to the interface font. Budget errors are the caller's.
pub fn openFont(engine: *Engine, io: std.Io, pixels: u32) !?FontId {
    return engine.loadSystemFont(io, .{ .family = "monospace" }, pixels) catch |err| switch (err) {
        error.OutOfMemory, error.TooManyFaces => |budget| return budget,
        else => {
            std.log.scoped(.lenore).warn("the debug font did not open; using the interface font: {t}", .{err});
            return null;
        },
    };
}

const Span = struct { start: usize, end: usize, color: Color };
const Bar = struct { x: f32, width: f32, color: Color };

// One line of spans, each in its own colour, and coloured bars under them.
// What does not fit is dropped, cut at a UTF-8 boundary.
pub const Line = struct {
    key_color: Color,
    buffer: [capacity]u8 = undefined,
    used: usize = 0,
    spans: [max_spans]Span = undefined,
    count: usize = 0,
    bars: [gpu.timing.Pass.count]Bar = undefined,
    bar_count: usize = 0,

    pub fn text(self: *Line, color: Color, comptime format: []const u8, args: anytype) void {
        if (self.count == self.spans.len or self.used == capacity) return;
        var writer: std.Io.Writer = .fixed(self.buffer[self.used..]);
        writer.print(format, args) catch {};
        var end = self.used + writer.buffered().len;
        while (end > self.used and !std.unicode.utf8ValidateSlice(self.buffer[self.used..end])) end -= 1;
        self.spans[self.count] = .{ .start = self.used, .end = end, .color = color };
        self.count += 1;
        self.used = end;
    }

    // In the section's colour, two spaces after whatever the line holds.
    pub fn key(self: *Line, name: []const u8) void {
        const separator = if (self.count == 0) "" else "  ";
        self.text(self.key_color, "{s}{s}: ", .{ separator, name });
    }

    pub fn field(self: *Line, name: []const u8, comptime format: []const u8, args: anytype) void {
        self.key(name);
        self.text(colours.bright, format, args);
    }

    // The coordinates in their axes' colours.
    pub fn point(self: *Line, name: []const u8, coordinates: [3]f32) void {
        self.key(name);
        for (coordinates, [_]Color{ colours.red, colours.green, colours.blue }, 0..) |coordinate, color, axis| {
            if (axis > 0) self.text(self.key_color, " / ", .{});
            self.text(color, "{d:>10.2}", .{coordinate});
        }
    }

    // `x` and `width` in logical units from the column's edge.
    pub fn bar(self: *Line, x: f32, width: f32, color: Color) void {
        if (self.bar_count == self.bars.len) return;
        self.bars[self.bar_count] = .{ .x = x, .width = width, .color = color };
        self.bar_count += 1;
    }

    fn height(self: *const Line) f32 {
        return if (self.count == 0 and self.bar_count > 0) strip_height else row_height;
    }
};

// One block of lines, filled and then drawn into a column.
pub const Section = struct {
    lines: [32]Line = undefined,
    // Where a line past the last one is written and then dropped.
    overflow: Line = undefined,
    count: usize = 0,
    key_color: Color = colours.cyan,

    pub fn line(self: *Section) *Line {
        const row = if (self.count < self.lines.len) &self.lines[self.count] else &self.overflow;
        self.count = @min(self.count + 1, self.lines.len);
        row.* = .{ .key_color = self.key_color };
        return row;
    }

    fn height(self: *const Section) f32 {
        var total: f32 = 0;
        for (self.lines[0..self.count]) |*row| total += row.height();
        return total;
    }
};

pub const Place = enum { left, right, bottom };

const Column = struct {
    side: enum { left, right },
    edge: enum { top, bottom } = .top,
    // Logical units from the edge to where the next section goes. A column
    // on the bottom edge grows upward.
    y: f32 = gap,
};

pub const Page = struct {
    engine: *Engine,
    ui: *imui.WidgetContext,
    font: FontId,
    // Taken once, so every section reads the same frame.
    stats: Engine.Stats,
    left: Column = .{ .side = .left },
    right: Column = .{ .side = .right },
    bottom: Column = .{ .side = .right, .edge = .bottom },
    section: Section = .{},

    pub const Options = struct {
        // Where the right column starts, in logical units, so it can sit below
        // something the game draws in that corner.
        right_top: f32 = gap,
    };

    pub fn begin(engine: *Engine, ui: *imui.WidgetContext, font: FontId, options: Options) Page {
        return .{
            .engine = engine,
            .ui = ui,
            .font = font,
            .stats = engine.stats(),
            .right = .{ .side = .right, .y = @max(gap, options.right_top) },
        };
    }

    // The engine's sections: the frame rate, the GPU by pass and the extents
    // down the left, the machine at the bottom right.
    pub fn engineSections(self: *Page, machine: *const Machine) !void {
        try self.show(.left, colours.green, frameRate, &self.stats);
        try self.show(.left, colours.cyan, gpuPasses, &self.stats);
        try self.show(.left, colours.cyan, extents, &self.stats);
        try self.show(.bottom, colours.dim, machineRows, machine);
    }

    // Fills a section with `fill(section, context)` and draws it at `place`,
    // with a blank line after it. Keys are in `key_color`.
    pub fn show(self: *Page, place: Place, key_color: Color, comptime fill: anytype, context: anytype) !void {
        self.section = .{ .key_color = key_color };
        fill(&self.section, context);
        try self.draw(switch (place) {
            .left => &self.left,
            .right => &self.right,
            .bottom => &self.bottom,
        });
    }

    fn draw(self: *Page, column: *Column) !void {
        const section = &self.section;
        const scale = self.engine.uiScale();
        const extent = self.engine.swapchain.currentExtent();
        const surface_width = @as(f32, @floatFromInt(extent.width)) / scale.x;
        const surface_height = @as(f32, @floatFromInt(extent.height)) / scale.y;
        var top = switch (column.edge) {
            .top => column.y,
            .bottom => surface_height - column.y - section.height(),
        };
        const canvas = try self.ui.drawList();
        var glyphs: [capacity]res.ShapedGlyph = undefined;
        var placements: [capacity * res.SubpixelBuckets.most.count()]res.GlyphPlacement = undefined;
        for (section.lines[0..section.count]) |*row| {
            const spans = row.spans[0..row.count];
            var labels: [max_spans]imui.Label = undefined;
            var glyph_count: usize = 0;
            var placement_count: usize = 0;
            var width: f32 = 0;
            for (spans, labels[0..spans.len]) |span, *label| {
                label.* = try self.engine.shapeLabel(self.font, row.buffer[span.start..span.end], glyphs[glyph_count..], placements[placement_count..]);
                glyph_count += label.run.glyphs.len;
                placement_count += label.run.placements.len;
                width += label.advance / scale.x;
            }

            var x = switch (column.side) {
                .left => gap,
                .right => surface_width - gap - width,
            };
            for (spans, labels[0..spans.len]) |span, label| {
                const advance = label.advance / scale.x;
                try self.ui.label(try rect(scale, x + 1, top + 1, advance, row_height), ink(shadow), label, true);
                try self.ui.label(try rect(scale, x, top, advance, row_height), ink(span.color), label, true);
                x += advance;
            }
            for (row.bars[0..row.bar_count]) |bar| {
                try canvas.addQuad(try rect(scale, gap + bar.x, top, bar.width, bar_height), .{}, bar.color.premultiplied(), self.engine.ui_white);
            }
            top += row.height();
        }
        column.y += section.height() + row_height;
    }
};

fn frameRate(section: *Section, stats: *const Engine.Stats) void {
    const window = stats.fps orelse return section.line().field("FPS", "Waiting for first window", .{});
    const rate = section.line();
    rate.text(costColor(window.mean_ms), "{d:>4.0}", .{window.fps});
    rate.text(colours.green, " fps", .{});
    rate.key("mean");
    rate.text(costColor(window.mean_ms), "{d:>6.2} ms", .{window.mean_ms});
    rate.key("worst");
    rate.text(costColor(window.worst_ms), "{d:>6.2} ms", .{window.worst_ms});
}

// The frame's total, a bar of the passes in their order, and the slowest
// passes below it. A pass the renderer does not time reads zero.
fn gpuPasses(section: *Section, stats: *const Engine.Stats) void {
    const timings = stats.gpu orelse return section.line().field("GPU", "No timings", .{});
    const total = ms(timings.total());
    const head = section.line();
    head.key("GPU");
    head.text(costColor(total), "{d:>6.2} ms", .{total});

    const Entry = struct { pass: gpu.timing.Pass, ns: u64 };
    var entries: [gpu.timing.Pass.count]Entry = undefined;
    var sum: f64 = 0;
    for (std.enums.values(gpu.timing.Pass), &entries) |pass, *entry| {
        entry.* = .{ .pass = pass, .ns = timings.get(pass) };
        sum += @floatFromInt(entry.ns);
    }
    const stack = section.line();
    var x: f32 = 0;
    for (entries) |entry| {
        const width: f32 = if (sum > 0) @floatCast(pass_bar_width * @as(f64, @floatFromInt(entry.ns)) / sum) else 0;
        stack.bar(x, width, passColor(entry.pass));
        x += width;
    }

    std.mem.sort(Entry, &entries, {}, struct {
        fn slower(_: void, a: Entry, b: Entry) bool {
            return a.ns > b.ns;
        }
    }.slower);
    for (entries[0..@min(8, entries.len)]) |entry| {
        if (entry.ns == 0) break;
        const row = section.line();
        row.text(passColor(entry.pass), "{s: <16}", .{@tagName(entry.pass)});
        row.text(colours.bright, " {d:>6.2} ms", .{ms(entry.ns)});
    }
}

fn extents(section: *Section, stats: *const Engine.Stats) void {
    section.line().field("Output", "{d:>4}x{d:>4}", .{ stats.output.width, stats.output.height });
    section.line().field("Target", "{d:>4}x{d:>4}  x{d}", .{ stats.target.width, stats.target.height, stats.pixel_scale });
}

fn machineRows(section: *Section, machine: *const Machine) void {
    for (machine.rows()) |*entry| section.line().field(entry.key, "{s}", .{entry.value()});
}

fn rect(scale: imui.ScaleFactor, x: f32, y: f32, width: f32, height: f32) !res.Rect {
    return (imui.LogicalRect{ .x = x, .y = y, .width = width, .height = height }).toFramebufferFilled(scale);
}

fn ink(color: Color) imui.LabelStyle {
    const premultiplied = color.premultiplied();
    return .{ .normal_text = premultiplied, .disabled_text = premultiplied };
}

// Green within a 60 Hz frame, yellow within a 30 Hz one, red past it.
fn costColor(frame_ms: f64) Color {
    return if (frame_ms <= 16.7) colours.green else if (frame_ms <= 33.3) colours.yellow else colours.red;
}

fn passColor(pass: gpu.timing.Pass) Color {
    return pass_palette[@as(usize, @backingInt(pass)) % pass_palette.len];
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}

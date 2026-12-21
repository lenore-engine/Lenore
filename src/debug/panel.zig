// A settings panel: rows of a caption and a control (a checkbox, a slider, a
// row of choices) on a plate in a top corner, opened over the game.
//
// It owns no setting. The application writes its rows once, as a function
// `fill(*Rows, context)`, and the panel walks that function in each pass the
// UI needs: once to count the rows, which sizes the plate, then to register
// the controls from `ui_regions`, then to draw them from `ui_draw`. One
// function is what keeps the passes in agreement: imui finds a widget in the
// drawing pass by the identity the registering pass gave it, and a control the
// drawing pass names that the registering pass did not is `UnknownId`. So the
// rows a frame has must not depend on anything that changes between the two
// hooks, a value one of the rows edits included, and `fill` must do nothing but
// write its rows.
//
// Every panel registers under the same scope, so one frame holds one panel: a
// second registers the same keys and is refused as a duplicate.
//
// A control hands back whether this frame changed its value, which it has
// already written, so applying a change with side effects is the caller's.
//
// Drawn with imui's widgets in the engine's interface font. A panel without a
// font never opens.
const std = @import("std");
const imui = @import("lenore-imui");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");

const engine_module = @import("../engine.zig");
const font_module = @import("../text/fonts.zig");

const Engine = engine_module.Engine;
const FontId = font_module.FontId;

// Logical units, turned into framebuffer pixels for the output the window is on.
const margin: f32 = 8;
const padding: f32 = 6;
const row_gap: f32 = 2;
// The caption's share of a row; the control takes the rest.
const caption_share: f32 = 0.45;

const palette = struct {
    const plate = imui.SrgbColor.fromHex("101418").withAlpha(0.85);
    const control = imui.SrgbColor.fromHex("1c2229");
    const hovered = imui.SrgbColor.fromHex("2a3440");
    const held = imui.SrgbColor.fromHex("35506b");
    const chosen = imui.SrgbColor.fromHex("35506b");
    const disabled = imui.SrgbColor.fromHex("15191e");
    const border = imui.SrgbColor.fromHex("3a4550");
    const focus = imui.SrgbColor.fromHex("8fb3d8");
    const track = imui.SrgbColor.fromHex("2a3440");
    const text = imui.SrgbColor.fromHex("e6e9ec");
    const dim = imui.SrgbColor.fromHex("8a96a1");
};

fn buttonStyle(fill: imui.SrgbColor) imui.ButtonStyle {
    return .{
        .normal_fill = fill.premultiplied(),
        .hovered_fill = palette.hovered.premultiplied(),
        .held_fill = palette.held.premultiplied(),
        .disabled_fill = palette.disabled.premultiplied(),
        .border = palette.border.premultiplied(),
        .focused_border = palette.focus.premultiplied(),
        .border_width = 1,
        .radius = 3,
    };
}

const caption_style: imui.LabelStyle = .{
    .normal_text = palette.text.premultiplied(),
    .disabled_text = palette.dim.premultiplied(),
    .vertical = .middle,
};

const heading_style: imui.LabelStyle = .{
    .normal_text = palette.dim.premultiplied(),
    .disabled_text = palette.dim.premultiplied(),
    .vertical = .middle,
};

const choice_style: imui.LabelStyle = .{
    .normal_text = palette.text.premultiplied(),
    .disabled_text = palette.dim.premultiplied(),
    .horizontal = .center,
    .vertical = .middle,
};

const checkbox_style: imui.CheckboxStyle = .{
    .box = buttonStyle(palette.control),
    .mark = palette.text.premultiplied(),
    .mark_inset = 5,
    .mark_radius = 2,
};

const slider_style: imui.SliderStyle = .{
    .track = palette.track.premultiplied(),
    .disabled_track = palette.disabled.premultiplied(),
    .knob = buttonStyle(palette.control),
    .track_thickness = 4,
    .knob_width = 12,
};

// The panel's keys are derived under this scope, apart from the game's.
const scope: imui.IdKey = .{ .string = "lenore.panel" };
const plate_key: imui.IdKey = .{ .string = "plate" };

// The most choices one row holds. A row's keys are counted from its index
// times this, so a row with more would take the next row's.
pub const max_choices = 16;

// Bytes of a slider's caption with its reading, and the glyphs any caption is
// shaped into. The shaper keeps the prefix that fits (`Fonts.shape`), so a
// longer caption is cut.
const caption_capacity = 64;
const max_placements = caption_capacity * res.SubpixelBuckets.most.count();

pub const Side = enum { left, right };

// Where each row goes, in logical units, for a given window, line height and
// row count. Rows are the font's line plus padding high, and shrink together
// when the window is too short to hold them all.
pub const Layout = struct {
    plate: imui.LogicalRect,
    row_height: f32,

    // `surface` is the swapchain's extent and `line` the font's line height,
    // both in logical units.
    pub fn of(surface: [2]f32, line: f32, rows: u32, side: Side, width: f32) Layout {
        const count: f32 = @floatFromInt(rows);
        const gaps = if (rows > 1) (count - 1) * row_gap else 0;
        const available = surface[1] - 2 * (margin + padding) - gaps;
        const row_height = if (rows == 0) 0 else @max(0, @min(line + padding, available / count));
        const plate_width = std.math.clamp(width, 0, @max(0, surface[0] - 2 * margin));
        return .{
            .plate = .{
                .x = switch (side) {
                    .left => margin,
                    .right => @max(margin, surface[0] - margin - plate_width),
                },
                .y = margin,
                .width = plate_width,
                .height = 2 * padding + count * row_height + gaps,
            },
            .row_height = row_height,
        };
    }

    pub fn whole(self: Layout, index: u32) imui.LogicalRect {
        const at: f32 = @floatFromInt(index);
        return .{
            .x = self.plate.x + padding,
            .y = self.plate.y + padding + at * (self.row_height + row_gap),
            .width = @max(0, self.plate.width - 2 * padding),
            .height = self.row_height,
        };
    }

    pub fn caption(self: Layout, index: u32) imui.LogicalRect {
        var rect = self.whole(index);
        rect.width *= caption_share;
        return rect;
    }

    pub fn control(self: Layout, index: u32) imui.LogicalRect {
        var rect = self.whole(index);
        const caption_width = rect.width * caption_share;
        rect.x += caption_width;
        rect.width -= caption_width;
        return rect;
    }

    // A checkbox is square, at the start of its control.
    pub fn box(self: Layout, index: u32) imui.LogicalRect {
        var rect = self.control(index);
        rect.width = @min(rect.width, rect.height);
        return rect;
    }

    // Choice `choice_index` of `count`, side by side across the control.
    pub fn choice(self: Layout, index: u32, choice_index: usize, count: usize) imui.LogicalRect {
        return across(self.control(index), choice_index, count);
    }

    // Tab `tab_index` of `count`, side by side across the whole row.
    pub fn tab(self: Layout, index: u32, tab_index: usize, count: usize) imui.LogicalRect {
        return across(self.whole(index), tab_index, count);
    }

    fn across(row: imui.LogicalRect, part: usize, count: usize) imui.LogicalRect {
        var rect = row;
        const n: f32 = @floatFromInt(count);
        const each = @max(0, (rect.width - row_gap * (n - 1)) / n);
        rect.x += @as(f32, @floatFromInt(part)) * (each + row_gap);
        rect.width = each;
        return rect;
    }
};

const Phase = enum { counting, registering, drawing };

// The pen `fill` writes its rows with. Each call is one row, in order.
pub const Rows = struct {
    phase: Phase,
    engine: *Engine,
    ui: *imui.WidgetContext,
    font: FontId,
    layout: Layout,
    scale: imui.ScaleFactor,
    next: u32 = 0,
    // A tab pressed while drawing, applied once every row is drawn: the rows
    // after it were registered for the tab selected before the press.
    pressed: ?struct { selected: *usize, tab: usize } = null,

    fn take(self: *Rows) u32 {
        const index = self.next;
        self.next += 1;
        return index;
    }

    fn key(index: u32, choice_index: usize) imui.IdKey {
        return .{ .integer = @as(u64, index) * max_choices + choice_index };
    }

    fn rect(self: *const Rows, logical: imui.LogicalRect) !res.Rect {
        return logical.toFramebufferFilled(self.scale);
    }

    fn label(self: *Rows, logical: imui.LogicalRect, style: imui.LabelStyle, text: []const u8) !void {
        var glyphs: [caption_capacity]res.ShapedGlyph = undefined;
        var placements: [max_placements]res.GlyphPlacement = undefined;
        const shaped = try self.engine.shapeLabel(self.font, text, &glyphs, &placements);
        try self.ui.label(try self.rect(logical), style, shaped, true);
    }

    // A line of dim text across the row, over the rows it names.
    pub fn heading(self: *Rows, text: []const u8) !void {
        const index = self.take();
        if (self.phase == .drawing) try self.label(self.layout.whole(index), heading_style, text);
    }

    pub fn checkbox(self: *Rows, text: []const u8, value: *bool) !bool {
        const index = self.take();
        switch (self.phase) {
            .counting => return false,
            .registering => {
                try self.ui.register(key(index, 0), try self.rect(self.layout.box(index)), .{ .focusable = true });
                return false;
            },
            .drawing => {
                try self.label(self.layout.caption(index), caption_style, text);
                return self.ui.checkbox(key(index, 0), try self.rect(self.layout.box(index)), value, checkbox_style, true);
            },
        }
    }

    // The caption carries the value as `reading` formats it, after the name.
    // The slider snaps the value to the range's step and clamps it to the
    // range on every drawn frame, so a value that starts off the step reports
    // a change on the first frame the panel is drawn.
    pub fn slider(self: *Rows, text: []const u8, value: *f32, range: imui.SliderRange, comptime reading: []const u8) !bool {
        const index = self.take();
        switch (self.phase) {
            .counting => return false,
            .registering => {
                try self.ui.register(key(index, 0), try self.rect(self.layout.control(index)), .{ .focusable = true });
                return false;
            },
            .drawing => {
                const moved = try self.ui.slider(key(index, 0), try self.rect(self.layout.control(index)), value, range, slider_style, true);
                var buffer: [caption_capacity]u8 = undefined;
                const caption = std.fmt.bufPrint(&buffer, "{s}  " ++ reading, .{ text, value.* }) catch text;
                try self.label(self.layout.caption(index), caption_style, caption);
                return moved;
            },
        }
    }

    // Opt-in look controls for a reference renderer's screen-shadow pass.
    // The row count stays fixed across input routing and drawing.
    pub fn screenShadows(self: *Rows, settings: *scene.ScreenShadowSettings) !void {
        try self.heading("Screen shadows");
        _ = try self.checkbox("Enabled", &settings.enabled);
        var override = settings.toward != null;
        var direction_changed = try self.checkbox("Use custom direction", &override);
        var direction = settings.toward orelse [3]f32{ 0, 1, 0 };
        const largest = @max(1, @abs(direction[0]), @abs(direction[1]), @abs(direction[2]));
        inline for (.{ "Toward X", "Toward Y", "Toward Z" }, 0..) |name, axis| {
            direction[axis] = if (std.math.isFinite(direction[axis])) direction[axis] / largest else 0;
            const moved = try self.finiteSlider(name, &direction[axis], .{ .min = -1, .max = 1 }, "{d:.3}");
            direction_changed = direction_changed or moved;
        }
        if (direction_changed) settings.toward = if (override) direction else null;
        if (try self.sampleSlider("Samples", &settings.samples, 1, 1024)) {
            settings.hard_samples = @min(settings.hard_samples, settings.samples);
            settings.fade_samples = @min(settings.fade_samples, settings.samples);
        }
        const limit = std.math.clamp(settings.samples, 1, 1024);
        _ = try self.sampleSlider("Hard samples", &settings.hard_samples, 0, limit);
        _ = try self.sampleSlider("Fade samples", &settings.fade_samples, 0, limit);
        _ = try self.finiteSlider("Strength", &settings.strength, .{ .min = 0, .max = 1, .step = 0.01 }, "{d:.2}");
        _ = try self.finiteSlider("Thickness", &settings.surface_thickness, .{ .min = 0.0001, .max = 0.1, .step = 0.0001 }, "{d:.4}");
        _ = try self.finiteSlider("Bilinear threshold", &settings.bilinear_threshold, .{ .min = 0, .max = 0.2, .step = 0.001 }, "{d:.3}");
        _ = try self.finiteSlider("Contrast", &settings.contrast, .{ .min = 1, .max = 16, .step = 0.1 }, "{d:.1}");
        _ = try self.checkbox("Ignore edges", &settings.ignore_edges);
    }

    pub fn sunShadow(self: *Rows, settings: *scene.SunShadowSettings) !void {
        try self.heading("Sun shadows");
        _ = try self.checkbox("Enabled", &settings.enabled);
        _ = try self.finiteSlider("Strength", &settings.strength, .{ .min = 0, .max = 1, .step = 0.01 }, "{d:.2}");
        _ = try self.finiteSlider("Normal offset texels", &settings.normal_offset_texels, .{ .min = 0, .max = 8, .step = 0.05 }, "{d:.2}");
        _ = try self.finiteSlider("Bias clamp texels", &settings.bias_clamp_texels, .{ .min = 0.05, .max = 8, .step = 0.05 }, "{d:.2}");
        _ = try self.finiteSlider("Source degrees", &settings.source_degrees, .{ .min = 0, .max = 5, .step = 0.01 }, "{d:.2}");
        _ = try self.finiteSlider("Least filter texels", &settings.least_filter_texels, .{ .min = 0.5, .max = 8, .step = 0.05 }, "{d:.2}");
        _ = try self.sampleSlider("Least filter taps", &settings.least_filter_taps, 1, 16);
        _ = try self.checkbox("Temporal spin", &settings.temporal_spin);
        _ = try self.sampleSlider("Revector texels", &settings.revector_texels, 0, 128);
    }

    fn finiteSlider(self: *Rows, name: []const u8, value: *f32, range: imui.SliderRange, comptime reading: []const u8) !bool {
        var shown = if (std.math.isFinite(value.*)) value.* else range.min;
        if (!try self.slider(name, &shown, range, reading)) return false;
        value.* = shown;
        return true;
    }

    fn sampleSlider(self: *Rows, name: []const u8, value: *u32, minimum: u32, maximum: u32) !bool {
        var count: f32 = @floatFromInt(value.*);
        if (!try self.slider(name, &count, .{ .min = @floatFromInt(minimum), .max = @floatFromInt(maximum), .step = 1 }, "{d:.0}")) return false;
        const previous = value.*;
        value.* = @intFromFloat(count);
        return value.* != previous;
    }

    // A row of buttons, one per name, the selected one filled. True on the
    // frame a press moved `selected`; a press on the selected one is not a
    // change.
    pub fn choice(self: *Rows, text: []const u8, comptime names: []const []const u8, selected: *usize) !bool {
        comptime std.debug.assert(names.len > 0 and names.len <= max_choices);
        const index = self.take();
        switch (self.phase) {
            .counting => return false,
            .registering => {
                for (0..names.len) |i| {
                    try self.ui.register(key(index, i), try self.rect(self.layout.choice(index, i, names.len)), .{ .focusable = true });
                }
                return false;
            },
            .drawing => {
                try self.label(self.layout.caption(index), caption_style, text);
                var changed = false;
                for (names, 0..) |name, i| {
                    const logical = self.layout.choice(index, i, names.len);
                    const fill = if (selected.* == i) palette.chosen else palette.control;
                    if (try self.ui.button(key(index, i), try self.rect(logical), buttonStyle(fill), true) and selected.* != i) {
                        selected.* = i;
                        changed = true;
                    }
                    try self.label(logical, choice_style, name);
                }
                return changed;
            },
        }
    }

    // A row of buttons across the whole width, one per name, the selected
    // one filled. What the caller writes below it may depend on `selected`.
    // A press moves `selected` after this frame's rows are drawn, so the new
    // tab's rows appear on the next frame. One press is kept per frame.
    pub fn tabs(self: *Rows, comptime names: []const []const u8, selected: *usize) !void {
        comptime std.debug.assert(names.len > 0 and names.len <= max_choices);
        const index = self.take();
        switch (self.phase) {
            .counting => {},
            .registering => {
                for (0..names.len) |i| {
                    try self.ui.register(key(index, i), try self.rect(self.layout.tab(index, i, names.len)), .{ .focusable = true });
                }
            },
            .drawing => {
                for (names, 0..) |name, i| {
                    const logical = self.layout.tab(index, i, names.len);
                    const fill = if (selected.* == i) palette.chosen else palette.control;
                    if (try self.ui.button(key(index, i), try self.rect(logical), buttonStyle(fill), true) and selected.* != i) {
                        self.pressed = .{ .selected = selected, .tab = i };
                    }
                    try self.label(logical, choice_style, name);
                }
            },
        }
    }
};

pub const Panel = struct {
    font: ?FontId,
    side: Side = .right,
    // The plate's width, in logical units; a narrower window narrows it.
    width: f32 = 400,
    open: bool = false,
    // Whether this frame's registering pass saw the panel open. A key opens
    // it while the frame's events are routed, after the regions were
    // registered, and a control drawn without its region is one the UI
    // refuses. It is drawn from the next frame.
    registered: bool = false,
    // The plate's height as the registering pass laid it out, logical units.
    height: f32 = 0,

    pub fn init(engine: *const Engine, side: Side) Panel {
        return .{ .font = engine.interface_font, .side = side };
    }

    // Does nothing without a font, so a panel that cannot draw is never
    // reported as open.
    pub fn toggle(self: *Panel) void {
        if (self.font == null) return;
        self.open = !self.open;
    }

    // How far down the panel reaches in logical units, so what is drawn in the
    // same corner can start below it. Zero when it is not drawn this frame.
    pub fn bottom(self: *const Panel) f32 {
        return if (self.registered) margin + self.height + margin else 0;
    }

    // From the application's `ui_regions` hook.
    pub fn regions(self: *Panel, engine: *Engine, ui: *imui.WidgetContext, comptime fill: anytype, context: anytype) !void {
        self.registered = false;
        if (!self.open) return;
        const font = self.font orelse return;
        var rows = try self.begin(.registering, engine, ui, font, fill, context);
        self.height = rows.layout.plate.height;

        try ui.pushId(scope);
        defer ui.popId();
        // The plate under the controls, so a click that misses one stays in
        // the panel instead of reaching the game.
        try ui.register(plate_key, try rows.rect(rows.layout.plate), .{});
        try ui.pushClip(try rows.rect(rows.layout.plate));
        defer ui.popClip();
        try fill(&rows, context);
        self.registered = true;
    }

    // From the application's `ui_draw` hook, with the `fill` and `context`
    // the registering pass had.
    pub fn draw(self: *const Panel, engine: *Engine, ui: *imui.WidgetContext, comptime fill: anytype, context: anytype) !void {
        if (!self.registered) return;
        const font = self.font orelse return;
        var rows = try self.begin(.drawing, engine, ui, font, fill, context);
        const plate = try rows.rect(rows.layout.plate);
        const canvas = try ui.drawList();
        try canvas.addQuad(plate, .{}, palette.plate.premultiplied(), engine.ui_white);

        // The same scope and clip the registering pass pushed, in the same
        // order, so each control here is the one registered there.
        try ui.pushId(scope);
        defer ui.popId();
        try ui.pushClip(plate);
        defer ui.popClip();
        try fill(&rows, context);
        if (rows.pressed) |pressed| pressed.selected.* = pressed.tab;
    }

    // Counts the rows and lays them out, and returns the pen for `phase`.
    fn begin(self: *const Panel, phase: Phase, engine: *Engine, ui: *imui.WidgetContext, font: FontId, comptime fill: anytype, context: anytype) !Rows {
        const scale = engine.uiScale();
        const extent = engine.swapchain.currentExtent();
        const surface: [2]f32 = .{
            @as(f32, @floatFromInt(extent.width)) / scale.x,
            @as(f32, @floatFromInt(extent.height)) / scale.y,
        };
        const line = (try engine.fontMetrics(font)).lineHeight() / scale.y;
        var counter: Rows = .{ .phase = .counting, .engine = engine, .ui = ui, .font = font, .layout = undefined, .scale = scale };
        try fill(&counter, context);
        return .{
            .phase = phase,
            .engine = engine,
            .ui = ui,
            .font = font,
            .layout = .of(surface, line, counter.next, self.side, self.width),
            .scale = scale,
        };
    }
};

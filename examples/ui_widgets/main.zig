const std = @import("std");
const imui = @import("lenore-imui");
const lenore = @import("lenore");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const text = @import("lenore-text");

fn colour(comptime hex: []const u8) res.PremultipliedColor {
    return imui.SrgbColor.fromHex(hex).premultiplied();
}
fn rect(x: f32, y: f32, width: f32, height: f32) res.Rect {
    return .{ .x = x, .y = y, .width = width, .height = height };
}
const box: imui.ButtonStyle = .{ .normal_fill = colour("283343"), .hovered_fill = colour("394b63"), .held_fill = colour("476486"), .disabled_fill = colour("202833"), .border = colour("52657e"), .focused_border = colour("97c7ff"), .border_width = 1 };
const label_style: imui.LabelStyle = .{ .normal_text = colour("e0e6ee"), .disabled_text = colour("8993a2") };
const dropdown_style: imui.DropdownStyle = .{ .button = box, .item = box, .text = label_style, .row_height = 30 };
const scroll_style: imui.ScrollAreaStyle = .{ .background = colour("171b22"), .track = colour("202833"), .thumb = box };
const help_style: imui.TooltipStyle = .{ .background = colour("43546a"), .text = label_style };
const choice_key: imui.IdKey = .{ .string = "choice" };
const tab_key: imui.IdKey = .{ .string = "panels" };
const scroll_key: imui.IdKey = .{ .string = "list" };
const control_keys = [_]imui.IdKey{ .{ .string = "enabled" }, .{ .string = "gain" } };
const help = [_][]const u8{ "Enable or disable the preview", "Set preview gain with drag or arrow keys" };
const choice_rect = rect(24, 24, 200, 32);
const check_rect = rect(250, 24, 28, 28);
const gain_rect = rect(480, 24, 220, 28);
const tab_rect = rect(24, 82, 676, 34);
const panel_rect = rect(24, 126, 676, 48);
const content_size: imui.LogicalSize = .{ .width = 600, .height = 200 * 28 };

const Shaped = struct {
    glyphs: [96]res.ShapedGlyph = undefined,
    placements: [96 * res.SubpixelBuckets.most.count()]res.GlyphPlacement = undefined,

    fn label(self: *Shaped, engine: *lenore.Engine, bytes: []const u8) !imui.Label {
        const font = engine.interface_font orelse return error.FontUnavailable;
        const run = try engine.shapeText(font, bytes, &self.glyphs, &self.placements);
        return .{ .run = run, .metrics = try engine.fontMetrics(font), .advance = text.advance(run.glyphs), .atlas = engine.glyphAtlas() };
    }
};

const Driver = struct {
    pub const hooks: lenore.Hooks(Driver) = .{ .ui_regions = regions, .ui_draw = draw, .event = event };
    dropdown: imui.DropdownState = .{},
    selected: usize = 0,
    active: usize = 0,
    enabled: bool = true,
    gain: f32 = 0.5,
    offset: imui.Point = .{ .x = 0, .y = 0 },
    scroll: imui.ScrollAreaState = .{},
    tooltips: [2]imui.TooltipState = .{ .{}, .{} },
    next_redraw_ns: ?u64 = null,
    quit: bool = false,

    fn window(engine: *lenore.Engine) res.Rect {
        const extent = engine.swapchain.currentExtent();
        return rect(0, 0, @floatFromInt(extent.width), @floatFromInt(extent.height));
    }
    fn listRect(engine: *lenore.Engine) res.Rect {
        const view = window(engine);
        return rect(24, 190, @max(0, view.width - 48), @max(0, view.height - 214));
    }
    pub fn regions(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        try ui.register(control_keys[0], check_rect, .{ .focusable = true });
        try ui.register(control_keys[1], gain_rect, .{ .focusable = true });
        try ui.register(tab_key, tab_rect, .{ .focusable = true, .navigation = true });
        _ = try ui.registerScrollArea(scroll_key, listRect(engine), content_size, self.offset, scroll_style, true);
        // Open popups register last, under the window clip, matching the draw tail.
        try ui.registerDropdown(choice_key, choice_rect, window(engine), self.dropdown, true);
    }
    pub fn event(self: *Driver, engine: *lenore.Engine, e: platform.Event, consumed: bool) !void {
        switch (e.payload) {
            .key => |k| if (k.physical == .escape and k.action == .press and !consumed) {
                self.quit = true;
                engine.requestExit();
            },
            else => {},
        }
    }
    pub fn draw(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        const canvas = try ui.drawList();
        try canvas.addQuad(window(engine), .{}, colour("10141b"), engine.ui_white);
        const list = try imui.dropdownListRect(choice_rect, window(engine), 3, dropdown_style.row_height);
        _ = try ui.dropdown(choice_key, choice_rect, list, &self.dropdown, &self.selected, 3, true);
        var choices: [3]Shaped = undefined;
        var choice_labels: [3]imui.Label = undefined;
        for ([_][]const u8{ "Chromatic", "Major", "Minor" }, &choices, &choice_labels) |bytes, *storage, *label| label.* = try storage.label(engine, bytes);
        try ui.dropdownButton(choice_key, choice_rect, dropdown_style, choice_labels[self.selected], true);
        _ = try ui.checkbox(control_keys[0], check_rect, &self.enabled, .{ .box = box, .mark = colour("97c7ff"), .mark_inset = 6 }, true);
        var scratch: Shaped = undefined;
        try ui.label(rect(290, 24, 180, 28), label_style, try scratch.label(engine, "Preview enabled"), true);
        _ = try ui.slider(control_keys[1], gain_rect, &self.gain, .{ .min = 0, .max = 1, .step = 0.05 }, .{ .track = colour("43546a"), .disabled_track = colour("202833"), .knob = box, .track_thickness = 6, .knob_width = 18 }, true);
        var tab_storage: [3]Shaped = undefined;
        var tabs: [3]imui.Label = undefined;
        for ([_][]const u8{ "Tracks", "Instrument", "Project" }, &tab_storage, &tabs) |bytes, *storage, *label| label.* = try storage.label(engine, bytes);
        var active_box = box;
        active_box.normal_fill = colour("476486");
        _ = try ui.tabs(tab_key, tab_rect, &self.active, &tabs, .{ .inactive = box, .active = active_box, .text = label_style }, true);
        const panels = [_][]const u8{ "Tracks: wheel the list or drag its scrollbar", "Instrument: preview gain and scale are above", "Project: choose a scale from the dropdown" };
        try ui.label(panel_rect, label_style, try scratch.label(engine, panels[self.active]), true);
        const geometry = try ui.scrollArea(scroll_key, listRect(engine), content_size, &self.offset, &self.scroll, scroll_style, true);
        try ui.pushClip(geometry.viewport);
        {
            defer ui.popClip();
            const first: usize = @intFromFloat(@min(199, @floor(self.offset.y / 28)));
            const count: usize = @intFromFloat(@min(200, @ceil(geometry.viewport.height / 28) + 1));
            for (first..@min(200, first + count)) |i| {
                const row = rect(geometry.viewport.x + 8, geometry.viewport.y + @as(f32, @floatFromInt(i)) * 28 - self.offset.y, @max(0, geometry.viewport.width - 16), 28);
                var bytes: [48]u8 = undefined;
                const caption = try std.fmt.bufPrint(&bytes, "Track {d:0>3}    Long list item", .{i + 1});
                try ui.label(row, label_style, try scratch.label(engine, caption), true);
            }
        }
        self.next_redraw_ns = null;
        const now = engine.clock.now();
        for (control_keys, &self.tooltips, help) |key, *state, bytes| {
            const timing = try ui.tooltip(key, state, now);
            if (timing.next_redraw_ns) |due| self.next_redraw_ns = @min(self.next_redraw_ns orelse due, due);
            if (timing.visible) {
                const anchor = (try ui.interaction(key)).pointer orelse continue;
                const label = try scratch.label(engine, bytes);
                const tooltip = try imui.tooltipRect(anchor, .{ .width = label.advance + 2 * help_style.padding, .height = label.height() + 2 * help_style.padding }, window(engine), help_style.gap);
                try ui.tooltipLabel(tooltip, help_style, label);
            }
        }
        try ui.dropdownList(list, dropdown_style, self.dropdown, &choice_labels);
        // Finish one whole frame before returning to the event/deadline wait.
        engine.requestExit();
    }
};

pub fn main() !void {
    const allocator = std.heap.smp_allocator;
    var engine: lenore.Engine = undefined;
    try engine.init(allocator, .{ .title = "Lenore: UI widgets", .extent = .{ .width = 960, .height = 720 }, .frame_capacity = .{ .instances = 0, .joints = 0 }, .morph_capacity = .{ .meshes = 0, .weights = 0 }, .material_capacity = 0, .interface_font = .{ .points = 14 } });
    defer engine.deinit();
    if (engine.interface_font == null) return error.FontUnavailable;
    var level: lenore.Level = .empty(allocator);
    defer level.deinit(&engine.textures);
    var driver: Driver = .{};
    // Engine.run has an event-only pause but no deadline pause. Returning after
    // a completed frame lets this example sleep on events with a tooltip bound.
    // run drains the device on return; a host with timed pacing can keep it live.
    while (!driver.quit and !engine.window.shouldClose()) {
        try engine.run(&level, .{&driver});
        if (driver.quit or engine.window.shouldClose()) break;
        if (driver.next_redraw_ns) |due| {
            const now = engine.clock.now();
            if (now < due) engine.platform_host.waitEventsTimeout(@as(f64, @floatFromInt(due - now)) / std.time.ns_per_s);
        } else engine.platform_host.waitEvents();
    }
}

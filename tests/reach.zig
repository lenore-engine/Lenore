const imui = @import("lenore-imui");
const lenore = @import("lenore");

// What the compiler would otherwise never look at.
//
// A test reaches only what it calls. Most of the engine's surface needs a live
// window, device and level rather than an arithmetic fixture; referencing those
// functions compiles their bodies, so this makes `zig build test` a check on the
// composition as well as on the host-side policy.
//
// `run` is the whole frame loop, so what it calls is compiled through it and
// needs no line of its own. Anything here that gains a test which really calls
// it should lose its line.

test "the device-facing surface is compiled" {
    _ = &lenore.Engine.init;
    _ = &lenore.Engine.setRenderScale;
    _ = &lenore.Engine.shiftOrigin;
    _ = &lenore.Engine.temporalFrame;
    _ = &lenore.Engine.temporalLayout;
    _ = &lenore.Engine.temporalSet;
    _ = &lenore.Engine.stats;
    _ = &lenore.Engine.deinit;
    _ = &lenore.Engine.install;
    _ = &lenore.Engine.frameCamera;
    _ = &lenore.Engine.unload;
    // Its fallback drains the device, so nothing host-side reaches the body.
    _ = &lenore.Engine.retire;
    _ = &lenore.Engine.refitSun;
    _ = &lenore.Engine.refitLocalShadows;
    _ = &lenore.Engine.setHighClouds;
    _ = &lenore.Engine.setStars;
    _ = &lenore.Engine.setAtmosphere;
    _ = &lenore.Engine.relightSky;
    _ = &lenore.Engine.relightMoon;
    _ = &lenore.Engine.setMoonMap;
    _ = &lenore.Engine.setAirglow;
    _ = &lenore.Engine.readSkyCube;
    _ = &lenore.Engine.setStarSky;
    _ = &lenore.Engine.setMoonGlow;
    _ = &lenore.Engine.setStyleTexture;
    _ = &lenore.Engine.buildIndirect;
    _ = &lenore.Engine.settleIndirect;
    _ = &lenore.Engine.prepareIndirect;
    _ = &lenore.Engine.abandonIndirect;
    _ = &lenore.Engine.promoteIndirect;
    // The scale it reads comes off the window, so the body needs one. The
    // arithmetic it hands that scale to is `fontPixelsFor`, tested on its own.
    _ = &lenore.Engine.fontPixels;
    // The loop is generic over its driver, and `_ = &fn` does not instantiate a
    // generic function. `tests/engine.zig` calls it with a driver instead, which
    // is what compiles the body.

    // Reaches the morph prepass, so it needs a device. What it orders is tested
    // through `DrawPlan.rebuild`, `World.packJoints` and the animators
    // separately; this is what compiles the body that puts them in sequence.
    _ = &lenore.World.update;
    _ = &lenore.translate.fillVertexSources;

    // The upload half of the image pass. Everything it decides is reachable
    // without a device and tested separately; what needs one is the transfer it
    // hands each decoded image to.
    _ = &lenore.images.ImageLoader.load;
    _ = &lenore.images.ImageLoader.textureSet;

    // Reading an environment is three transfers and a cache. What decides
    // whether the table it read is the right one is `lutChannels`, which is
    // tested on its own.
    _ = &lenore.environment.load;
    _ = &lenore.environment.Loaded.release;

    // Opening a model is one upload batch and one prepass registration, so all
    // of it needs a device. What it decides that does not is in `World`, which
    // has its own tests.
    _ = &lenore.Level.init;
    _ = &lenore.Level.deinit;
    _ = &lenore.Level.openEnvironment;
    _ = &lenore.Level.uploadLightmap;
    _ = &lenore.Level.install;

    // The debug tools lay themselves out against the swapchain and shape with
    // the engine's fonts. Their state is tested on the host in
    // `tests/console.zig`; these compile the halves that need a window.
    _ = &lenore.Console.init;
    _ = &lenore.Console.regions;
    _ = &lenore.Console.draw;
    _ = &lenore.debug.Overlay.init;
    _ = &lenore.debug.Overlay.draw;
    _ = &lenore.debug.Page.begin;
    _ = &lenore.debug.Page.engineSections;
    _ = &lenore.debug.openFont;
    _ = &lenore.debug.Panel.init;
    _ = &lenore.debug.PanelRows.screenShadows;
    _ = &lenore.debug.PanelRows.sunShadow;
    _ = &lenore.Engine.depthPrepassFormats;
    _ = &lenore.Engine.screenShadowView;
    _ = &panelRegions;
    _ = &panelDraw;
}

// `Panel.regions` and `Panel.draw` are generic over the rows, and `_ = &` on a
// generic function analyses no body. These instantiate them with every kind of
// row.
const PanelSettings = struct {
    on: bool = false,
    amount: f32 = 0,
    picked: usize = 0,
};

fn panelRows(rows: *lenore.debug.PanelRows, settings: *PanelSettings) !void {
    try rows.heading("heading");
    _ = try rows.checkbox("checkbox", &settings.on);
    _ = try rows.slider("slider", &settings.amount, .{ .min = 0, .max = 1, .step = 0.1 }, "{d:.1}");
    _ = try rows.choice("choice", &.{ "one", "two" }, &settings.picked);
    try rows.tabs(&.{ "one", "two" }, &settings.picked);
}

fn panelRegions(panel: *lenore.debug.Panel, engine: *lenore.Engine, ui: *imui.WidgetContext, settings: *PanelSettings) !void {
    try panel.regions(engine, ui, panelRows, settings);
}

fn panelDraw(panel: *const lenore.debug.Panel, engine: *lenore.Engine, ui: *imui.WidgetContext, settings: *PanelSettings) !void {
    try panel.draw(engine, ui, panelRows, settings);
}

test "the two-dimensional surface is compiled" {
    _ = &lenore.Device2D.init;
    _ = &lenore.Device2D.deinit;
    _ = &lenore.Device2D.addImage;
    _ = &lenore.Device2D.removeImage;
    _ = &lenore.Device2D.openSystemFont;
    _ = &lenore.Device2D.closeFont;
    _ = &lenore.Device2D.shape;
    _ = &lenore.Surface2D.init;
    _ = &lenore.Surface2D.deinit;
    _ = &lenore.Surface2D.resized;
    _ = &lenore.Surface2D.dynamicHandle;
    _ = &lenore.Surface2D.bindImage;
    _ = &lenore.Surface2D.unbindImage;

    // `frame` is generic over its drawing, so naming it compiles nothing. The
    // inferred error set of a call forces the body to be analysed.
    const Draw = struct {
        fn draw(_: void, _: *lenore.Surface2D, _: *imui.Canvas) !void {}
    };
    var surface: lenore.Surface2D = undefined;
    _ = @TypeOf(surface.frame({}, Draw.draw));
}

test "application sun shadows compile through the engine API" {
    _ = &lenore.Engine.sunCastersMoved;
    _ = &lenore.Engine.recastSun;
    _ = &lenore.Engine.setSunCascadeBakeModes;
    _ = &lenore.Engine.setSunCascadeBakeIntervals;
    _ = &lenore.Engine.sunShadowFormats;
    _ = &lenore.Engine.sunShadowSetLayout;
    _ = &lenore.Engine.sunShadowSet;
    _ = &lenore.Engine.sunShadowBlock;
}

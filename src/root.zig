// The engine: the one place that consumes every lenore-* module at once.
//
// That is a structural position and not a convenience. A module names no
// sibling, so nothing else may hold a value from two of them, and every
// translation between them is therefore written here or written again by
// whoever declines to use this. The same rule places composition and policy:
// the frame loop, lifetimes, the world, and time.
//
// The modules remain usable without this. Each builds and tests from its own
// directory, and an application that wants its own composition imports them
// directly. What it inherits in exchange is the translation layer above.

const time = @import("time.zig");
const engine = @import("engine.zig");
const indirect = @import("3d/indirect.zig");
const look_module = @import("3d/look.zig");
const shadow = @import("3d/shadow.zig");
const sky = @import("3d/sky.zig");
const upscaling = @import("3d/upscaler.zig");
const environment = @import("3d/environment.zig");
const font = @import("text/fonts.zig");
const images = @import("3d/images.zig");
const level = @import("world/level.zig");
const shaders = @import("shaders.zig");
const picture = @import("2d/picture.zig");
const translate = @import("translate.zig");
const ui = @import("ui.zig");
const camera_control = @import("world/camera.zig");
const console = @import("debug/console.zig");
const debug_overlay = @import("debug/overlay.zig");
const debug_machine = @import("debug/machine.zig");
const debug_page = @import("debug/page.zig");
const journal = @import("journal.zig");
const link = @import("link.zig");
const frame_log = @import("debug/frame_log.zig");
const world = @import("world/state.zig");
const surface2d = @import("2d/surface.zig");

pub const Engine = engine.Engine;
pub const EngineOptions = engine.Options;
pub const Look = look_module.Look;
pub const ApplicationRows = @import("3d/rows.zig").ApplicationRows;
pub const BoxOcclusion = @import("lenore-gpu").uniforms.BoxOcclusion;
pub const OccluderBox = @import("lenore-gpu").uniforms.OccluderBox;
pub const CloudTextures = sky.CloudTextures;
pub const HighCloudTexture = sky.HighCloudTexture;
pub const Upscaler = upscaling.Upscaler;
pub const FsrLook = upscaling.FsrLook;
pub const FsrTuning = upscaling.FsrTuning;
pub const fsr_available = upscaling.fsr_available;
pub const IndirectSource = indirect.Source;
pub const ProbeRay = @import("lenore-gpu").probes.ProbeRay;
pub const ProbeCoefficients = @import("lenore-gpu").probes.ProbeCoefficients;
pub const IndirectSettings = indirect.Settings;
pub const Hooks = engine.Hooks;

// The two common cameras as components, and the blocks a custom controller
// builds on.
pub const FlyCamera = camera_control.FlyCamera;
pub const OrbitCamera = camera_control.OrbitCamera;
pub const MouseLook = camera_control.MouseLook;
pub const MoveKeys = camera_control.MoveKeys;
pub const FrameLog = frame_log.FrameLog;
pub const Sun = shadow.Sun;
pub const FramePhases = time.FramePhases;
pub const ShadowBakeRequest = shadow.ShadowBakeRequest;
pub const scaledExtent = engine.scaledExtent;
pub const PixelArt = engine.PixelArt;
pub const PixelGrid = engine.PixelGrid;
pub const pixelGrid = engine.pixelGrid;
pub const pixel_margin = engine.pixel_margin;

pub const FrameClock = time.FrameClock;
pub const FixedTick = time.FixedTick;
pub const FrameTime = time.FrameTime;
pub const FpsCounter = time.FpsCounter;
pub const PhaseTimer = time.PhaseTimer;
pub const Phase = time.Phase;
pub const FrameMetrics = time.FrameMetrics;
pub const max_frame_delta_ns = time.max_frame_delta_ns;
pub const shaderClockPeriodNs = time.shader_clock_period_ns;
pub const seconds = time.seconds;

pub const RecordPlan = translate.RecordPlan;
pub const BatchError = translate.BatchError;
pub const VertexSourceError = translate.VertexSourceError;
pub const recordBatches = translate.recordBatches;
pub const reduceCube = environment.reduceCube;
pub const lambertianExtent = environment.lambertian_extent;
pub const jointBase = translate.jointBase;
pub const fillVertexSources = translate.fillVertexSources;
pub const sceneLight = translate.sceneLight;
pub const packLight = translate.packLight;
pub const packDocumentLights = translate.packDocumentLights;
pub const UiEvents = translate.UiEvents;
pub const uiScale = translate.uiScale;

pub const Picture = picture.Picture;
pub const PicturePixel = picture.Pixel;
pub const PictureLimits = picture.Limits;
pub const decodePicture = picture.decode;
pub const decodePictureFile = picture.decodeFile;
pub const premultiply = picture.premultiply;
pub const premultiplyChannel = picture.scaled;
pub const PictureSize = picture.Size;
pub const resizePicture = picture.resize;
pub const resizePictureScratchLen = picture.resizeScratchLen;
pub const containedPictureSize = picture.contained;

pub const Device2D = surface2d.Device;
pub const Device2DOptions = surface2d.DeviceOptions;
pub const Surface2D = surface2d.Surface;
pub const Surface2DOptions = surface2d.SurfaceOptions;
pub const Surface2DTape = @import("lenore-gpu").overlay_glow.Tape;
pub const DynamicSource = surface2d.DynamicSource;
pub const DynamicRows = surface2d.Rows;
pub const DynamicImage = surface2d.DynamicImage;
pub const DynamicSpec = surface2d.DynamicSpec;
pub const DynamicImages = surface2d.DynamicImages;
pub const ImageId = surface2d.ImageId;
pub const max_dynamic_images = surface2d.max_dynamic_images;

pub const UiHost = ui.Host;
pub const WidgetCapacity = ui.Capacity;

// Debug tools an application drives from its own UI hooks.
pub const Console = console.Console;
pub const DebugOverlay = debug_overlay.DebugOverlay;
pub const DebugLines = debug_overlay.Lines;
pub const DebugOverlaySide = debug_overlay.Side;
pub const FrameGraph = debug_overlay.FrameGraph;
pub const debug_graph_frames = debug_overlay.graph_frames;
pub const DebugPage = debug_page.Page;
pub const DebugSection = debug_page.Section;
pub const DebugLine = debug_page.Line;
pub const DebugPlace = debug_page.Place;
pub const debug_colours = debug_page.colours;
pub const debug_font_points = debug_page.font_points;
pub const openDebugFont = debug_page.openFont;
pub const DebugMachine = debug_machine.Machine;
pub const decodeApiVersion = debug_machine.decodeApi;
pub const decodeDriverVersion = debug_machine.decodeDriver;

// A host and a client in one process, and the record that replays a run.
pub const Pipe = link.Pipe;
pub const Link = link.Link;
pub const Journal = journal.Journal;
pub const JournalEntry = journal.Entry;
pub const JournalRun = journal.Run;
pub const JournalParseError = journal.ParseError;
pub const JournalWriteError = journal.WriteError;

pub const Fonts = font.Fonts;
pub const FontCapacity = font.Capacity;
pub const FontError = font.Error;
pub const FontId = font.FontId;
pub const FontRendering = font.Rendering;
pub const fontAdvance = font.advance;
pub const fontAtlasChannels = font.atlas_channels;
pub const fontPixelsFor = font.pixelsFor;

pub const World = world.World;
pub const WorldError = world.WorldError;
pub const FrameState = world.FrameState;
pub const DrawPlan = world.DrawPlan;
pub const Skin = world.Skin;
pub const instanceMatrix = world.instanceMatrix;
pub const placePoint = world.placePoint;
pub const skinForIndex = world.skinForIndex;
pub const WorldOptions = world.World.Options;
pub const PropSource = world.PropSource;
pub const PropShadow = world.PropShadow;
pub const checkProp = world.checkProp;
pub const WorldStreamed = world.World.Streamed;
pub const StreamedDraw = world.StreamedDraw;
pub const StreamedError = world.StreamedError;
pub const StreamedRegion = world.StreamedRegion;

pub const DecodedImage = images.DecodedImage;
pub const ImageLoader = images.ImageLoader;
pub const ImageError = images.ImageError;
pub const ImageRecord = images.ImageRecord;
pub const ImageReport = images.Report;
pub const decodedByteSize = images.decodedByteSize;
pub const decode_window_bytes = images.decode_window_bytes;
pub const windowWouldExceed = images.windowWouldExceed;

pub const loadEnvironment = environment.load;
pub const LoadedEnvironment = environment.Loaded;
pub const EnvironmentError = environment.EnvironmentError;
pub const LutChannels = environment.LutChannels;
pub const lutChannels = environment.lutChannels;
pub const environment_keys = environment.environment_keys;
pub const max_environment_bytes = environment.max_environment_bytes;

// The shading the engine ships. `Shaders` is the whole table for the checks
// that walk it; the named values are what a pass is built from.
pub const Shaders = shaders;
pub const sceneShader = shaders.scene;
pub const skyShader = shaders.sky;
pub const postShader = shaders.post;
pub const bloomShader = shaders.bloom;
pub const shadowShader = shaders.shadow;
pub const morphShader = shaders.morph;
pub const rendererShaders = shaders.renderer;

pub const Level = level.Level;
pub const LevelDeps = level.Deps;
pub const LevelOptions = level.Options;
pub const LevelProp = level.Prop;
pub const LevelError = level.LevelError;
pub const LevelTimings = level.Timings;
pub const decoded_slots = images.decoded_slots;
pub const imageIndex = images.imageIndex;

pub const ProbeInspection = @import("lenore-gpu").probe_light.ProbeInspection;

pub const StarMap = sky.StarMap;

// Device lifetime and clip playback composed by the engine.
pub const Audio = @import("audio.zig").Audio;
pub const AudioOptions = @import("audio.zig").Options;
pub const AudioError = @import("audio.zig").Error;

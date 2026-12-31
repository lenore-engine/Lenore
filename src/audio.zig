const std = @import("std");
const platform = @import("lenore-platform");
const mixer = @import("lenore-audio").mixer;

pub const Options = struct {
    name: [:0]const u8 = "lenore-audio",
    channels: []const platform.AudioChannel = &.{ .front_left, .front_right },
    quantum: u32 = 256,
    mixer: mixer.Config = .{},
};
pub const Error = mixer.Error || platform.AudioError;

// Open in final storage. The device retains &renderer and both mixer endpoints
// retain &shared until close. Main-thread methods require caller serialization.
pub const Audio = struct {
    output: platform.AudioOutput,
    shared: mixer.Shared,
    control: mixer.Control,
    renderer: mixer.Renderer,

    pub fn open(self: *Audio, allocator: std.mem.Allocator, options: Options) Error!void {
        if (options.channels.len != options.mixer.output_channels) return error.InvalidConfig;
        self.shared = try mixer.Shared.init(allocator, options.mixer);
        errdefer self.shared.deinit();
        self.control = .{ .shared = &self.shared };
        self.renderer = .{ .shared = &self.shared };
        try self.output.open(.{
            .name = options.name,
            .format = .{ .rate = options.mixer.sample_rate, .channels = options.channels },
            .quantum = options.quantum,
            .render = render,
            .context = &self.renderer,
        });
    }

    fn render(context: ?*anyopaque, planes: []const []f32, frames: u32, _: ?platform.AudioTiming) void {
        // open always supplies this non-null, aligned Renderer pointer. Output
        // joins the callback thread before close releases the mixer's storage.
        const renderer: *mixer.Renderer = @ptrCast(@alignCast(context.?));
        renderer.render(planes, frames);
    }

    pub fn close(self: *Audio) void {
        self.output.close();
        self.shared.deinit();
        self.* = undefined;
    }

    // DECIDE: should the engine automatically pause after a full idle block
    // with no queued commands? Measure wake latency and idle energy first.
    // Caller drives this policy and must reactivate before awaiting commands.
    pub fn setActive(self: *Audio, active: bool) platform.AudioActiveError!void {
        try self.output.setActive(active);
    }

    pub fn addClip(self: *Audio, clip: mixer.Clip) mixer.Error!mixer.ClipId {
        return self.control.addClip(clip);
    }
    pub fn releaseClip(self: *Audio, id: mixer.ClipId) mixer.Error!void {
        try self.control.releaseClip(id);
    }
    pub fn addSource(self: *Audio, source: mixer.Source, gain: f32, pan: f32) mixer.Error!mixer.SourceId {
        return self.control.addSource(source, gain, pan);
    }
    pub fn setSourceGain(self: *Audio, id: mixer.SourceId, gain: f32, pan: f32) mixer.Error!void {
        try self.control.setSourceGain(id, gain, pan);
    }
    pub fn releaseSource(self: *Audio, id: mixer.SourceId) mixer.Error!void {
        try self.control.releaseSource(id);
    }
    pub fn sourceReleased(self: *Audio, id: mixer.SourceId) bool {
        return self.control.sourceReleased(id);
    }
    pub fn play(self: *Audio, id: mixer.ClipId, options: mixer.PlayOptions) mixer.Error!mixer.VoiceId {
        return self.control.play(id, options);
    }
    pub fn noteOn(self: *Audio, instrument: mixer.Instrument, frequency_hz: f64, velocity: u7, pan: f32, start_at: u64, release_at: ?u64) mixer.Error!mixer.VoiceId {
        return self.control.noteOn(instrument, frequency_hz, velocity, pan, start_at, release_at);
    }
    pub fn beginNotes(self: *Audio, count: usize) mixer.Error!void {
        try self.control.beginNotes(count);
    }
    pub fn endNotes(self: *Audio, at: u64, cancel: bool) mixer.Error!void {
        try self.control.endNotes(at, cancel);
    }
    pub fn sampleOn(self: *Audio, source: mixer.Sample, envelope: mixer.synth.Envelope, gain: f32, frequency_hz: f64, velocity: u7, pan: f32, start_at: u64, release_at: ?u64) mixer.Error!mixer.VoiceId {
        return self.control.sampleOn(source, envelope, gain, frequency_hz, velocity, pan, start_at, release_at);
    }
    pub fn noteOff(self: *Audio, id: mixer.VoiceId, at: ?u64) mixer.Error!void {
        try self.control.noteOff(id, at);
    }
    pub fn stopAll(self: *Audio) mixer.Error!void {
        try self.control.stopAll();
    }
    pub fn renderedFrames(self: *const Audio) u64 {
        return self.control.renderedFrames();
    }
    pub fn lateCount(self: *const Audio) u64 {
        return self.control.lateCount();
    }
    pub fn sampleRate(self: *const Audio) u32 {
        return self.control.sampleRate();
    }
    pub fn stop(self: *Audio, id: mixer.VoiceId) mixer.Error!void {
        try self.control.stop(id);
    }
    pub fn setGain(self: *Audio, id: mixer.VoiceId, gain: f32, pan: f32) mixer.Error!void {
        try self.control.setGain(id, gain, pan);
    }
    pub fn setMasterGain(self: *Audio, gain: f32) mixer.Error!void {
        try self.control.setMasterGain(gain);
    }
    pub fn pollEvents(self: *Audio, buffer: []mixer.Event) []mixer.Event {
        return self.control.pollEvents(buffer);
    }
};

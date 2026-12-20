const std = @import("std");
const gpu = @import("lenore-gpu");

// The shading the engine ships, and the only place that embeds any SPIR-V.
//
// One binary per Slang source in `assets/shaders/`, carrying every entry point
// that file declares. A stage is selected by entry point name at pipeline
// creation, which is why the names are here beside the words rather than
// spelled at each call site.
//
// This is the engine's answer to what a picture looks like, not `lenore-gpu`'s.
// That module states the shape each pass needs, creates modules from words it
// is handed and indexes the entry points it is given; which BRDF, which
// background and which tone operator those words compute is decided here. An
// application wanting its own shading fills the same structures and never
// touches this file.

// The main pass: one instanced mesh, transformed, lit and textured.
//
// The eight vertex entry points are the product of the three optional streams a
// shader path exists for, the skin, the second UV set and the vertex colour,
// listed in the order `gpu.renderer.sceneVariantIndex` computes: skinning is the most
// significant axis and the colour the least.
//
// Six fragment entry points, on the colour axis and whether the pass shades,
// writes opaque motion or writes motion with MASK coverage. A fragment stage's input is the vertex stage's
// output, so the variants that carry COLOR_0 need the one that declares it.
pub const scene: gpu.renderer.SceneShader = .{
    .spirv = gpu.spirvWords(@embedFile("scene")),
    .vertex_entry = .{
        "vertexMain",
        "colourVertexMain",
        "uv1VertexMain",
        "uv1ColourVertexMain",
        "skinnedVertexMain",
        "skinnedColourVertexMain",
        "skinnedUv1VertexMain",
        "skinnedUv1ColourVertexMain",
    },
    .fragment_entry = "fragmentMain",
    .colour_fragment_entry = "colourFragmentMain",
    .motion_fragment_entry = "motionFragmentMain",
    .colour_motion_fragment_entry = "colourMotionFragmentMain",
    .mask_fragment_entry = "maskFragmentMain",
    .colour_mask_fragment_entry = "colourMaskFragmentMain",
};

// The background: one screen-covering triangle sampling the environment cube
// along the view ray, with the ambient and a disc for each directional light
// on top. It reads the camera, the lights and the cube and declares nothing
// else, which is what lets it be created against the pipeline layout the scene
// draws through.
pub const sky: gpu.sky.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("sky")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "fragmentMain",
};

// The post pass: a screen-covering triangle that samples the HDR target and
// tone maps it. The second fragment stage composites the bloom chain's finest
// level before the operator; the first never names that binding, which is what
// a recording with no chain behind it is drawn with.
pub const post: gpu.post.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("fullscreen")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "fragmentMain",
    .bloom_fragment_entry = "bloomFragmentMain",
};

const motion_debug = gpu.spirvWords(@embedFile("motion_debug"));

// The bloom chain over a two-dimensional application's picture: the post
// pass's words and vertex stage, with a fragment stage that adds the chain to
// display colour and keeps the picture's coverage.
pub const overlay_glow: gpu.overlay_glow.Shader = .{
    .spirv = post.spirv,
    .vertex_entry = post.vertex_entry,
    .fragment_entry = "overlayFragmentMain",
};

// The bloom chain: one covering triangle per level, reducing the HDR target
// down the chain and adding it back up. Both directions read the level below
// through one binding and write one level, so the whole difference between them
// is the fragment stage.
pub const bloom: gpu.bloom.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("bloom")),
    .vertex_entry = "vertexMain",
    .downsample_entry = "downsampleMain",
    .upsample_entry = "upsampleMain",
};

// The sun shadow bake: casters drawn depth-only through the fit's matrix. The
// fragment entry point is the masked variant's alone, and an opaque caster is
// drawn with no fragment stage at all.
pub const shadow: gpu.shadow.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("shadow")),
    .vertex_entry = "vertexMain",
    .skinned_vertex_entry = "skinnedVertexMain",
    .masked_fragment_entry = "fragmentMain",
    .bounds_spirv = gpu.spirvWords(@embedFile("shadow_bounds")),
    .bounds_vertex_entry = "vertexMain",
    .depth_bounds_fragment_entry = "depthBoundsMain",
    .bounds_fragment_entry = "boundsMain",
};

// Screen-space sun visibility, from the prepass depth through Bend's rays.
pub const screen_shadow: gpu.screen_shadow.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("screen_shadow")),
    .compute_entry = "computeMain",
};

// Screen-space ambient occlusion: a chain of distances from the stored camera
// depth, an estimate from the chain and a blur along each axis, every draw one
// covering triangle against one set layout and one push block.
pub const ao: gpu.ao.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("ao")),
    .vertex_entry = "vertexMain",
    .distance_entry = "distanceMain",
    .downsample_entry = "downsampleMain",
    .occlusion_entry = "occlusionMain",
    .blur_entry = "blurMain",
};

// The probe field's light at half resolution: one covering triangle per frame,
// each texel looking the field up at the surface the prepass stored there.
pub const probe_light: gpu.probe_light.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("probe_light")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "probeLightMain",
    .inspect_entry = "probeInspectMain",
};

// The low cloud layer: a march at one pixel of each 4x4 block a frame, then a
// resolve carrying the last frame's result to every pixel, before the main
// pass; the background reads what the resolve wrote.
pub const clouds: gpu.clouds.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("cloud_march")),
    .vertex_entry = "vertexMain",
    .march_entry = "marchMain",
    .resolve_entry = "resolveMain",
    .shadow_spirv = gpu.spirvWords(@embedFile("cloud_shadow")),
    .shadow_vertex_entry = "vertexMain",
    .shadow_entry = "fragmentMain",
};

// The probe field's update, one workgroup per probe tracing its rays with
// inline ray queries, and the blend of two keys into the field the scene reads.
// Compute only; built when the device enabled ray queries.
pub const probes: gpu.probes.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("probes")),
    .update_entry = "updateMain",
    .blend_entry = "blendMain",
    .rays_entry = "probeRaysMain",
};

// The overlay: a two-dimensional draw list composited onto the presentable
// image after the tone operator. One pipeline, because the fragment stage
// multiplies the vertex colour by the sampled texel whatever the image holds.
pub const ui: gpu.ui.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("ui")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "fragmentMain",
};

// The morph prepass: shape targets resolved into a vertex buffer the main pass
// draws in place of the mesh's own. Compute only, and it shares no binding with
// any pass above.
pub const morph: gpu.morph.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("morph")),
    .compute_entry = "morphMain",
};

// The physical sky, marched into the environment cube when the sun moves.
// Compute only, with a descriptor set of its own; the engine hands it to the
// renderer when asked for, as it does the meter.
pub const atmosphere: gpu.atmosphere.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("atmosphere")),
    .compute_entry = "atmosphereMain",
};

// The photocell: the frame's own light, reduced to a coarse grid an application
// can set an exposure from. Compute only, and it shares no binding with any pass
// above.
pub const meter: gpu.meter.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("meter")),
    .compute_entry = "meterMain",
};

// The temporal resolve: this frame's jittered picture and the history of the
// frames before it, gathered at the output resolution. Optional like the meter,
// and added by the engine when it is asked for.
pub const temporal: gpu.temporal.Shader = .{
    .spirv = gpu.spirvWords(@embedFile("temporal")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "fragmentMain",
};

// The ones the renderer builds pipelines from, in the one value its `init`
// takes. The prepass is not among them: the engine owns that pass directly and
// hands it `morph` above.
//
// The meter is absent for a different reason. It is the renderer's pass and it
// is optional there, so whether a run measures its own frames is a decision
// taken where the engine is configured rather than by which words exist. The
// engine adds `meter` above to its copy of this when it is asked for.
// The engine adds `clouds` above when it is asked for, as it does `meter`.
pub const renderer: gpu.renderer.Shaders = .{
    .scene = scene,
    .sky = sky,
    .post = post,
    .bloom = bloom,
    .motion_debug_spirv = motion_debug,
    .shadow = shadow,
    .ao = ao,
    .screen_shadow = screen_shadow,
    .probe_light = probe_light,
};

// Below: a uniform view of the table for the checks that walk it rather than
// name one module. Nothing on a frame path reads any of it.

// The tag names are the strings Slang's reflection reports for a stage, so a
// check can hold one against the other with `@tagName` and no second table.
pub const Stage = enum { vertex, fragment, compute };

pub const Declared = struct {
    name: [*:0]const u8,
    stage: Stage,
};

// One shader file's output: its words, the compiler's account of them, and
// every entry point this table names in it.
//
// The reflection travels with the words rather than in a list beside them. Two
// lists is a state where a module has no reflection or a reflection has no
// module, and the check that caught it is a check this cannot need.
pub const Module = struct {
    name: []const u8,
    spirv: []const u32,
    // The compiler's own account of the layout it produced, emitted beside the
    // words by the same invocation. It is here so a test can hold the
    // hand-written mirrors in `lenore-gpu` against it, which is the only thing
    // that keeps the two from drifting. Nothing is generated from it.
    reflection: []const u8,
    entry_points: []const Declared,
};

// Every module above, with the entry points read out of the values themselves
// rather than spelled a second time. A name written twice is a name that can
// disagree with itself, and the check walking this list is what would then pass
// while a pipeline could not be created.
pub const all = [_]Module{
    .{
        .name = "scene",
        .spirv = scene.spirv,
        .reflection = @embedFile("scene_reflection"),
        .entry_points = &.{
            .{ .name = scene.vertex_entry[0], .stage = .vertex },
            .{ .name = scene.vertex_entry[1], .stage = .vertex },
            .{ .name = scene.vertex_entry[2], .stage = .vertex },
            .{ .name = scene.vertex_entry[3], .stage = .vertex },
            .{ .name = scene.vertex_entry[4], .stage = .vertex },
            .{ .name = scene.vertex_entry[5], .stage = .vertex },
            .{ .name = scene.vertex_entry[6], .stage = .vertex },
            .{ .name = scene.vertex_entry[7], .stage = .vertex },
            .{ .name = scene.fragment_entry, .stage = .fragment },
            .{ .name = scene.colour_fragment_entry, .stage = .fragment },
            .{ .name = scene.motion_fragment_entry, .stage = .fragment },
            .{ .name = scene.colour_motion_fragment_entry, .stage = .fragment },
            .{ .name = scene.mask_fragment_entry, .stage = .fragment },
            .{ .name = scene.colour_mask_fragment_entry, .stage = .fragment },
        },
    },
    .{
        .name = "sky",
        .spirv = sky.spirv,
        .reflection = @embedFile("sky_reflection"),
        .entry_points = &.{
            .{ .name = sky.vertex_entry, .stage = .vertex },
            .{ .name = sky.fragment_entry, .stage = .fragment },
        },
    },
    .{
        .name = "fullscreen",
        .spirv = post.spirv,
        .reflection = @embedFile("fullscreen_reflection"),
        .entry_points = &.{
            .{ .name = post.vertex_entry, .stage = .vertex },
            .{ .name = post.fragment_entry, .stage = .fragment },
            .{ .name = post.bloom_fragment_entry, .stage = .fragment },
            .{ .name = overlay_glow.fragment_entry, .stage = .fragment },
        },
    },
    .{
        .name = "motion_debug",
        .spirv = motion_debug,
        .reflection = @embedFile("motion_debug_reflection"),
        .entry_points = &.{
            .{ .name = "vertexMain", .stage = .vertex },
            .{ .name = "fragmentMain", .stage = .fragment },
        },
    },
    .{
        .name = "bloom",
        .spirv = bloom.spirv,
        .reflection = @embedFile("bloom_reflection"),
        .entry_points = &.{
            .{ .name = bloom.vertex_entry, .stage = .vertex },
            .{ .name = bloom.downsample_entry, .stage = .fragment },
            .{ .name = bloom.upsample_entry, .stage = .fragment },
        },
    },
    .{
        .name = "shadow",
        .spirv = shadow.spirv,
        .reflection = @embedFile("shadow_reflection"),
        .entry_points = &.{
            .{ .name = shadow.vertex_entry, .stage = .vertex },
            .{ .name = shadow.skinned_vertex_entry, .stage = .vertex },
            .{ .name = shadow.masked_fragment_entry, .stage = .fragment },
        },
    },
    .{
        .name = "shadow_bounds",
        .spirv = shadow.bounds_spirv,
        .reflection = @embedFile("shadow_bounds_reflection"),
        .entry_points = &.{
            .{ .name = shadow.bounds_vertex_entry, .stage = .vertex },
            .{ .name = shadow.depth_bounds_fragment_entry, .stage = .fragment },
            .{ .name = shadow.bounds_fragment_entry, .stage = .fragment },
        },
    },
    .{
        .name = "screen_shadow",
        .spirv = screen_shadow.spirv,
        .reflection = @embedFile("screen_shadow_reflection"),
        .entry_points = &.{.{ .name = screen_shadow.compute_entry, .stage = .compute }},
    },
    .{
        .name = "ao",
        .spirv = ao.spirv,
        .reflection = @embedFile("ao_reflection"),
        .entry_points = &.{
            .{ .name = ao.vertex_entry, .stage = .vertex },
            .{ .name = ao.distance_entry, .stage = .fragment },
            .{ .name = ao.downsample_entry, .stage = .fragment },
            .{ .name = ao.occlusion_entry, .stage = .fragment },
            .{ .name = ao.blur_entry, .stage = .fragment },
        },
    },
    .{
        .name = "probe_light",
        .spirv = probe_light.spirv,
        .reflection = @embedFile("probe_light_reflection"),
        .entry_points = &.{
            .{ .name = probe_light.vertex_entry, .stage = .vertex },
            .{ .name = probe_light.fragment_entry, .stage = .fragment },
            .{ .name = probe_light.inspect_entry, .stage = .compute },
        },
    },
    .{
        .name = "cloud_shadow",
        .spirv = clouds.shadow_spirv,
        .reflection = @embedFile("cloud_shadow_reflection"),
        .entry_points = &.{
            .{ .name = clouds.shadow_vertex_entry, .stage = .vertex },
            .{ .name = clouds.shadow_entry, .stage = .fragment },
        },
    },
    .{
        .name = "cloud_march",
        .spirv = clouds.spirv,
        .reflection = @embedFile("cloud_march_reflection"),
        .entry_points = &.{
            .{ .name = clouds.vertex_entry, .stage = .vertex },
            .{ .name = clouds.march_entry, .stage = .fragment },
            .{ .name = clouds.resolve_entry, .stage = .fragment },
        },
    },
    .{
        .name = "probes",
        .spirv = probes.spirv,
        .reflection = @embedFile("probes_reflection"),
        .entry_points = &.{
            .{ .name = probes.update_entry, .stage = .compute },
            .{ .name = probes.blend_entry, .stage = .compute },
            .{ .name = probes.rays_entry, .stage = .compute },
        },
    },
    .{
        .name = "ui",
        .spirv = ui.spirv,
        .reflection = @embedFile("ui_reflection"),
        .entry_points = &.{
            .{ .name = ui.vertex_entry, .stage = .vertex },
            .{ .name = ui.fragment_entry, .stage = .fragment },
        },
    },
    .{
        .name = "morph",
        .spirv = morph.spirv,
        .reflection = @embedFile("morph_reflection"),
        .entry_points = &.{
            .{ .name = morph.compute_entry, .stage = .compute },
        },
    },
    .{
        .name = "temporal",
        .spirv = temporal.spirv,
        .reflection = @embedFile("temporal_reflection"),
        .entry_points = &.{
            .{ .name = temporal.vertex_entry, .stage = .vertex },
            .{ .name = temporal.fragment_entry, .stage = .fragment },
        },
    },
    .{
        .name = "meter",
        .spirv = meter.spirv,
        .reflection = @embedFile("meter_reflection"),
        .entry_points = &.{
            .{ .name = meter.compute_entry, .stage = .compute },
        },
    },
    .{
        .name = "atmosphere",
        .spirv = atmosphere.spirv,
        .reflection = @embedFile("atmosphere_reflection"),
        .entry_points = &.{
            .{ .name = atmosphere.compute_entry, .stage = .compute },
        },
    },
};

comptime {
    // Every module carries words. An empty one names the shader it came from
    // here, where a zero-length module handed to pipeline creation names only a
    // handle.
    for (all) |module| std.debug.assert(module.spirv.len > 0);
}

pub const frame3d_sky: gpu.frame3d.SkyShader = .{
    .spirv = gpu.spirvWords(@embedFile("frame3d_sky")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "fragmentMain",
};

pub const frame3d_fog: gpu.frame3d.FogShader = .{
    .spirv = gpu.spirvWords(@embedFile("frame3d_fog")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "fragmentMain",
};

pub const frame3d_output: gpu.frame3d.OutputShader = .{
    .spirv = gpu.spirvWords(@embedFile("frame3d_output")),
    .vertex_entry = "vertexMain",
    .fragment_entry = "fragmentMain",
    .resolve_entry = "resolveMain",
};

pub const frame3d_opaque: gpu.frame3d.OpaqueShader = .{
    .spirv = gpu.spirvWords(@embedFile("frame3d_opaque")),
    .vertex_entry = .{
        "vertexMain",
        "colourVertexMain",
        "uv1VertexMain",
        "uv1ColourVertexMain",
        "skinnedVertexMain",
        "skinnedColourVertexMain",
        "skinnedUv1VertexMain",
        "skinnedUv1ColourVertexMain",
    },
    .fragment_entry = "fragmentMain",
    .mask_fragment_entry = "maskFragmentMain",
};

pub const frame3d_shadow: gpu.frame3d.ShadowShader = .{
    .spirv = gpu.spirvWords(@embedFile("frame3d_shadow")),
    .vertex_entry = .{ "vertexMain", "uv1VertexMain", "skinnedVertexMain", "skinnedUv1VertexMain" },
    .mask_fragment_entry = "maskFragmentMain",
};

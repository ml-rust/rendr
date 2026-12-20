//! Optional `wgpu` GPU compositor backend and WGSL layer shader.

use std::borrow::Cow;

use crate::cpu::CompositeStats;
use crate::dtype::{ColorRgba, LayerRoute};
use crate::error::RendrError;
use crate::layer::LayerTree;
use crate::tiles::{DEFAULT_TILE_SIZE, TileGrid};

/// WGSL shader for GPU-accelerated rounded-rect, gradient, RGBA texture, and YUV 4:2:0 layers.
pub const RENDR_LAYER_WGSL: &str = r#"
struct LayerUniforms {
    bounds: vec4<f32>,          // x, y, width, height in pixels
    viewport: vec4<f32>,        // surface width, height, corner_radius, border_width
    fill_color: vec4<f32>,      // linear RGBA fill or gradient stop 0
    border_color: vec4<f32>,    // linear RGBA border or gradient stop 1
    gradient_params: vec4<f32>, // start.xy, end.xy (or center.xy, radius, unused)
    flags: vec4<u32>,           // mode (0=solid,1=box,2=linear,3=radial,4=rgba,5=yuv), bt601, 0, 0
};

@group(0) @binding(0) var<uniform> u_layer: LayerUniforms;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex_y_or_rgba: texture_2d<f32>;
@group(0) @binding(3) var u_tex_u: texture_2d<f32>;
@group(0) @binding(4) var u_tex_v: texture_2d<f32>;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let uv = corners[vid];
    let local_px = u_layer.bounds.xy + uv * u_layer.bounds.zw;
    let ndc = vec2<f32>(
        (local_px.x / max(u_layer.viewport.x, 1.0)) * 2.0 - 1.0,
        1.0 - (local_px.y / max(u_layer.viewport.y, 1.0)) * 2.0,
    );
    var out: VertexOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_px = local_px;
    out.uv = uv;
    return out;
}

fn sdf_rounded_rect(p: vec2<f32>, bounds: vec4<f32>, radius: f32) -> f32 {
    let half_size = 0.5 * bounds.zw;
    let r = clamp(radius, 0.0, min(half_size.x, half_size.y));
    let center = bounds.xy + half_size;
    let q = abs(p - center) - (half_size - vec2<f32>(r, r));
    return length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn srgb_to_linear_vec3(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = clamped / 12.92;
    let hi = pow((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, clamped <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let sd = sdf_rounded_rect(in.local_px, u_layer.bounds, u_layer.viewport.z);
    let cov = clamp(0.5 - sd, 0.0, 1.0);
    if cov <= 0.0 {
        discard;
    }

    let mode = u_layer.flags.x;
    var color = u_layer.fill_color;

    if mode == 1u {
        let bw = u_layer.viewport.w;
        if bw > 0.0 && u_layer.border_color.a > 0.0 {
            let inner_t = clamp(0.5 - (sd + bw), 0.0, 1.0);
            color = mix(u_layer.border_color, u_layer.fill_color, inner_t);
        }
    } else if mode == 2u {
        let start = u_layer.gradient_params.xy;
        let end = u_layer.gradient_params.zw;
        let dir = end - start;
        let len_sq = max(dot(dir, dir), 1e-6);
        let t = clamp(dot(in.local_px - start, dir) / len_sq, 0.0, 1.0);
        color = mix(u_layer.fill_color, u_layer.border_color, t);
    } else if mode == 3u {
        let center = u_layer.gradient_params.xy;
        let radius = max(u_layer.gradient_params.z, 1e-6);
        let t = clamp(length(in.local_px - center) / radius, 0.0, 1.0);
        color = mix(u_layer.fill_color, u_layer.border_color, t);
    } else if mode == 4u {
        color = textureSample(u_tex_y_or_rgba, u_sampler, in.uv);
    } else if mode == 5u {
        let y_s = textureSample(u_tex_y_or_rgba, u_sampler, in.uv).r;
        let cb = textureSample(u_tex_u, u_sampler, in.uv).r - 0.5;
        let cr = textureSample(u_tex_v, u_sampler, in.uv).r - 0.5;
        var rgb_srgb: vec3<f32>;
        if u_layer.flags.y != 0u {
            rgb_srgb = vec3<f32>(
                y_s + 1.402 * cr,
                y_s - 0.344136 * cb - 0.714136 * cr,
                y_s + 1.772 * cb,
            );
        } else {
            rgb_srgb = vec3<f32>(
                y_s + 1.5748 * cr,
                y_s - 0.187324 * cb - 0.468124 * cr,
                y_s + 1.8556 * cb,
            );
        }
        color = vec4<f32>(srgb_to_linear_vec3(rgb_srgb), 1.0);
    }

    return vec4<f32>(color.rgb, color.a * cov);
}
"#;

/// Configuration for the optional [`WgpuCompositor`] backend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WgpuCompositorConfig {
    /// Square tile edge length in pixels for incremental damage tracking.
    pub tile_size: u32,
    /// Clear color applied to dirty target regions.
    pub clear_color: ColorRgba,
    /// Render target texture format.
    pub target_format: wgpu::TextureFormat,
}

impl Default for WgpuCompositorConfig {
    fn default() -> Self {
        Self {
            tile_size: DEFAULT_TILE_SIZE,
            clear_color: ColorRgba::TRANSPARENT,
            target_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        }
    }
}

/// GPU-accelerated retained-layer compositor backed by `wgpu`.
#[derive(Debug)]
pub struct WgpuCompositor {
    config: WgpuCompositorConfig,
    shader: wgpu::ShaderModule,
    pipeline: wgpu::RenderPipeline,
}

impl WgpuCompositor {
    /// Creates a new `wgpu` compositor, compiling and validating [`RENDR_LAYER_WGSL`].
    pub fn new(device: &wgpu::Device, config: WgpuCompositorConfig) -> Result<Self, RendrError> {
        if config.tile_size == 0 {
            return Err(RendrError::InvalidTileSize {
                tile_size: config.tile_size,
            });
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rendr-layer-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(RENDR_LAYER_WGSL)),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rendr-layer-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_entry(2),
                texture_entry(3),
                texture_entry(4),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rendr-layer-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rendr-layer-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            config,
            shader,
            pipeline,
        })
    }

    /// Execution route reported by this backend ([`LayerRoute::Device`]).
    #[must_use]
    pub const fn route(&self) -> LayerRoute {
        LayerRoute::Device
    }

    /// Returns the compiled WGSL shader module.
    #[must_use]
    pub const fn shader(&self) -> &wgpu::ShaderModule {
        &self.shader
    }

    /// Returns the compiled render pipeline.
    #[must_use]
    pub const fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }

    /// Returns the active compositor configuration.
    #[must_use]
    pub const fn config(&self) -> WgpuCompositorConfig {
        self.config
    }

    /// Computes incremental tile damage statistics for the next GPU frame and clears damage.
    pub fn plan_frame(
        &self,
        tree: &mut LayerTree,
        width: u32,
        height: u32,
    ) -> Result<CompositeStats, RendrError> {
        let grid = TileGrid::new(width, height, self.config.tile_size)?;
        let total_tiles = grid.total_tiles();
        if tree.is_idle() {
            return Ok(CompositeStats {
                dirty_tiles: 0,
                total_tiles,
                layers_drawn: 0,
                route: LayerRoute::Device,
            });
        }
        let dirty_rects = tree.take_damage();
        let dirty_tiles = grid.dirty_tiles(&dirty_rects);
        let resolved = tree.ordered_layers();
        let mut layers_drawn = 0usize;
        for coord in &dirty_tiles {
            let tile_rect = grid.tile_rect(*coord);
            for layer in &resolved {
                if layer.world_paint_bounds.intersects(tile_rect) {
                    layers_drawn += 1;
                }
            }
        }
        Ok(CompositeStats {
            dirty_tiles: dirty_tiles.len(),
            total_tiles,
            layers_drawn,
            route: LayerRoute::Device,
        })
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

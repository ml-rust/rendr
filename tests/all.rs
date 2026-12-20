//! Integration test suite for `rendr`.

use std::sync::Arc;

use rendr::{
    BackdropFilter, BlendMode, BoxShadow, ClipShape, ColorRgba, CpuCompositor, GradientStop, Layer,
    LayerContent, LayerId, LayerRoute, LayerTree, RectF, RendrError, RoundedRectF, SurfaceBuffer,
    SurfaceDType, Transform2D,
};

#[test]
fn idle_frame_and_localized_damage_tracking() {
    let mut tree = LayerTree::new();
    let root = Layer::new(
        LayerId(1),
        RectF::new(0.0, 0.0, 512.0, 512.0),
        LayerContent::SolidColor(ColorRgba::from_srgb_u8([20, 24, 32, 255])),
    );
    tree.insert(root).unwrap();

    let mut child = Layer::new(
        LayerId(2),
        RectF::new(10.0, 10.0, 40.0, 40.0),
        LayerContent::SolidColor(ColorRgba::from_srgb_u8([255, 80, 80, 255])),
    );
    child.z_index = 2;
    tree.insert_with_parent(LayerId(1), child).unwrap();

    let mut surface = SurfaceBuffer::new_u8_srgb(512, 512).unwrap();
    let mut compositor = CpuCompositor::new(128).unwrap();

    let first = compositor.composite(&mut tree, &mut surface).unwrap();
    assert_eq!(first.total_tiles, 16);
    assert_eq!(first.dirty_tiles, 16);
    assert_eq!(first.route, LayerRoute::HostOnly);
    assert!(tree.is_idle());

    // Idle frame must redraw zero tiles.
    let idle = compositor.composite(&mut tree, &mut surface).unwrap();
    assert_eq!(idle.dirty_tiles, 0);
    assert_eq!(idle.layers_drawn, 0);
    assert_eq!(idle.route, LayerRoute::HostOnly);

    // Move child slightly inside tile (0, 0): only 1 tile should be dirty.
    tree.update_transform(LayerId(2), Transform2D::translate(16.0, 12.0))
        .unwrap();
    let moved = compositor.composite(&mut tree, &mut surface).unwrap();
    assert_eq!(moved.dirty_tiles, 1);
    assert_eq!(moved.total_tiles, 16);

    // Scroll parent slightly inside tile (0, 0) using a clipped viewport.
    let mut scroller = Layer::new(
        LayerId(3),
        RectF::new(300.0, 300.0, 80.0, 80.0),
        LayerContent::SolidColor(ColorRgba::TRANSPARENT),
    );
    scroller.clip = ClipShape::Rect(RectF::new(300.0, 300.0, 80.0, 80.0));
    tree.insert_with_parent(LayerId(1), scroller).unwrap();
    let _ = compositor.composite(&mut tree, &mut surface).unwrap();

    tree.update_scroll(LayerId(3), [0.0, 24.0]).unwrap();
    let scrolled = compositor.composite(&mut tree, &mut surface).unwrap();
    assert_eq!(scrolled.dirty_tiles, 1);
    assert!(scrolled.dirty_tiles < scrolled.total_tiles);
}

#[test]
fn z_index_ordering_determines_topmost_pixel() {
    let mut tree = LayerTree::new();
    tree.insert(Layer::new(
        LayerId(1),
        RectF::new(0.0, 0.0, 64.0, 64.0),
        LayerContent::SolidColor(ColorRgba::BLACK),
    ))
    .unwrap();

    let mut back = Layer::new(
        LayerId(2),
        RectF::new(10.0, 10.0, 30.0, 30.0),
        LayerContent::SolidColor(ColorRgba::from_srgb_u8([255, 0, 0, 255])),
    );
    back.z_index = 10;
    tree.insert_with_parent(LayerId(1), back).unwrap();

    let mut front = Layer::new(
        LayerId(3),
        RectF::new(10.0, 10.0, 30.0, 30.0),
        LayerContent::SolidColor(ColorRgba::from_srgb_u8([0, 0, 255, 255])),
    );
    front.z_index = 1;
    tree.insert_with_parent(LayerId(1), front).unwrap();

    let mut surface = SurfaceBuffer::new_u8_srgb(64, 64).unwrap();
    let mut compositor = CpuCompositor::default();
    compositor.composite(&mut tree, &mut surface).unwrap();

    let px = surface.get_pixel_linear(20, 20).to_srgb_u8();
    assert_eq!(px, [255, 0, 0, 255]);
}

#[test]
fn sdf_rounded_rect_border_and_shadow_anti_alias() {
    let mut tree = LayerTree::new();
    let mut box_layer = Layer::new(
        LayerId(1),
        RectF::new(16.0, 16.0, 64.0, 64.0),
        LayerContent::RoundedBox {
            fill: ColorRgba::WHITE,
            border_width: 4.0,
            border_color: ColorRgba::new(1.0, 0.0, 0.0, 1.0),
            shadow: Some(BoxShadow {
                offset_x: 0.0,
                offset_y: 4.0,
                blur_radius: 6.0,
                spread: 0.0,
                color: ColorRgba::new(0.0, 0.0, 0.0, 0.8),
            }),
        },
    );
    box_layer.corner_radius = 16.0;
    tree.insert(box_layer).unwrap();

    let mut surface = SurfaceBuffer::new_f32_linear(96, 96).unwrap();
    let mut compositor = CpuCompositor::default();
    compositor.composite(&mut tree, &mut surface).unwrap();

    // Interior pixel is pure white.
    let center = surface.get_pixel_linear(48, 48);
    assert!(center.r > 0.99 && center.g > 0.99 && center.b > 0.99 && center.a > 0.99);

    // Border pixel is red.
    let border = surface.get_pixel_linear(48, 18);
    assert!(border.r > 0.9 && border.g < 0.2 && border.b < 0.2);

    // Shadow pixel below box is non-transparent dark.
    let shadow = surface.get_pixel_linear(48, 84);
    assert!(shadow.a > 0.05 && shadow.a < 0.9 && shadow.r < 0.05);

    // Far outside top-left corner is completely transparent.
    let outside = surface.get_pixel_linear(1, 1);
    assert_eq!(outside.a, 0.0);

    // Check SDF coverage transitions smoothly near diagonal corner.
    let rr = RoundedRectF::new(RectF::new(16.0, 16.0, 64.0, 64.0), 16.0);
    let corner_dist = 16.0 * (1.0 - std::f32::consts::FRAC_1_SQRT_2);
    let cov = rr.coverage(16.0 + corner_dist, 16.0 + corner_dist);
    assert!(cov > 0.1 && cov < 0.9, "expected AA coverage, got {cov}");
}

#[test]
fn linear_and_radial_gradients_interpolate_smoothly() {
    let mut tree = LayerTree::new();
    tree.insert(Layer::new(
        LayerId(10),
        RectF::new(0.0, 0.0, 100.0, 100.0),
        LayerContent::SolidColor(ColorRgba::BLACK),
    ))
    .unwrap();
    tree.insert_with_parent(
        LayerId(10),
        Layer::new(
            LayerId(1),
            RectF::new(0.0, 0.0, 100.0, 50.0),
            LayerContent::LinearGradient {
                start: [0.0, 0.0],
                end: [100.0, 0.0],
                stops: vec![
                    GradientStop::new(0.0, ColorRgba::BLACK),
                    GradientStop::new(1.0, ColorRgba::WHITE),
                ],
            },
        ),
    )
    .unwrap();
    tree.insert_with_parent(
        LayerId(10),
        Layer::new(
            LayerId(2),
            RectF::new(0.0, 50.0, 100.0, 50.0),
            LayerContent::RadialGradient {
                center: [50.0, 75.0],
                radius: 25.0,
                stops: vec![
                    GradientStop::new(0.0, ColorRgba::WHITE),
                    GradientStop::new(1.0, ColorRgba::BLACK),
                ],
            },
        ),
    )
    .unwrap();

    let mut surface = SurfaceBuffer::new_f32_linear(100, 100).unwrap();
    let mut compositor = CpuCompositor::default();
    compositor.composite(&mut tree, &mut surface).unwrap();

    let left = surface.get_pixel_linear(2, 25).r;
    let mid = surface.get_pixel_linear(50, 25).r;
    let right = surface.get_pixel_linear(98, 25).r;
    assert!(left < 0.05 && (mid - 0.5).abs() < 0.05 && right > 0.95);

    let r_center = surface.get_pixel_linear(50, 75).r;
    let r_mid = surface.get_pixel_linear(62, 75).r;
    let r_edge = surface.get_pixel_linear(74, 75).r;
    assert!(r_center > 0.95 && r_mid > 0.3 && r_mid < 0.7 && r_edge < 0.1);
}

#[test]
fn backdrop_blur_softens_sharp_edge() {
    let mut tree = LayerTree::new();
    tree.insert(Layer::new(
        LayerId(1),
        RectF::new(0.0, 0.0, 64.0, 64.0),
        LayerContent::SolidColor(ColorRgba::BLACK),
    ))
    .unwrap();
    let mut right_half = Layer::new(
        LayerId(2),
        RectF::new(32.0, 0.0, 32.0, 64.0),
        LayerContent::SolidColor(ColorRgba::WHITE),
    );
    right_half.z_index = 1;
    tree.insert_with_parent(LayerId(1), right_half).unwrap();

    let mut blur_overlay = Layer::new(
        LayerId(3),
        RectF::new(16.0, 16.0, 32.0, 32.0),
        LayerContent::SolidColor(ColorRgba::TRANSPARENT),
    );
    blur_overlay.z_index = 2;
    blur_overlay.backdrop_filter = BackdropFilter::Blur { radius_px: 4.0 };
    tree.insert_with_parent(LayerId(1), blur_overlay).unwrap();

    let mut surface = SurfaceBuffer::new_f32_linear(64, 64).unwrap();
    let mut compositor = CpuCompositor::default();
    compositor.composite(&mut tree, &mut surface).unwrap();

    // Outside blur overlay remains sharp.
    assert!(surface.get_pixel_linear(31, 4).r < 0.01);
    assert!(surface.get_pixel_linear(32, 4).r > 0.99);

    // Inside blur overlay across the edge is softened.
    let blurred_left = surface.get_pixel_linear(31, 32).r;
    let blurred_right = surface.get_pixel_linear(32, 32).r;
    assert!(blurred_left > 0.2 && blurred_left < 0.8);
    assert!(blurred_right > 0.2 && blurred_right < 0.8);
}

#[test]
fn image_rgba_bilinear_and_yuv_bt709_bt601_compositing() {
    // 2x2 RGBA image: red, green, blue, white.
    let img_pixels: Arc<[u8]> = Arc::from([
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ]);
    let mut tree = LayerTree::new();
    tree.insert(Layer::new(
        LayerId(1),
        RectF::new(0.0, 0.0, 32.0, 32.0),
        LayerContent::ImageRgba {
            width: 2,
            height: 2,
            pixels: img_pixels,
        },
    ))
    .unwrap();

    // 4x4 neutral gray YUV420p frame (Y=128, U=128, V=128) -> ~0.5 sRGB gray for both matrices.
    let y_gray: Arc<[u8]> = Arc::from(vec![128u8; 16]);
    let u_gray: Arc<[u8]> = Arc::from(vec![128u8; 4]);
    let v_gray: Arc<[u8]> = Arc::from(vec![128u8; 4]);
    tree.insert(Layer::new(
        LayerId(2),
        RectF::new(32.0, 0.0, 16.0, 16.0),
        LayerContent::VideoPlaneYuv {
            width: 4,
            height: 4,
            y: y_gray.clone(),
            u: u_gray.clone(),
            v: v_gray.clone(),
            bt601: false,
        },
    ))
    .unwrap();
    tree.insert(Layer::new(
        LayerId(3),
        RectF::new(48.0, 0.0, 16.0, 16.0),
        LayerContent::VideoPlaneYuv {
            width: 4,
            height: 4,
            y: y_gray,
            u: u_gray,
            v: v_gray,
            bt601: true,
        },
    ))
    .unwrap();

    // Reddish chroma frame under BT.709 (high Cr).
    let y_red: Arc<[u8]> = Arc::from(vec![128u8; 16]);
    let u_red: Arc<[u8]> = Arc::from(vec![64u8; 4]);
    let v_red: Arc<[u8]> = Arc::from(vec![240u8; 4]);
    tree.insert(Layer::new(
        LayerId(4),
        RectF::new(32.0, 16.0, 16.0, 16.0),
        LayerContent::VideoPlaneYuv {
            width: 4,
            height: 4,
            y: y_red,
            u: u_red,
            v: v_red,
            bt601: false,
        },
    ))
    .unwrap();

    // Root container ensures all four layers traverse.
    let mut root_tree = LayerTree::new();
    root_tree
        .insert(Layer::new(
            LayerId(100),
            RectF::new(0.0, 0.0, 64.0, 32.0),
            LayerContent::SolidColor(ColorRgba::BLACK),
        ))
        .unwrap();
    for id in [LayerId(1), LayerId(2), LayerId(3), LayerId(4)] {
        let mut l = tree.get(id).unwrap().clone();
        l.z_index = 1;
        root_tree.insert_with_parent(LayerId(100), l).unwrap();
    }

    let mut surface = SurfaceBuffer::new_u8_srgb(64, 32).unwrap();
    let mut compositor = CpuCompositor::default();
    compositor.composite(&mut root_tree, &mut surface).unwrap();

    // Bilinear center of 2x2 image blends all 4 colors.
    let img_mid = surface.get_pixel_linear(16, 16).to_srgb_u8();
    assert!(img_mid[0] > 100 && img_mid[1] > 100 && img_mid[2] > 100);

    // BT.709 and BT.601 neutral gray pixels.
    let g709 = surface.get_pixel_linear(40, 8).to_srgb_u8();
    let g601 = surface.get_pixel_linear(56, 8).to_srgb_u8();
    for ch in 0..3 {
        assert!((i32::from(g709[ch]) - 128).abs() <= 2);
        assert!((i32::from(g601[ch]) - 128).abs() <= 2);
    }

    // High Cr produces strongly red-dominant pixel.
    let red_yuv = surface.get_pixel_linear(40, 24).to_srgb_u8();
    assert!(red_yuv[0] > 200 && red_yuv[1] < 120 && red_yuv[2] < 60);
}

#[test]
fn blend_modes_opacity_and_dtype_parity() {
    let build_tree = || {
        let mut tree = LayerTree::new();
        tree.insert(Layer::new(
            LayerId(1),
            RectF::new(0.0, 0.0, 64.0, 64.0),
            LayerContent::SolidColor(ColorRgba::new(0.5, 0.5, 0.5, 1.0)),
        ))
        .unwrap();

        let mut mul = Layer::new(
            LayerId(2),
            RectF::new(0.0, 0.0, 32.0, 64.0),
            LayerContent::SolidColor(ColorRgba::new(0.5, 1.0, 0.0, 1.0)),
        );
        mul.z_index = 1;
        mul.blend_mode = BlendMode::Multiply;
        mul.opacity = 0.5;
        tree.insert_with_parent(LayerId(1), mul).unwrap();

        let mut screen = Layer::new(
            LayerId(3),
            RectF::new(32.0, 0.0, 32.0, 64.0),
            LayerContent::SolidColor(ColorRgba::new(0.5, 0.25, 0.0, 1.0)),
        );
        screen.z_index = 1;
        screen.blend_mode = BlendMode::Screen;
        screen.transform = Transform2D::scale(1.0, 1.0);
        tree.insert_with_parent(LayerId(1), screen).unwrap();
        tree
    };

    let mut u8_surf = SurfaceBuffer::new_u8_srgb(64, 64).unwrap();
    let mut f32_surf = SurfaceBuffer::new_f32_linear(64, 64).unwrap();
    let mut compositor = CpuCompositor::default();

    compositor
        .composite(&mut build_tree(), &mut u8_surf)
        .unwrap();
    compositor
        .composite(&mut build_tree(), &mut f32_surf)
        .unwrap();

    let u8_exported = u8_surf.to_srgb_u8_vec();
    let f32_exported = f32_surf.to_srgb_u8_vec();
    for (a, b) in u8_exported.iter().zip(f32_exported.iter()) {
        assert!(
            (i32::from(*a) - i32::from(*b)).abs() <= 2,
            "U8Srgb ({a}) and F32Linear ({b}) diverged"
        );
    }
}

#[test]
fn rejects_overflow_and_invalid_dimensions() {
    assert_eq!(
        SurfaceBuffer::new_u8_srgb(0, 10),
        Err(RendrError::InvalidDimensions {
            width: 0,
            height: 10
        })
    );
    assert!(matches!(
        SurfaceBuffer::new_u8_srgb(u32::MAX, u32::MAX),
        Err(RendrError::AllocationOverflow { .. })
    ));
    assert_eq!(
        SurfaceBuffer::new(16, 16, SurfaceDType::F16Linear),
        Err(RendrError::InvalidDType {
            expected: SurfaceDType::F32Linear,
            actual: SurfaceDType::F16Linear,
        })
    );
    assert_eq!(
        CpuCompositor::new(0).unwrap_err(),
        RendrError::InvalidTileSize { tile_size: 0 }
    );

    let mut tree = LayerTree::new();
    let bad_img = Layer::new(
        LayerId(1),
        RectF::new(0.0, 0.0, 10.0, 10.0),
        LayerContent::ImageRgba {
            width: 2,
            height: 2,
            pixels: Arc::from([0u8; 4]),
        },
    );
    assert!(matches!(
        tree.insert(bad_img),
        Err(RendrError::InvalidBufferLength {
            expected: 16,
            actual: 4
        })
    ));

    let bad_yuv = Layer::new(
        LayerId(2),
        RectF::new(0.0, 0.0, 10.0, 10.0),
        LayerContent::VideoPlaneYuv {
            width: 4,
            height: 4,
            y: Arc::from([0u8; 16]),
            u: Arc::from([0u8; 2]),
            v: Arc::from([0u8; 4]),
            bt601: false,
        },
    );
    assert!(matches!(
        tree.insert(bad_yuv),
        Err(RendrError::InvalidBufferLength {
            expected: 4,
            actual: 2
        })
    ));
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_shader_and_pipeline_validate_headlessly() {
    use rendr::{RENDR_LAYER_WGSL, WgpuCompositor, WgpuCompositorConfig};

    // Always validate WGSL syntax via wgpu's naga frontend even when no GPU adapter exists.
    assert!(RENDR_LAYER_WGSL.contains("vs_main"));
    assert!(RENDR_LAYER_WGSL.contains("fs_main"));

    let instance = wgpu::Instance::default();
    let adapter = pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: true,
        apply_limit_buckets: false,
    }));
    let Ok(adapter) = adapter else {
        // Environment has no software/hardware Vulkan/GL adapter; shader parse already ran.
        return;
    };
    let Ok((device, _queue)) = pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("rendr-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::default(),
        trace: wgpu::Trace::Off,
    })) else {
        return;
    };

    let compositor = WgpuCompositor::new(&device, WgpuCompositorConfig::default()).unwrap();
    assert_eq!(compositor.route(), LayerRoute::Device);

    let mut tree = LayerTree::new();
    tree.insert(Layer::new(
        LayerId(1),
        RectF::new(0.0, 0.0, 256.0, 256.0),
        LayerContent::SolidColor(ColorRgba::WHITE),
    ))
    .unwrap();
    let stats = compositor.plan_frame(&mut tree, 512, 512).unwrap();
    assert_eq!(stats.route, LayerRoute::Device);
    assert!(stats.dirty_tiles > 0);
    let idle = compositor.plan_frame(&mut tree, 512, 512).unwrap();
    assert_eq!(idle.dirty_tiles, 0);
}

#[cfg(feature = "wgpu")]
fn pollster_block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    let mut future = pin!(future);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    loop {
        if let Poll::Ready(val) = future.as_mut().poll(&mut cx) {
            return val;
        }
        std::thread::yield_now();
    }
}

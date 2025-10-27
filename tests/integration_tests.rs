use approx::assert_relative_eq;
use image::{ImageReader, Rgb};
use imageproc::assert_pixels_eq_within;
use ndarray::array;
use spano::{
    gradients::Kernel,
    lk::iclk,
    warps::{Mapping, TransformationType},
};

#[test]
fn test_warp_img() {
    let map = Mapping::new(
        array![
            [1.9068071, 0.09958228, -171.64162],
            [0.3666181, 1.5628628, -92.86306],
            [0.0013926513, 0.00030605582, 1.0]
        ]
        .into_dyn(),
        TransformationType::Projective,
        None,
    );

    let img_src = ImageReader::open("tests/source.png")
        .unwrap()
        .decode()
        .unwrap()
        .into_rgb8();
    let img_dst = ImageReader::open("tests/target.png")
        .unwrap()
        .decode()
        .unwrap()
        .into_rgb8();
    let (w, h) = img_src.dimensions();

    // Warp with Homography
    let img_warped = map
        .warp_image(&img_src, (h as usize, w as usize), Some(Rgb([128, 0, 0])))
        .unwrap();
    assert_pixels_eq_within!(img_dst, img_warped, 1);

    // Warp with Optical Flow
    let map = map
        .with_size((h as usize, w as usize))
        .to_opticalflow()
        .unwrap();
    let img_warped = map
        .warp_image(&img_src, (h as usize, w as usize), Some(Rgb([128, 0, 0])))
        .unwrap();
    assert_pixels_eq_within!(img_dst, img_warped, 1);
}

#[test]
fn test_lk() {
    let map = Mapping::new(
        array![
            [0.4479, -0.0426, 79.3745],
            [-0.1567, 0.6156, 39.4790],
            [-0.0006, -0.0001, 0.8669]
        ]
        .into_dyn(),
        TransformationType::Projective,
        None,
    );

    let img_src = ImageReader::open("tests/source.png")
        .unwrap()
        .decode()
        .unwrap()
        .into_rgb8();
    let img_dst = ImageReader::open("tests/warped.png")
        .unwrap()
        .decode()
        .unwrap()
        .into_rgb8();

    let (estimated_map, _) = iclk(
        &img_src,
        &img_dst,
        Mapping::identity(Some(TransformationType::Projective), None).unwrap(),
        true,
        None,
        Some(&Kernel::FARID),
        Some(250),
        Some(25),
        Some(5),
        Some(1e-3),
        None,
        true,
    )
    .unwrap();

    // Allow 5% error in corner coordinates
    assert_relative_eq!(
        estimated_map.corners((480, 640)).unwrap(),
        map.corners((480, 640)).unwrap(),
        max_relative = 0.05
    );
}

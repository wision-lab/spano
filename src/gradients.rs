use anyhow::Result;
use clap::ValueEnum;
use ndarray::{Array3, ArrayBase, Data};
use ndarray_conv::{ConvExt, ConvMode, PaddingMode};
use numpy::Ix3;
use strum::VariantArray;

// Taken from https://github.com/image-rs/imageproc/blob/main/src/gradients.rs
// Note: This sign has been flipped in order to use ndarray-conv which performs convolution not correlation.
#[rustfmt::skip]
pub static VERTICAL_SOBEL: [f32; 9] = [
     1.0,  2.0,  1.0,
     0.0,  0.0,  0.0,
    -1.0, -2.0, -1.0];

#[rustfmt::skip]
pub static HORIZONTAL_SOBEL: [f32; 9] = [
     1.0, 0.0, -1.0,
     2.0, 0.0, -2.0,
     1.0, 0.0, -1.0];

#[rustfmt::skip]
pub static VERTICAL_SCHARR: [f32; 9] = [
     3.0,  10.0,   3.0,
     0.0,   0.0,   0.0,
    -3.0, -10.0,  -3.0];

#[rustfmt::skip]
pub static HORIZONTAL_SCHARR: [f32; 9] = [
      3.0,  0.0,  -3.0,
     10.0,  0.0, -10.0,
      3.0,  0.0,  -3.0];

#[rustfmt::skip]
pub static VERTICAL_PREWITT: [f32; 9] = [
     1.0,  1.0,  1.0,
     0.0,  0.0,  0.0,
    -1.0, -1.0, -1.0];

#[rustfmt::skip]
pub static HORIZONTAL_PREWITT: [f32; 9] = [
     1.0, 0.0, -1.0,
     1.0, 0.0, -1.0,
     1.0, 0.0, -1.0];

// Taken from https://github.com/scikit-image/scikit-image/blob/main/src/skimage/filters/edges.py
// TODO: This would be more efficient as two separable kernels...
#[rustfmt::skip]
pub static HORIZONTAL_FARID: [f32; 25] = [
     0.0041276 ,  0.01041999,  0.        , -0.01041999, -0.0041276 ,
     0.02730815,  0.0689385 ,  0.        , -0.0689385 , -0.02730815,
     0.04673226,  0.117974  ,  0.        , -0.117974  , -0.04673226,
     0.02730815,  0.0689385 ,  0.        , -0.0689385 , -0.02730815,
     0.0041276 ,  0.01041999,  0.        , -0.01041999, -0.0041276 
];

#[rustfmt::skip]
pub static VERTICAL_FARID: [f32; 25] = [ 
     0.0041276 ,  0.02730815,  0.04673226,  0.02730815,  0.0041276 ,
     0.01041999,  0.0689385 ,  0.117974  ,  0.0689385 ,  0.01041999,
     0.        ,  0.        ,  0.        ,  0.        ,  0.        ,
    -0.01041999, -0.0689385 , -0.117974  , -0.0689385 , -0.01041999,
    -0.0041276 , -0.02730815, -0.04673226, -0.02730815, -0.0041276 
];

#[derive(Debug, Clone, PartialEq, ValueEnum, VariantArray)]
pub enum Kernel {
    SOBEL,
    SCHARR,
    PREWITT,
    FARID,
}

impl Kernel {
    pub fn weights(&self) -> Result<(Array3<f32>, Array3<f32>)> {
        let (h, v, n) = match self {
            Self::SOBEL => (HORIZONTAL_SOBEL.to_vec(), VERTICAL_SOBEL.to_vec(), 3),
            Self::SCHARR => (HORIZONTAL_SCHARR.to_vec(), VERTICAL_SCHARR.to_vec(), 3),
            Self::PREWITT => (HORIZONTAL_PREWITT.to_vec(), VERTICAL_PREWITT.to_vec(), 3),
            Self::FARID => (HORIZONTAL_FARID.to_vec(), VERTICAL_FARID.to_vec(), 5),
        };

        let err_msg = format!("Filter should contain {} elements.", n * n);
        Ok((
            Array3::<f32>::from_shape_vec((n, n, 1), h).expect(err_msg.as_ref()),
            Array3::<f32>::from_shape_vec((n, n, 1), v).expect(err_msg.as_ref()),
        ))
    }
}

/// Compute image gradients using FARID operator
/// Returned (dx, dy) pair as HxWxC arrays.
pub fn gradients<S>(arr: &ArrayBase<S, Ix3>, kernel: Kernel) -> Result<(Array3<f32>, Array3<f32>)>
where
    S: Data<Elem = f32>,
{
    let (h_weights, v_weights) = kernel.weights()?;
    let dx = arr.conv(&h_weights, ConvMode::Same, PaddingMode::Reflect)?;
    let dy = arr.conv(&v_weights, ConvMode::Same, PaddingMode::Reflect)?;
    Ok((dx, dy))
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
#[cfg(test)]
mod test_lk {
    use image::ImageReader;
    use photoncube::transforms::{
        // array2_to_grayimage,
        grayimage_to_array2,
        image_to_array3,
    };

    use crate::gradients::{gradients, Kernel};

    #[test]
    fn test_gradients() {
        let expected_dx = ImageReader::open("tests/dx.png")
            .unwrap()
            .decode()
            .unwrap()
            .into_luma8();
        let expected_dy = ImageReader::open("tests/dy.png")
            .unwrap()
            .decode()
            .unwrap()
            .into_luma8();
        let expected_dx = grayimage_to_array2(expected_dx);
        let expected_dy = grayimage_to_array2(expected_dy);

        let img_src = ImageReader::open("tests/small_capitol.png")
            .unwrap()
            .decode()
            .unwrap()
            .into_luma8();
        let img_arr = image_to_array3(img_src).mapv(|v| v as f32);
        let (dx, dy) = gradients(&img_arr, Kernel::FARID).unwrap();

        let dx_min = dx.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let dx_max = dx.iter().fold(-f32::INFINITY, |a, &b| a.max(b));
        let dy_min = dy.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let dy_max = dy.iter().fold(-f32::INFINITY, |a, &b| a.max(b));

        let dx = dx
            .mapv(|v| ((v - dx_min) / dx_max * 255.0) as u8)
            .into_dyn()
            .squeeze()
            .into_dimensionality()
            .unwrap();

        let dy = dy
            .mapv(|v| ((v - dy_min) / dy_max * 255.0) as u8)
            .into_dyn()
            .squeeze()
            .into_dimensionality()
            .unwrap();

        // let dx_im = array2_to_grayimage(dx.clone());
        // let dy_im = array2_to_grayimage(dy.clone());
        // dx_im.save("dx.png").unwrap();
        // dy_im.save("dy.png").unwrap();

        assert_eq!(dx, expected_dx);
        assert_eq!(dy, expected_dy);
    }
}

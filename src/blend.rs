use anyhow::{anyhow, Result};
use cached::proc_macro::cached;
use conv::ValueInto;
use heapless::Vec as hVec;
use image::Pixel;
use imageproc::definitions::{Clamp, Image};
use itertools::{multizip, Itertools};
use ndarray::{
    azip, concatenate, s, stack, Array, Array1, Array2, Array3, ArrayBase, Axis, Dimension, Ix3,
    NewAxis, RawData,
};
use numpy::{PyArray3, ToPyArray};
use photoncube::transforms::{array3_to_image, ref_image_to_array3};
use pyo3::{prelude::*, types::PyList};
use rayon::{
    iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator},
    slice::ParallelSliceMut,
};

use crate::{bridge::pyarray_to_im_bridge, utils::get_pbar, warps::Mapping};

/// Main workhorse for warping, use directly if output/warped_points buffers can be
/// reused or if something other than simple assignment is needed.
///
/// Args:
///     data:
///         Data to warp from, this can be any Array3
///     out:
///         Pre-allocated buffer in which to put interpolated data. In the simplest case,
///         it should be an Array3 as well, but since we can interpolate at any arbitrary
///         point, it need not be of dimensionality 3. In practice we operate on the flattened
///         buffer anyways, so the only important value is the channel depth, which is assumed
///         to be the same as the data channel depth.
///     valid:
///         Pre-allocated buffer which will hold which pixels have been warped. This tracks which
///         pixels are out of bounds. Again, dimensionality is not important here.
///     warped_points: Nx2 array of xy pairs of points to sample which have already been warped.
///     background: If provided, interpolate between this color and data when sample is near border.
///     func:
///         Option of a function that describes what to do with sampled pixel.
///         It takes a mutable reference slice of the `out` buffer and a (possibly longer)
///         ref slice of the new sampled pixel.    
#[allow(clippy::type_complexity)]
pub fn sample_array3_into<T, S1, S2, S3, D1, D2>(
    data: &ArrayBase<S1, Ix3>,
    out: &mut ArrayBase<S2, D1>,
    valid: &mut ArrayBase<S3, D2>,
    warped_points: &Array2<f32>,
    background: Option<Array1<T>>,
    func: Option<fn(&mut [T], &[T])>,
) -> Result<()>
where
    S1: RawData<Elem = T> + ndarray::Data,
    S2: RawData<Elem = T> + ndarray::DataMut,
    S3: RawData<Elem = bool> + ndarray::DataMut,
    T: num_traits::Zero + Clone + Copy + ValueInto<f32> + Send + Sync + Clamp<f32>,
    D1: Dimension,
    D2: Dimension,
    f32: From<T>,
{
    const MAX_CHANNELS: usize = 8;
    let (data_h, data_w, data_c) = data.dim();

    if data_c > MAX_CHANNELS {
        panic!("Maximum supported channel depth is {MAX_CHANNELS}, data has {data_c} channels.");
    }

    // If no reduction function is present, simply assign to slice
    let func = func.unwrap_or(|dst, src| dst.iter_mut().zip(src).for_each(|(d, s)| *d = *s));

    // If a background is specified, use that, otherwise use zeros
    let (background, has_bkg) = if let Some(bkg) = background {
        let bkg_c = bkg.len();
        if bkg_c != data_c {
            panic!("Background must have same number of channels as data, got {bkg_c} and {data_c} respectively.");
        }
        (bkg, true)
    } else {
        (Array1::<T>::zeros(data_c), false)
    };

    // Warp all points and determine indices of in-bound ones
    let in_range_x = |x: f32, padding: f32| -padding <= x && x <= (data_w as f32) - 1.0 + padding;
    let in_range_y = |y: f32, padding: f32| -padding <= y && y <= (data_h as f32) - 1.0 + padding;
    let in_range = |x: f32, y: f32| {
        in_range_x(x, has_bkg as i32 as f32) && in_range_y(y, has_bkg as i32 as f32)
    };

    // Data sampler (enables smooth transition to bkg, i.e no jaggies)
    let bkg_slice = background
        .as_slice()
        .expect("Background should be contiguous in memory");
    let data_slice = data
        .as_slice()
        .expect("Data should be contiguous and HWC format");
    let get_pix_unchecked = |x: f32, y: f32| {
        let offset = ((y as usize) * data_w + (x as usize)) * data_c;
        unsafe { data_slice.get_unchecked(offset..offset + data_c) }
    };
    let get_pix_or_bkg = |x: f32, y: f32| {
        if x < 0f32 || x >= data_w as f32 || y < 0f32 || y >= data_h as f32 {
            bkg_slice
        } else {
            get_pix_unchecked(x, y)
        }
    };

    (
        out.as_slice_mut().unwrap().par_chunks_mut(data_c),
        valid.as_slice_mut().unwrap().par_iter_mut(),
        warped_points.column(0).axis_iter(Axis(0)),
        warped_points.column(1).axis_iter(Axis(0)),
    )
        .into_par_iter()
        .for_each(|(out_slice, valid_slice, x_, y_)| {
            let x = *x_.into_scalar();
            let y = *y_.into_scalar();

            if !in_range(x, y) {
                if has_bkg {
                    func(out_slice, bkg_slice);
                }
                *valid_slice = false;
                return;
            }

            // Actually do bilinear interpolation
            let left = x.floor();
            let right = left + 1f32;
            let top = y.floor();
            let bottom = top + 1f32;
            let right_weight = x - left;
            let left_weight = 1.0 - right_weight;
            let bottom_weight = y - top;
            let top_weight = 1.0 - bottom_weight;

            let (tl, tr, bl, br) = if (0.0 <= left && right <= (data_w as f32) - 1.0)
                && (0.0 <= top && bottom <= (data_h as f32) - 1.0)
            {
                // Strictly in range, no neighboring pixels are bkg
                (
                    get_pix_unchecked(left, top),
                    get_pix_unchecked(right, top),
                    get_pix_unchecked(left, bottom),
                    get_pix_unchecked(right, bottom),
                )
            } else {
                // Might be on border...
                (
                    get_pix_or_bkg(left, top),
                    get_pix_or_bkg(right, top),
                    get_pix_or_bkg(left, bottom),
                    get_pix_or_bkg(right, bottom),
                )
            };

            // Currently, the channel dimension cannot be known at compile time
            // even if it's usually either P::CHANNEL_COUNT, 3 or 1. Letting the compiler know
            // this info would be done via generic_const_exprs which are currently unstable.
            // Without this we can either:
            //      1) Collect all channels into a Vec and process that, which incurs a _lot_
            //         of allocs of small vectors (one per pixel), but allows for whole pixel operations.
            //      2) Process subpixels in a streaming manner with iterators. Avoids unnecessary
            //         allocs but constrains us to only subpixel ops (add, mul, etc).
            // We choose to collect into a vector for greater flexibility, however we use a heapless
            // vectors which saves us from the alloc at the cost of a constant and maximum channel depth.
            // The alternative (subpix) was implemented in commit "[main 7ecb546] load photoncube".
            // See: https://github.com/rust-lang/rust/issues/76560
            let value: hVec<T, MAX_CHANNELS> = multizip((tl, tr, bl, br))
                .map(|(tl, tr, bl, br)| {
                    T::clamp(
                        top_weight * left_weight * f32::from(*tl)
                            + top_weight * right_weight * f32::from(*tr)
                            + bottom_weight * left_weight * f32::from(*bl)
                            + bottom_weight * right_weight * f32::from(*br),
                    )
                })
                .collect();

            func(out_slice, &value);
            *valid_slice = true;
        });
    Ok(())
}

/// Computes normalized and clipped distance transform (bwdist) for rectangle that fills image.
#[cached(sync_writes = "by_key")]
pub fn distance_transform(size: (usize, usize)) -> Array2<f32> {
    let (w, h) = size;
    let corners = [
        (0.0, 0.0),
        (w as f32, 0.0),
        (w as f32, h as f32),
        (0.0, h as f32),
    ];
    let dist = |q| {
        corners
            .iter()
            .circular_tuple_windows()
            .map(|(p1, p2)| distance_to_line(*p1, *p2, q))
            .fold(f32::INFINITY, |a, b| a.min(b))
    };
    let max_dist = dist((w as f32 / 2.0, h as f32 / 2.0));

    Array::from_shape_fn((h, w), |(i, j)| dist((j as f32, i as f32)) / max_dist)
}

/// Find distance to line defined by two points
/// See: <https://en.wikipedia.org/wiki/Distance_from_a_point_to_a_line>
pub fn distance_to_line(p1: (f32, f32), p2: (f32, f32), query: (f32, f32)) -> f32 {
    let (x1, y1) = p1;
    let (x2, y2) = p2;
    let (x0, y0) = query;

    ((x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1)).abs()
        / ((x2 - x1).powf(2.0) + (y2 - y1).powf(2.0)).sqrt()
}

/// Computes normalized and clipped distance transform (bwdist) for arbitray polygon.
/// The MATLAB version of this uses a different algorithm, which is much faster but less general.
/// Here, we simply cache the result instead.
///
/// To get the belnding mask for an image of a given `size` you can:
///     polygon_distance_transform(&Mapping::identity().corners(size), size)
///
/// Reference of matlab algorithm:
///     Breu, Heinz, Joseph Gil, David Kirkpatrick, and Michael Werman, "Linear Time Euclidean
///     Distance Transform Algorithms," IEEE Transactions on Pattern Analysis and Machine
///     Intelligence, Vol. 17, No. 5, May 1995, pp. 529-533.
pub fn polygon_distance_transform(corners: &Array2<f32>, size: (usize, usize)) -> Array2<f32> {
    // Points is a Nx2 array of xy pairs
    let (width, height) = size;
    let points = Array::from_shape_fn((width * height, 2), |(i, j)| {
        if j == 0 {
            (i % width) as f32
        } else {
            (i / width) as f32
        }
    });
    let mut weights = -polygon_sdf(&points, corners);
    let max = weights.fold(-f32::INFINITY, |a, b| a.max(*b));
    weights.mapv_inplace(|v| v / max);
    weights.into_shape_with_order((height, width)).unwrap()
}

/// Akin to the distance transform used by opencv or bwdist in MATLB but much more general.
pub fn polygon_sdf(points: &Array2<f32>, vertices: &Array2<f32>) -> Array1<f32> {
    // Adapted from: <https://www.shadertoy.com/view/wdBXRW>

    let num_points = points.shape()[0];
    let num_vertices = vertices.shape()[0];

    let mut d: Array1<f32> = (points - vertices.slice(s![0, ..]).to_owned())
        .mapv(|v| v * v)
        .sum_axis(Axis(1));
    let mut s = Array1::<f32>::ones(num_points);

    for i in 0..num_vertices {
        // distances
        let j = if i == 0 { num_vertices - 1 } else { i - 1 };
        let e = vertices.slice(s![j, ..]).to_owned() - vertices.slice(s![i, ..]).to_owned();
        let w = points - vertices.slice(s![i, ..]).to_owned();

        let mut weights = (&w * &e).sum_axis(Axis(1)) / (e.dot(&e));
        weights.mapv_inplace(|v| v.clamp(0.0, 1.0));

        let ew = stack![Axis(0), &weights * e[0], &weights * e[1]];
        let b = &w - &ew.t();
        azip!((di in &mut d, bi in b.rows()) *di = di.min(bi.dot(&bi)));

        // winding number from http://geomalgorithms.com/a03-_inclusion.html
        let cond = Array1::from_vec(
            (
                points
                    .slice(s![.., 1])
                    .mapv(|v| v >= vertices[(i, 1)])
                    .to_vec(),
                points
                    .slice(s![.., 1])
                    .mapv(|v| v < vertices[(j, 1)])
                    .to_vec(),
                (
                    (&e.slice(s![0]).to_owned() * &w.slice(s![.., 1]).to_owned()).to_vec(),
                    (&e.slice(s![1]).to_owned() * &w.slice(s![.., 0]).to_owned()).to_vec(),
                )
                    .into_par_iter()
                    .map(|(a, b)| a > b)
                    .collect::<Vec<_>>(),
            )
                .into_par_iter()
                .map(|(c1, c2, c3)| (!c1 & !c2 & !c3) | (c1 & c2 & c3))
                .collect(),
        );
        azip!((si in &mut s, ci in &cond) *si = if *ci {-*si} else {*si});
    }

    s * d.mapv(|v| v.sqrt())
}

/// Merge frames using simple linear blending
/// If size (height, width) is specified, that will be used as the canvas size,
/// otherwise, find smallest canvas size that fits all warps.
pub fn merge_arrays<S>(
    mappings: &[Mapping],
    frames: &[ArrayBase<S, Ix3>],
    size: Option<(usize, usize)>,
    message: Option<&str>,
) -> Result<Array3<f32>>
where
    S: RawData<Elem = f32> + ndarray::Data,
{
    let [(h, w, c)] = frames.iter().map(|f| f.dim()).unique().collect_vec()[..] else {
        return Err(anyhow!("All frames must have same size."));
    };

    let ((canvas_h, canvas_w), (offset_x, offset_y)) = if let Some(val) = size {
        (val, (0.0, 0.0))
    } else {
        let (extent, offset) = Mapping::maximum_extent(mappings, &[(w, h)])?;
        let (canvas_w, canvas_h) = extent
            .iter()
            .collect_tuple()
            .expect("Canvas should have width and height");
        (
            (canvas_h.ceil() as usize, canvas_w.ceil() as usize),
            offset.to_vec().into_iter().collect_tuple().unwrap(),
        )
    };

    let mut canvas: Array3<f32> = Array3::zeros((canvas_h, canvas_w, (c + 1)));
    let mut valid: Array2<bool> = Array2::from_elem((canvas_h, canvas_w), false);
    let weights = distance_transform((w, h));
    let weights = weights.slice(s![.., .., NewAxis]);
    let merge = |dst: &mut [f32], src: &[f32]| {
        // Redefine c because otherwise we capture outside scope and stuff breaks, not sure why.
        let c = src.len() - 1;

        // Multiply pixel value with blend coefficient and add it to running sum
        for i in 0..c {
            dst[i] += src[i] * src[c];
        }
        // Also keep track of total blending weight
        dst[c] += src[c];
    };

    // Points is a Nx2 array of xy pairs
    let points = Array::from_shape_fn((canvas_h * canvas_w, 2), |(i, j)| {
        if j == 0 {
            i % canvas_w
        } else {
            i / canvas_w
        }
    });

    let pbar = get_pbar(frames.len(), message);
    for (frame, map) in frames.iter().zip(mappings) {
        let frame = concatenate(Axis(2), &[frame.view(), weights.view()])?;
        map.shift_by(offset_x, offset_y)?
            .warp_array3_into::<f32, _, _, _, _, _>(
                &frame.as_standard_layout(),
                &mut canvas,
                &mut valid,
                &points,
                None,
                Some(merge),
            )?;
        pbar.inc(1);
    }

    let canvas = canvas.slice(s![.., .., ..c]).to_owned() / canvas.slice(s![.., .., -1..]);
    Ok(canvas)
}

/// Wrapper for `merge_arrays` that converts to/from images.
pub fn merge_images<P>(
    mappings: &[Mapping],
    frames: &[Image<P>],
    size: Option<(usize, usize)>,
    message: Option<&str>,
) -> Result<Image<P>>
where
    P: Pixel + Send + Sync,
    f32: From<<P as Pixel>::Subpixel>,
    <P as Pixel>::Subpixel: Clamp<f32>,
{
    let frames: Vec<_> = frames
        .iter()
        .map(|f| ref_image_to_array3(f).mapv(f32::from))
        .collect();
    let merged = merge_arrays(mappings, &frames[..], size.map(|(w, h)| (h, w)), message)?;
    Ok(array3_to_image(merged.mapv(<P as Pixel>::Subpixel::clamp)))
}

/// Merge frames using simple linear blending
/// If size (height, width) is specified, that will be used as the canvas size,
/// otherwise, find smallest canvas size that fits all warps.
#[pyfunction]
#[pyo3(
    name = "merge_arrays",
    signature = (mappings, frames, size=None)
)]
pub fn merge_arrays_py<'py>(
    py: Python<'py>,
    mappings: Vec<Mapping>,
    frames: &Bound<'py, PyList>,
    size: Option<(usize, usize)>,
) -> Result<Bound<'py, PyArray3<f32>>> {
    let frames: Vec<_> = frames.extract()?;
    let frames: Vec<Array3<f32>> = frames
        .iter()
        .map(pyarray_to_im_bridge::<f32>)
        .collect::<Result<Vec<_>, _>>()?;

    let merged = merge_arrays(&mappings, &frames, size, None)?;

    Ok(merged.to_pyarray(py))
}

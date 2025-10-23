use std::ops::DivAssign;

use anyhow::{anyhow, Result};
use clap::ValueEnum;
use conv::ValueInto;
use image::Pixel;
use imageproc::definitions::{Clamp, Image};
use itertools::{chain, multizip, Itertools};
use ndarray::{
    array, concatenate, s, stack, Array, Array1, Array2, Array3, ArrayBase, ArrayD, Axis,
    Dimension, Ix3, RawData,
};
use ndarray_interp::interp1d::{cubic_spline::CubicSpline, Interp1DBuilder, Linear};
use ndarray_linalg::solve::Inverse;
use numpy::{Ix2, PyArray1, PyArray2, PyArray3, PyArrayMethods, ToPyArray};
use photoncube::transforms::{array3_to_image, ref_image_to_array3};
use pyo3::{prelude::*, types::PyType};
use strum::{EnumCount, VariantArray};
use strum_macros::Display;

use crate::{
    blend::sample_array3_into,
    bridge::{pyarray_cast, pyarray_to_im_bridge},
};

#[pyclass(eq, eq_int, ord)]
#[derive(
    Copy,
    Clone,
    Debug,
    Display,
    ValueEnum,
    PartialEq,
    PartialOrd,
    EnumCount,
    VariantArray,
    Hash,
    Eq,
    Ord,
)]
pub enum TransformationType {
    Unknown,       // Transformation type unknown
    Identity,      // NoOP transform
    Translational, // Shift in x and y
    Homothety,     //  + global scaling
    Similarity,    //  + rotation
    Affine,        //  + sheer and independent x/y scaling
    Projective,    // Full control over every corner
    OpticalFlow,   // Non-parametric motion model
}

#[pymethods]
impl TransformationType {
    /// Get all variants of the `TransformationType` enum.
    #[staticmethod]
    pub fn variants() -> Vec<TransformationType> {
        Self::VARIANTS.to_vec()
    }

    /// Get transform type from it's string repr, options are: `["unknown", "identity",
    /// "translational", "homothety", "similarity", "affine", "projective", "opticalflow"]`.
    #[staticmethod]
    #[pyo3(name = "from_str", signature = (name))]
    pub fn from_str_py(name: &str) -> PyResult<Self> {
        Self::from_str(name, true).map_err(|_| {
            anyhow!(
                "Invalid variant: Expected one of {:?}, got {:}",
                TransformationType::VARIANTS.to_vec(),
                name
            )
            .into()
        })
    }

    /// Fetch string representation of transform type.
    pub fn to_str(&self) -> String {
        self.to_string()
    }
}

#[pyclass]
#[derive(Debug, Clone)]
pub struct Mapping {
    pub mat: ArrayD<f32>,
    pub kind: TransformationType,
    _size: Option<(usize, usize)>,
}

// Note: Methods in this `impl` block are _not_ exposed to python
impl Mapping {
    /// Create a mapping object from a matrix, mapping type, and potential size.
    /// The matrix is expected to be a 3x3 for parametric mappings, and a HW2 for optical flow.
    pub fn new(mat: ArrayD<f32>, kind: TransformationType, size: Option<(usize, usize)>) -> Self {
        Self {
            mat,
            kind,
            _size: size,
        }
    }

    /// Parameterization that always uses 9 parameters with some being 0.
    /// This allows for a fast `from_params` which reshapes the 9 params into a 3x3, enforces constraints,
    /// then adds the identity to it.
    ///
    /// Since this scheme is over-parameterized, some parameters need to be zero, and others might need more
    /// to be further processed.
    ///
    /// For parameters `p1` to `p9`, only the following are expected to be non-zero:
    ///   - For translation: `[p3, p6]`.
    ///   - For homothety: `[p1, p3, p5, p6]`, with a constraint on `p1` and `p5`.
    ///   - For similarity: `[p1, p2, p3, p4, p5, p6]`, with a constraint on `p2` and `p4`.
    ///   - For affine: `[p1, p2, p3, p4, p5, p6]`.
    ///   - For homography: `[p1, p2, p3, p4, p5, p6, p7, p8]`.
    ///
    /// Additional Constraints:
    ///   - For a homothety, we set `p1'=p1+p5` and `p5=p1+p5`
    ///   - For a similarity, we set `p2'=p4-p2` and `p2=p4-p2`
    ///
    /// This function will directly modify the passed in parameters and by applying any constraints.
    pub fn from_fast_params_unchecked(
        params: &mut Array1<f32>,
        kind: TransformationType,
        size: Option<(usize, usize)>,
    ) -> Result<Self> {
        match kind {
            TransformationType::Identity => {
                debug_assert!(params.iter().all(|&v| v == 0.0));
                Self::identity(Some(kind), size)
            },
            TransformationType::Translational
            | TransformationType::Homothety
            | TransformationType::Similarity
            | TransformationType::Affine
            | TransformationType::Projective => {
                debug_assert!(
                    if kind == TransformationType::Translational {
                        params.len() == 9 &&
                        params[0] == 0.0 &&
                        params[1] == 0.0 &&
                        params[3] == 0.0 &&
                        params[4] == 0.0 &&
                        params[6] == 0.0 &&
                        params[7] == 0.0 &&
                        params[8] == 0.0
                    } else {true}
                );
                debug_assert!(
                    if kind == TransformationType::Homothety {
                        params.len() == 9 &&
                        params[1] == 0.0 &&
                        params[3] == 0.0 &&
                        params[6] == 0.0 &&
                        params[7] == 0.0 &&
                        params[8] == 0.0
                    } else {true}
                );
                debug_assert!(
                    if kind == TransformationType::Similarity || kind == TransformationType::Affine {
                        params.len() == 9 &&
                        params[6] == 0.0 &&
                        params[7] == 0.0 &&
                        params[8] == 0.0
                    } else {true}
                );
                debug_assert!(
                    if kind == TransformationType::Projective {
                        params.len() == 9 &&
                        params[8] == 0.0
                    } else {true}
                );
                
                if kind == TransformationType::Homothety {
                    let p = params[0] + params[4];
                    params[0] = p;
                    params[4] = p;
                } else if kind == TransformationType::Similarity {
                    let p = params[3] - params[1];
                    params[3] = p;
                    params[1] = p;
                }

                let mat = Array2::eye(3) + params.to_shape((3, 3))?;

                if kind == TransformationType::Homothety {
                    params[4] = 0.0;
                } else if kind == TransformationType::Similarity {
                    params[3] = 0.0;
                }

                Ok(Self::new(mat.into_dyn(), kind, size))
            }
            TransformationType::OpticalFlow if size.is_some() => {
                unimplemented!()
            },
            _ => Err(anyhow!("Cannot create mapping of unknown mapping type or an optical flow mapping without a size."))
        }
    }

    pub fn to_fast_params_unchecked(&self) -> Result<Array1<f32>> {
        if self.kind == TransformationType::OpticalFlow {
            unimplemented!()
        }
        let params = -Array2::<f32>::eye(3) + self.mat.view().into_dimensionality::<Ix2>()?;
        Ok(params.into_flat())
    }

    /// Set size of area upon which the mapping can act.   
    pub fn with_size(mut self, size: (usize, usize)) -> Self {
        self._size = Some(size);
        self
    }

    /// Given a size, compute the location of the corners once warped.
    pub fn corners(&self, size: (usize, usize)) -> Result<Array2<f32>> {
        let (w, h) = size;
        let corners = array![[0, 0], [w, 0], [w, h], [0, h]];
        self.inverse()?.warp_indices(&corners)
    }

    /// Given a size, return the extent of the warped size as tuple of min and max (x, y) coordinates.
    pub fn extent(&self, size: (usize, usize)) -> Result<(Array1<f32>, Array1<f32>)> {
        let corners = self.corners(size)?;
        let min_coords = corners.map_axis(Axis(0), |view| {
            view.iter().fold(f32::INFINITY, |a, b| a.min(*b))
        });
        let max_coords = corners.map_axis(Axis(0), |view| {
            view.iter().fold(-f32::INFINITY, |a, b| a.max(*b))
        });
        Ok((min_coords, max_coords))
    }

    pub fn maximum_extent(
        maps: &[Self],
        sizes: &[(usize, usize)],
    ) -> Result<(Array1<f32>, Array1<f32>)> {
        // We detect which is longer and cycle the other one.
        let (min_coords, max_coords): (Vec<_>, Vec<_>) = if maps.len() >= sizes.len() {
            maps.iter()
                .zip(sizes.iter().cycle())
                .map(|(m, s)| m.extent(*s))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip()
        } else {
            sizes
                .iter()
                .zip(maps.iter().cycle())
                .map(|(s, m)| m.extent(*s))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip()
        };

        let min_coords: Vec<_> = min_coords.iter().map(|arr| arr.view()).collect();
        let min_coords = stack(Axis(0), &min_coords[..])
            .unwrap()
            .map_axis(Axis(0), |view| {
                view.iter().fold(f32::INFINITY, |a, b| a.min(*b))
            });

        let max_coords: Vec<_> = max_coords.iter().map(|arr| arr.view()).collect();
        let max_coords = stack(Axis(0), &max_coords[..])
            .unwrap()
            .map_axis(Axis(0), |view| {
                view.iter().fold(-f32::INFINITY, |a, b| a.max(*b))
            });

        let extent = max_coords - &min_coords;
        Ok((extent, min_coords))
    }

    /// Get points that lie on grid of shape `size`.
    pub fn grid_points(size: (usize, usize)) -> Array2<usize> {
        let (h, w) = size;
        Array::from_shape_fn((h * w, 2), |(i, j)| if j == 0 { i % w } else { i / w })
    }

    /// Warp points that are on grid lines based on mapping.
    /// This is faster than warping any (x, y) point as we can directly use values
    /// from the optical flow map to warp these points as opposed to bi-linearly sampling it.
    /// For other mapping types it is equivalent.  
    pub fn warp_indices(&self, indices: &Array2<usize>) -> Result<Array2<f32>> {
        let num_points = indices.len_of(Axis(0));

        match self.kind {
            TransformationType::Unknown => {
                Err(anyhow!("Cannot warp points using unknown mapping type."))
            }
            TransformationType::Identity => Ok(indices.mapv(|v| v as f32)),
            TransformationType::Translational
            | TransformationType::Homothety
            | TransformationType::Similarity
            | TransformationType::Affine
            | TransformationType::Projective => {
                let points = indices.mapv(|v| v as f32);
                let points = concatenate![Axis(1), points, Array2::ones((num_points, 1))];

                let mut warped_points: Array2<f32> = self
                    .mat
                    .view()
                    .into_dimensionality::<Ix2>()?
                    .dot(&points.t());
                let d = warped_points.index_axis(Axis(0), 2).mapv(|v| v.max(1e-8));
                warped_points.div_assign(&d);

                Ok(warped_points.t().slice(s![.., ..2]).to_owned())
            }
            TransformationType::OpticalFlow => {
                let mut points = indices.mapv(|v| v as f32);
                let (ii, jj) = indices
                    .columns()
                    .into_iter()
                    .collect_tuple()
                    .expect("Points should be of shape Nx2");
                let flow = self.mat.view().into_dimensionality::<Ix3>()?;
                let (h, w, _c) = flow.dim();

                multizip((points.axis_iter_mut(Axis(0)), ii, jj)).for_each(
                    |(mut point, &i, &j)| {
                        if (i < w) && (j < h) {
                            point += &flow.slice(s![j, i, ..]);
                        }
                    },
                );
                Ok(points)
            }
        }
    }

    pub fn warp_points(&self, points: &Array2<f32>) -> Result<Array2<f32>> {
        let num_points = points.len_of(Axis(0));

        match self.kind {
            TransformationType::Unknown => {
                Err(anyhow!("Cannot warp points using unknown mapping type."))
            }
            TransformationType::Identity => Ok(points.clone()),
            TransformationType::Translational
            | TransformationType::Homothety
            | TransformationType::Similarity
            | TransformationType::Affine
            | TransformationType::Projective => {
                let points = concatenate![Axis(1), points.clone(), Array2::ones((num_points, 1))];

                let mut warped_points: Array2<f32> = self
                    .mat
                    .view()
                    .into_dimensionality::<Ix2>()?
                    .dot(&points.t());
                let d = warped_points.index_axis(Axis(0), 2).mapv(|v| v.max(1e-8));
                warped_points.div_assign(&d);

                Ok(warped_points.t().slice(s![.., ..2]).to_owned())
            }
            TransformationType::OpticalFlow => {
                // Sample flow map using `sample_array3_into` to get flow for non-grid points
                let mut sampled_flow = Array2::zeros((num_points, 2));
                let mut valid = Array2::from_elem(self.size().unwrap(), false);
                sample_array3_into(
                    &self.mat.view().into_dimensionality()?,
                    &mut sampled_flow,
                    &mut valid,
                    points,
                    None,
                    None,
                )?;
                Ok(points + sampled_flow)
            }
        }
    }

    pub fn warp_image<P>(
        &self,
        data: &Image<P>,
        out_size: (usize, usize),
        background: Option<P>,
    ) -> Result<Image<P>>
    where
        P: Pixel,
        <P as Pixel>::Subpixel:
            num_traits::Zero + Clone + Copy + ValueInto<f32> + Send + Sync + Clamp<f32>,
        f32: From<<P as Pixel>::Subpixel>,
    {
        let arr = ref_image_to_array3(data);
        let background = background.map(|v| Array1::from_iter(v.channels().to_owned()));
        let (out, _) = self.warp_array3(&arr, out_size, background)?;
        Ok(array3_to_image(out))
    }

    pub fn warp_array3<S, T>(
        &self,
        data: &ArrayBase<S, Ix3>,
        out_size: (usize, usize),
        background: Option<Array1<T>>,
    ) -> Result<(Array3<T>, Array2<bool>)>
    where
        S: RawData<Elem = T> + ndarray::Data,
        T: num_traits::Zero + Clone + Copy + ValueInto<f32> + Send + Sync + Clamp<f32>,
        f32: From<T>,
    {
        let (h, w) = out_size;
        let (_, _, c) = data.dim();
        let mut out = Array3::zeros((h, w, c));
        let mut valid = Array2::from_elem((h, w), false);

        // Points is a Nx2 array of xy pairs
        let points = Self::grid_points(out_size);

        self.warp_array3_into(data, &mut out, &mut valid, &points, background, None)?;
        Ok((out, valid))
    }

    #[allow(clippy::type_complexity)]
    pub fn warp_array3_into<T, S1, S2, S3, D1, D2>(
        &self,
        data: &ArrayBase<S1, Ix3>,
        out: &mut ArrayBase<S2, D1>,
        valid: &mut ArrayBase<S3, D2>,
        points: &Array2<usize>,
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
        let warped_points = self.warp_indices(points)?;
        sample_array3_into(data, out, valid, &warped_points, background, func)
    }
}

// Note: Methods in this `impl` block are exposed to python
#[pymethods]
impl Mapping {
    /// Create a mapping object from a matrix and mapping type.
    /// The matrix is expected to be a 3x3 for parametric mappings, and a HW2 for optical flow.
    #[classmethod]
    #[pyo3(
        name = "from_matrix",
        signature = (mat, kind, size)
    )]
    pub fn from_matrix_py(
        _: &Bound<'_, PyType>,
        mat: &Bound<'_, PyAny>,
        kind: TransformationType,
        size: Option<(usize, usize)>,
    ) -> Result<Self> {
        Ok(Self::new(
            pyarray_cast(mat)?.to_owned_array().into_dimensionality()?,
            kind,
            size,
        ))
    }

    /// Given a list of transform parameters, return the Mapping that would transform a
    /// source point to its destination. The type of mapping depends on the number of params (DoF).
    /// This method is correct, and the standard way to parameterize these mappings,
    /// yet it is slow as there's a conversion from a `Vec<f32>`.
    #[staticmethod]
    #[pyo3(signature = (params, size))]
    pub fn from_standard_params(params: Vec<f32>, size: Option<(usize, usize)>) -> Result<Self> {
        let (full_params, kind) = match &params[..] {
            // Identity
            [] => (
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                TransformationType::Identity,
            ),

            // Translation
            [dx, dy] => (
                vec![1.0, 0.0, *dx, 0.0, 1.0, *dy, 0.0, 0.0, 1.0],
                TransformationType::Translational,
            ),

            // Homothety
            [dx, dy, k] => (
                vec![1.0 + k, 0.0, *dx, 0.0, 1.0 + k, *dy, 0.0, 0.0, 1.0],
                TransformationType::Homothety,
            ),

            // Similarity
            [dx, dy, a, b] => (
                vec![1.0 + a, -b, *dx, *b, 1.0 + a, *dy, 0.0, 0.0, 1.0],
                TransformationType::Similarity,
            ),

            // Affine
            [p1, p2, p3, p4, p5, p6] => (
                vec![*p1 + 1.0, *p3, *p5, *p2, *p4 + 1.0, *p6, 0.0, 0.0, 1.0],
                TransformationType::Affine,
            ),

            // Projective
            [p1, p2, p3, p4, p5, p6, p7, p8] => (
                vec![*p1 + 1.0, *p3, *p5, *p2, *p4 + 1.0, *p6, *p7, *p8, 1.0],
                TransformationType::Projective,
            ),

            _ => {
                // Assume Optical Flow if there's an even number of params and size is correct
                if let Some((h, w)) = size {
                    if params.len() == h * w * 2 {
                        return Ok(Self::new(
                            Array3::from_shape_vec((h, w, 2), params)?.into_dyn(),
                            TransformationType::OpticalFlow,
                            size,
                        ));
                    }
                    return Err(anyhow!("Unexpected number of parameters!"));
                }
                return Err(anyhow!(
                    "Size must be specified for an optical flow mapping!"
                ));
            }
        };

        let mat = Array2::from_shape_vec((3, 3), full_params).unwrap();
        Ok(Self::new(mat.into_dyn(), kind, size))
    }

    /// Get minimum number of parameters that describe the Mapping.
    /// This method is correct, and the standard way to parameterize these mappings,
    /// yet it is slow as there's a conversion to a `Vec<f32>`.
    #[pyo3(signature = ())]
    pub fn to_standard_params(&self) -> Result<Vec<f32>> {
        let p = self.mat.clone().into_iter().collect_vec();

        let mut params = match &self.kind {
            TransformationType::Identity => vec![],
            TransformationType::Translational => vec![p[2], p[5]],
            TransformationType::Homothety => vec![p[2], p[5], p[0] - 1.0],
            TransformationType::Similarity => vec![p[2], p[5], p[0] - 1.0, p[3]],
            TransformationType::Affine => vec![p[0] - 1.0, p[3], p[1], p[4] - 1.0, p[2], p[5]],
            TransformationType::Projective => {
                vec![p[0] - 1.0, p[3], p[1], p[4] - 1.0, p[2], p[5], p[6], p[7]]
            }
            TransformationType::OpticalFlow => unimplemented!(),
            TransformationType::Unknown => {
                return Err(anyhow!("Transformation cannot be unknown!"))
            }
        };

        if self.kind != TransformationType::OpticalFlow {
            params.iter_mut().for_each(|v| *v /= p.last().unwrap());
        }
        Ok(p)
    }

    /// Return a purely scaling (affine) Mapping.
    #[staticmethod]
    #[pyo3(signature = (x, y))]
    pub fn from_scale(x: f32, y: f32) -> Self {
        let params = vec![x, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 1.0];
        let mat = Array2::from_shape_vec((3, 3), params).unwrap();
        Self::new(mat.into_dyn(), TransformationType::Affine, None)
    }

    /// Return a purely translational Mapping from an x/y shift.
    #[staticmethod]
    #[pyo3(signature = (x, y))]
    pub fn from_shift(x: f32, y: f32) -> Self {
        let params = vec![1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0];
        let mat = Array2::from_shape_vec((3, 3), params).unwrap();
        Self::new(mat.into_dyn(), TransformationType::Translational, None)
    }

    /// Return a purely translational Mapping from an offset array.
    #[staticmethod]
    #[pyo3(signature = (offset))]
    pub fn from_offset(offset: Vec<f32>) -> Result<Self> {
        let [x, y] = offset[..] else {
            return Err(anyhow!("Offset must be of length 2."));
        };
        Ok(Self::from_shift(x, y))
    }

    /// Return an identity Mapping with specified kind.
    #[staticmethod]
    #[pyo3(signature = (kind=None, size=None))]
    pub fn identity(
        kind: Option<TransformationType>,
        size: Option<(usize, usize)>,
    ) -> Result<Self> {
        let kind = kind.unwrap_or(TransformationType::Identity);
        if kind == TransformationType::OpticalFlow {
            if let Some((h, w)) = size {
                Ok(Self::new(Array3::zeros((h, w, 2)).into_dyn(), kind, size))
            } else {
                Err(anyhow!(
                    "Size must be specified for an optical flow mapping!"
                ))
            }
        } else {
            Ok(Self::new(Array2::eye(3).into_dyn(), kind, size))
        }
    }

    /// Get span of area upon which the mapping can act, for instance this corresponds to the
    /// (height, width) of the optical flow map, while it may not be defined for a translational map.   
    pub fn size(&self) -> Option<(usize, usize)> {
        self._size
            .or(if self.kind == TransformationType::OpticalFlow {
                Some((self.mat.len_of(Axis(0)), self.mat.len_of(Axis(1))))
            } else {
                None
            })
    }

    /// Get maximum extent of a collection of warps and theirs sizes.
    /// Sizes are expected to be (x, y) pairs, _not_ (h, w)/(y, x). Similarly extent will be (x, y).
    /// Maps and Sizes might be different lengths:
    ///     - Maybe all warps operate on a single size
    ///     - If warps are the same, this is just max size
    /// Returns an extent (max width, max height) and offset warp.
    #[allow(clippy::type_complexity)]
    #[staticmethod]
    #[pyo3(
        name = "maximum_extent",
        signature = (maps, sizes)
    )]
    pub fn maximum_extent_py(
        py: Python<'_>,
        maps: Vec<Self>,
        sizes: Vec<(usize, usize)>,
    ) -> PyResult<(Bound<'_, PyArray1<f32>>, Bound<'_, PyArray1<f32>>)> {
        let (extent, offset) = Self::maximum_extent(&maps, &sizes)?;
        Ok((extent.to_pyarray(py), offset.to_pyarray(py)))
    }

    /// Interpolate a list of Mappings and query a single point.
    /// Ex: Mapping.interpolate_scalar(
    ///         [0, 1],
    ///         [Mapping.identity(), Mapping.shift(10, 20)],
    ///         0.5
    ///     ) == Mapping.shift(5, 10)
    /// See `interpolate_array` for more.
    #[staticmethod]
    #[pyo3(signature = (ts, maps, query))]
    pub fn interpolate_scalar(ts: Vec<f32>, maps: Vec<Self>, query: f32) -> Result<Self> {
        Self::interpolate_array(ts, maps, vec![query]).map(|v| v.into_iter().nth(0).unwrap())
    }

    /// Interpolate a list of Mappings and query multiple points.
    /// This defaults to performing a cubic spline interpolation of the warp params, and
    /// falls back to linear interpolation if not enough data points are known (<2).
    #[staticmethod]
    #[pyo3(signature = (ts, maps, query))]
    pub fn interpolate_array(ts: Vec<f32>, maps: Vec<Self>, query: Vec<f32>) -> Result<Vec<Self>> {
        let [kind] = maps.iter().map(|m| m.kind).unique().collect_vec()[..] else {
            return Err(anyhow!("All mappings must be of same type!"));
        };

        let [size] = maps.iter().map(|m| m.size()).unique().collect_vec()[..] else {
            return Err(anyhow!("All mappings must be of same size!"));
        };

        let mats: Vec<_> = maps.iter().map(|m| m.mat.view()).collect();
        let params = concatenate(Axis(0), &mats[..])?;

        let interp_params = if maps.len() > 2 {
            let interpolator = Interp1DBuilder::new(params)
                .x(Array1::from_vec(ts))
                .strategy(CubicSpline::new())
                .build()
                .unwrap();
            interpolator.interp_array(&Array1::from_vec(query)).unwrap()
        } else {
            let interpolator = Interp1DBuilder::new(params)
                .x(Array1::from_vec(ts))
                .strategy(Linear::new())
                .build()
                .unwrap();
            interpolator.interp_array(&Array1::from_vec(query)).unwrap()
        };

        Ok(interp_params
            .axis_iter(Axis(0))
            .map(|p| Self::new(p.into_dyn().to_owned(), kind, size))
            .collect())
    }

    /// Compose/accumulate all pairwise mappings together.
    /// This adds in an identity warp to the start to have one warp per frame.
    #[staticmethod]
    #[pyo3(signature = (mappings))]
    pub fn accumulate(mappings: Vec<Self>) -> Vec<Self> {
        chain([Mapping::identity(None, None).unwrap()], mappings)
            .scan(Mapping::identity(None, None).unwrap(), |acc, x| {
                *acc = acc.compose_with(&x).unwrap();
                Some(acc.clone())
            })
            .collect()
    }

    /// Apply wrt correction such that the wrt warp becomes the identity.
    #[staticmethod]
    #[pyo3(signature = (mappings, wrt_map))]
    pub fn with_respect_to(mappings: Vec<Self>, wrt_map: Self) -> Result<Vec<Self>> {
        let wrt_inv = wrt_map.inverse()?;
        Ok(mappings
            .iter()
            .map(|m| wrt_inv.compose_with(m).unwrap())
            .collect())
    }

    /// Apply wrt correction such that the interpolated warp at the
    /// normalized [0, 1] wrt_idx becomes the identity.
    #[staticmethod]
    #[pyo3(signature = (mappings, wrt_idx))]
    pub fn with_respect_to_idx(mappings: Vec<Self>, wrt_idx: f32) -> Result<Vec<Self>> {
        let wrt_map = Mapping::interpolate_scalar(
            Array::linspace(0.0, 1.0, mappings.len()).to_vec(),
            mappings.to_owned(),
            wrt_idx,
        )?;
        Self::with_respect_to(mappings, wrt_map)
    }

    /// Compose/accumulate all pairwise mappings together and apply wrt_idx correction
    /// such that the warp of the frame at the normalized [0, 1] wrt index is the identity.
    /// This effectively accumulates the warps, interpolates them to find the
    /// wrp mapping and then uses `with_respect_to_idx` to undo wrt mapping.
    #[staticmethod]
    #[pyo3(signature = (mappings, wrt_idx))]
    pub fn accumulate_wrt_idx(mappings: Vec<Self>, wrt_idx: f32) -> Result<Vec<Self>> {
        let mappings = Self::accumulate(mappings);
        let wrt_map = Mapping::interpolate_scalar(
            Array::linspace(0.0, 1.0, mappings.len()).to_vec(),
            mappings.to_owned(),
            wrt_idx,
        )?;
        Self::with_respect_to(mappings, wrt_map)
    }

    /// Invert the mapping by creating new mapping with inverse matrix.
    #[pyo3(signature = ())]
    pub fn inverse(&self) -> Result<Self> {
        match self.kind {
            TransformationType::Unknown => Err(anyhow!("Cannot invert unknown mapping type.")),
            TransformationType::Identity => Ok(self.clone()),
            TransformationType::Translational
            | TransformationType::Homothety
            | TransformationType::Similarity
            | TransformationType::Affine
            | TransformationType::Projective => Ok(Self {
                mat: self
                    .mat
                    .view()
                    .into_dimensionality::<Ix2>()?
                    .inv()?
                    .into_dyn(),
                kind: self.kind,
                _size: self._size,
            }),
            TransformationType::OpticalFlow => Ok(Self {
                mat: -self.mat.clone(),
                kind: self.kind,
                _size: self._size,
            }),
        }
    }

    /// Convert any mapping into an non-parametric one
    #[pyo3(signature = ())]
    pub fn to_opticalflow(&self) -> Result<Self> {
        if self.kind == TransformationType::OpticalFlow {
            return Ok(self.clone());
        }
        if let Some(size) = self.size() {
            let (h, w) = size;
            let indices = Self::grid_points(size);
            let flow = self.warp_indices(&indices)? - indices.mapv(|v| v as f32);
            Ok(Self::new(
                flow.into_shape_clone((h, w, 2))?.into_dyn(),
                TransformationType::OpticalFlow,
                Some(size),
            ))
        } else {
            Err(anyhow!(
                "Size must be specified for an optical flow mapping!"
            ))
        }
    }

    /// Upgrade type of warp if it's not unknown,
    /// i.e: `Identity -> Translational -> Homothety -> Similarity -> Affine -> Projective -> OpticalFlow`
    /// Throws error if the requested kind is of unknown type.
    #[pyo3(signature = ())]
    pub fn upgrade(&self) -> Result<Self> {
        let idx = TransformationType::VARIANTS
            .iter()
            .position(|k| *k == self.kind)
            .unwrap();

        let kind = TransformationType::VARIANTS[(idx + 1).min(TransformationType::COUNT - 1)];
        self.upgrade_to(kind)
    }

    /// Upgrade type of warp to target.
    /// Throws error if the requested kind is a downgrade or of unknown type.
    #[pyo3(signature = (kind))]
    pub fn upgrade_to(&self, kind: TransformationType) -> Result<Self> {
        if self.kind == TransformationType::Unknown || kind == TransformationType::Unknown {
            Err(anyhow!(
                "Cannot upgrade to/from unknown transformation type!"
            ))
        } else if kind < self.kind {
            Err(anyhow!(
                "Cannot upgrade a {} transformation to a {}!",
                self.kind.to_str(),
                kind.to_str()
            ))
        } else if self.kind == kind {
            Ok(self.clone())
        } else if kind == TransformationType::OpticalFlow {
            if self.size().is_none() {
                return Err(anyhow!(
                    "Size must be specified for an optical flow mapping!"
                ));
            }
            Self::new(self.mat.clone(), self.kind, self.size()).to_opticalflow()
        } else {
            Ok(Self::new(self.mat.clone(), kind, self.size()))
        }
    }

    /// Compose with another mapping. First apply other mapping then `self`.
    #[pyo3(signature = (other))]
    pub fn compose_with(&self, other: &Self) -> Result<Self> {
        let (kind, size) = *[(self.kind, self.size()), (other.kind, other.size())]
            .iter()
            .max_by_key(|(k, _)| k)
            .unwrap();
        let current = self.upgrade_to(kind)?;
        let other = other.upgrade_to(kind)?;

        if kind == TransformationType::OpticalFlow {
            Ok(Self {
                mat: current.mat + other.mat,
                kind,
                _size: size,
            })
        } else {
            Ok(Self {
                mat: current
                    .mat
                    .into_dimensionality::<Ix2>()?
                    .dot(&other.mat.into_dimensionality::<Ix2>()?)
                    .into_dyn()
                    .to_owned(),
                kind,
                _size: size,
            })
        }
    }

    /// Shift mapping and keep it's kind intact.
    #[pyo3(signature = (x, y))]
    pub fn shift_by(&self, x: f32, y: f32) -> Result<Self> {
        if self.kind == TransformationType::OpticalFlow {
            let mut map = self.clone();
            map.mat = (map.mat.into_dimensionality::<Ix3>()? + array![x, y]).into_dyn();
            Ok(map)
        } else {
            let mut map = self.compose_with(&Self::from_shift(x, y))?;
            map.kind = self.kind;
            Ok(map)
        }
    }

    /// Scale mapping and keep it's kind intact. This enables a mapping to work
    /// for a rescaled image (since the pixel coordinates get changed too).
    #[pyo3(signature = (scale))]
    pub fn scale_by(&self, scale: f32) -> Result<Self> {
        if self.kind == TransformationType::OpticalFlow {
            let mut map = self.clone();
            map.mat *= scale;
            Ok(map)
        } else {
            let inv_scale_map = Self::from_scale(1.0 / scale, 1.0 / scale);
            let scale_map = Self::from_scale(scale, scale);
            let mut map = inv_scale_map.compose_with(self)?.compose_with(&scale_map)?;
            map.kind = self.kind;
            Ok(map)
        }
    }

    /// Warp a set of Nx2 points using the mapping.
    #[pyo3(
        name = "warp_points",
        signature = (points)
    )]
    pub fn warp_points_py<'py>(
        &'py self,
        py: Python<'py>,
        points: &Bound<'_, PyAny>,
    ) -> Result<Bound<'py, PyArray2<f32>>> {
        Ok(self
            .warp_points(
                &pyarray_cast::<f32>(points)?
                    .to_owned_array()
                    .into_dimensionality::<Ix2>()?,
            )?
            .to_pyarray(py))
    }

    /// Get location of corners of an image of shape `size` once warped with `self`.
    #[pyo3(name = "corners", signature = (size))]
    pub fn corners_py<'py>(
        &'py self,
        py: Python<'py>,
        size: (usize, usize),
    ) -> Result<Bound<'py, PyArray2<f32>>> {
        Ok(self.corners(size)?.to_pyarray(py))
    }

    /// Equivalent to getting minimum and maximum x/y coordinates of `corners`.
    /// Returns (min x, min y), (max x, max y)
    #[allow(clippy::type_complexity)]
    #[pyo3(name = "extent", signature = (size))]
    pub fn extent_py<'py>(
        &'py self,
        py: Python<'py>,
        size: (usize, usize),
    ) -> Result<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        let (min, max) = self.extent(size)?;
        Ok((min.to_pyarray(py), max.to_pyarray(py)))
    }

    /// Warp array using mapping into a new buffer of shape `out_size`.
    /// This returns the new buffer along with a mask of which pixels were warped.
    #[pyo3(name = "warp_array", signature = (data, out_size, background))]
    #[allow(clippy::type_complexity)]
    pub fn warp_array_py<'py>(
        &'py self,
        py: Python<'py>,
        data: &Bound<'_, PyAny>,
        out_size: Option<(usize, usize)>,
        background: Option<Vec<f32>>,
    ) -> Result<Bound<'py, PyArray3<f32>>> {
        let data = pyarray_to_im_bridge(data)?;
        let (h, w, c) = data.dim();
        let (out, _valid) = self.warp_array3(
            &data,
            out_size.unwrap_or((h, w)),
            background.map_or(Some(Array1::zeros(c)), |v| Some(Array1::from_vec(v))),
        )?;
        Ok(out.to_pyarray(py))
    }

    #[getter(mat)]
    pub fn mat_getter<'py>(&'py self, py: Python<'py>) -> Result<Py<PyAny>> {
        // See: https://github.com/PyO3/rust-numpy/issues/408
        let py_arr = self.mat.to_pyarray(py).to_owned();
        py_arr
            .getattr("setflags")?
            .call1((false, None::<bool>, None::<bool>))?;
        Ok(py_arr.into())
    }

    #[setter(mat)]
    pub fn mat_setter(&mut self, mat: &Bound<'_, PyAny>) -> Result<()> {
        self.mat = pyarray_cast::<f32>(mat)?.to_owned_array();
        Ok(())
    }

    #[getter(kind)]
    pub fn kind_getter(&self) -> String {
        self.kind.to_string()
    }

    #[setter(kind)]
    pub fn kind_setter(&mut self, kind: &str) -> Result<()> {
        self.kind = TransformationType::from_str_py(kind)?;
        Ok(())
    }

    pub fn __str__(&self) -> Result<String> {
        Ok(format!(
            "Mapping(mat={:6.4}, kind=\"{}\")",
            self.mat, self.kind
        ))
    }

    pub fn __repr__(&self) -> Result<String> {
        self.__str__()
    }
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
#[cfg(test)]
mod test_warps {
    use approx::assert_relative_eq;
    use ndarray::{array, Array2};

    use crate::warps::{Mapping, TransformationType};

    #[test]
    fn test_to_opticalflow() {
        let map = Mapping::from_scale(2.0, 3.0).with_size((4, 3));
        let map = map.to_opticalflow();
        assert!(map.is_ok());

        // println!("{:?}", map.unwrap().mat);
        let expected = array![
            [[0, 0], [1, 0], [2, 0]],
            [[0, 2], [1, 2], [2, 2]],
            [[0, 4], [1, 4], [2, 4]],
            [[0, 6], [1, 6], [2, 6]]
        ]
        .mapv(|v| v as f32);
        assert_relative_eq!(map.unwrap().mat.into_dimensionality().unwrap(), expected);
    }

    #[test]
    fn test_warp_points() {
        let map = Mapping::new(
            array![
                [1.13411823, 4.38092511, 9.315785],
                [1.37351153, 5.27648111, 1.60252762],
                [7.76114426, 9.66312177, 2.61286966]
            ]
            .into_dyn(),
            TransformationType::Projective,
            None,
        );
        // Homography
        let point = array![[0, 0]];
        let warped = map.warp_indices(&point);
        assert!(warped.is_ok());
        assert_relative_eq!(warped.unwrap(), array![[3.56534624, 0.61332092]]);

        let point = array![[1.5, 1.5]];
        let warped = map.warp_points(&point);
        assert!(warped.is_ok());
        assert_relative_eq!(warped.unwrap(), array![[0.61178426, 0.40270647]]);

        // Optical Flow
        let map = map.with_size((10, 10)).to_opticalflow().unwrap();
        let point = array![[0, 0]];
        let warped = map.warp_indices(&point);
        assert!(warped.is_ok());
        assert_relative_eq!(warped.unwrap(), array![[3.56534624, 0.61332092]]);
    }

    #[test]
    fn test_upgrade() {
        let map = Mapping::new(Array2::eye(3).into_dyn(), TransformationType::Unknown, None);
        assert!(map.upgrade().is_err());

        let mut map = Mapping::identity(None, Some((5, 6))).unwrap();
        assert!(map.kind == TransformationType::Identity);

        map = map.upgrade().unwrap();
        assert!(map.kind == TransformationType::Translational);
        map = map.upgrade().unwrap();
        assert!(map.kind == TransformationType::Homothety);
        map = map.upgrade().unwrap();
        assert!(map.kind == TransformationType::Similarity);
        map = map.upgrade().unwrap();
        assert!(map.kind == TransformationType::Affine);
        map = map.upgrade().unwrap();
        assert!(map.kind == TransformationType::Projective);
        map = map.upgrade().unwrap();
        assert!(map.kind == TransformationType::OpticalFlow);
        map = map.upgrade().unwrap();
        assert!(map.kind == TransformationType::OpticalFlow);
    }
}

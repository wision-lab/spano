use anyhow::anyhow;
use ndarray::{Array3, Axis};
use numpy::{Element, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;

pub fn pyarray_cast<'py, T: Element>(
    im: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    // See <https://github.com/PyO3/rust-numpy/issues/246>
    let im = if let Ok(im) = im.downcast::<PyArrayDyn<f64>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<f32>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<i64>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<i32>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<i16>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<i8>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<u64>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<u32>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<u16>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<u8>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyArrayDyn<bool>>() {
        im.cast::<T>(im.is_fortran_contiguous())?
    } else if let Ok(im) = im.downcast::<PyUntypedArray>() {
        return Err(anyhow!("Array dtype not understood, expected one of [f64, f32, i64, i32, i16, i8, u64, u32, u16, u8, bool], got {}", im.dtype()).into());
    } else {
        return Err(anyhow!("Input cannot be understood as valid array.").into());
    };
    Ok(im)
}

pub fn pyarray_to_im_bridge<T: Element>(im: &Bound<'_, PyAny>) -> PyResult<Array3<T>> {
    let im = pyarray_cast(im)?.to_owned_array();
    let im = match im.ndim() {
        2 => im.insert_axis(Axis(2)),
        3 => im,
        _ => {
            return Err(anyhow!(
                "Expected image with 2 or 3 dimensions, stored as HWC. Got {:} dims.",
                im.ndim(),
            )
            .into())
        }
    }
    .into_dimensionality()
    .map_err(|e| anyhow!(e))?;
    Ok(im)
}

//! Runtime trace re-exports from `cauldrun-core` extended with the zero-allocation live
//! hardware-counter roofline profiler ([`roofline`]).
#![forbid(unsafe_code)]

pub mod roofline;

pub use cauldrun_core::trace::*;
pub use roofline::{
    HardwareUnit, RooflineBound, RooflineConfig, RooflineKernelSummary, RooflineRecorder,
    RooflineReport, RooflineSample, RooflineSampleMetrics, RooflineScope,
};

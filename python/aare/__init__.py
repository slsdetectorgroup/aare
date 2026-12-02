# SPDX-License-Identifier: MPL-2.0
# Make the compiled classes that live in _aare available from aare.
from . import _aare

from . import transform
from . import experimental

from ._aare import (
    FastPedestal_d,
    FastPedestal_f,
    FastPedestal_i16,
    Pedestal_d,
    Pedestal_f,
    Pedestal_i16,
    ClusterFinderImpl_Cluster3x3i,
    VarClusterFinder,
    VarClusterHits,
)
from ._aare import (
    File,
    JungfrauDataFile,
    RawMasterFile,
    RawSubFile,
)
from ._aare import DetectorType, FrameDiscardPolicy, ReadoutMode
from ._aare import hitmap
from ._aare import ROI
from ._aare import GapPixels, ModuleGaps, insert_gap_pixels, gapped_shape
from ._aare import xy
from ._aare import corner 

from ._aare import UDPPortPosition

# from ._aare import ClusterFinderMT, ClusterVectorSink, ClusterFileSink, ClusterVector_i

from ._version import __version__
from .FastPedestal import FastPedestal
from ._aare import read_state_header
from .Pedestal import Pedestal
from .ClusterFinder import ClusterFinderImpl, ClusterVectorSink, ClusterFinderMT, ClusterFileSink, ClusterFinderVectorSink, ClusterFinderFileSink, ClusterFile
from .ClusterVector import ClusterVector
from .Cluster import Cluster

from ._aare import Gaussian, RisingScurve, FallingScurve, Pol1, Pol2, GaussianErfcPlateau, GaussianChargeSharing, GaussianChargeSharingKb
from ._aare import fit
from ._aare import Minimizer
from ._aare import Interpolator
from ._aare import calculate_eta2, calculate_eta3, calculate_cross_eta3, calculate_full_eta2
from ._aare import reduce_to_2x2, reduce_to_3x3

from ._aare import apply_custom_weights

from ._aare import Etai, Etad, Etaf

from .CtbRawFile import CtbRawFile
from .RawFile import RawFile
from .ScanParameters import ScanParameters

from .utils import random_pixels, random_pixel, flat_list, add_colorbar, Timer


from .calibration import *
from ._aare import apply_calibration, count_switching_pixels
from ._aare import calculate_pedestal, calculate_pedestal_float, calculate_pedestal_g0, calculate_pedestal_g0_float

from ._aare import UniformAxis, Histogram1D, Histogram2D, Histogram3D
from .Histogram import Histogram
from ._aare import (
    PedestalTrackingPixelHistogram,
    PixelHistogram,
    PixelHistogram_d,
    PixelHistogram_f,
    PixelHistogram_u8,
    PixelHistogram_u16,
    PixelHistogram_u32,
    PixelHistogram_u64,
)

from . import strixelremap 
from ._aare import block_mean, mean_current_source 

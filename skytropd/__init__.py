# cleaning up namespace - sjs 1.27.22
__version__ = "2.14.0"

# let's only use these modules if the user has installed them
try:
    import xarray as _xarray

    del _xarray
    xarray_installed = True
except ImportError:
    xarray_installed = False

from .metrics import (
    TropD_Metric_EDJ,
    TropD_Metric_OLR,
    TropD_Metric_PE,
    TropD_Metric_PSI,
    TropD_Metric_PSL,
    TropD_Metric_STJ,
    TropD_Metric_TPB,
    TropD_Metric_UAS,
    Shah_2020_GWL,
    Shah_2020_1sigma,
)
from .functions import (
    TropD_Calculate_MaxLat,
    TropD_Calculate_Mon2Season,
    TropD_Calculate_StreamFunction,
    TropD_Calculate_TropopauseHeight,
    TropD_Calculate_ZeroCrossing,
)

__all__ = [
    "__version__",
    "xarray_installed",
    "TropD_Metric_EDJ",
    "TropD_Metric_OLR",
    "TropD_Metric_PE",
    "TropD_Metric_PSI",
    "TropD_Metric_PSL",
    "TropD_Metric_STJ",
    "TropD_Metric_TPB",
    "TropD_Metric_UAS",
    "Shah_2020_GWL",
    "Shah_2020_1sigma",
    "TropD_Calculate_MaxLat",
    "TropD_Calculate_Mon2Season",
    "TropD_Calculate_StreamFunction",
    "TropD_Calculate_TropopauseHeight",
    "TropD_Calculate_ZeroCrossing",
]

if xarray_installed:
    from .xarray_metrics import MetricAccessor as MetricAccessor

    __all__.append("MetricAccessor")

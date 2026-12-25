import numpy as np
import numpy.typing as npt

def zero_crossing(
    field: npt.NDArray[np.float64],
    lat: npt.NDArray[np.float64],
    lat_uncertainty: float = 0.0,
) -> npt.NDArray[np.float64]: ...

def descending_threshold_crossing(
    profile: npt.NDArray[np.float64],
    lat: npt.NDArray[np.float64],
    start_idx: npt.NDArray[np.int32],
    threshold: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

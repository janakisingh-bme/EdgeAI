"""HAR6: reproducible six-channel UCI-HAR benchmark.

Four compact architectures (depthwise-separable CNN, residual squeeze-excitation
CNN, CNN-GRU and dilated TCN), float32 and full-int8 exports, five seeds.

The package is import-light; TensorFlow is imported lazily by the modules that
need it so that data inspection does not initialise a runtime.
"""

import logging
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")

__version__ = "0.1.0"


class _DropBenignConverterFallback(logging.Filter):
    """Hide the known-benign SavedModel fallback for the custom TCN layer.

    The dilated TCN starts from a rank-3 signal input and expands to rank 4
    inside the layer.  The LiteRT SavedModel pre-flight check cannot validate
    that graph, so the converter logs a warning and freezes the Keras model
    instead.  The frozen graph is the one we verify, and it carries the
    expected time-axis dilations.
    """

    _PREFIX = "SavedModel conversion failed. Fallback to freezing Keras model"

    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.getMessage()).startswith(self._PREFIX)


def _configure_logging() -> None:
    logger = logging.getLogger("absl")
    if not any(isinstance(f, _DropBenignConverterFallback) for f in logger.filters):
        logger.addFilter(_DropBenignConverterFallback())

    for pattern in (
        r".*tf\.lite\.Interpreter is deprecated.*",
        r".*Statistics for quantized inputs were expected.*",
        r".*`shuffle=True` was passed.*",
        r".*oneDNN custom operations are on.*",
    ):
        warnings.filterwarnings("ignore", message=pattern)


_configure_logging()

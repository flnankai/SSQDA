"""Encode prediction records returned by the original fitting routines."""
import hashlib
import json


def json_text(obj):
    def to_native(value):
        if hasattr(value,"tolist"):
            return value.tolist()
        raise TypeError(f"Unsupported checkpoint value {type(value)}")
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      default=to_native)


def encode_labels(y, pred):
    import numpy as np
    from common import metrics
    array = np.asarray(pred)
    values = metrics(y, array)
    labels = array.astype(np.int8, copy=False)
    if labels.shape != (10000,):
        raise ValueError("Expected 10,000 test classifications")
    return values, np.packbits(labels).tobytes(), hashlib.sha256(labels.tobytes()).hexdigest()

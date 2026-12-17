import hashlib

import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_paper_raw_trace import verified_pool_rows


def test_jointly_modified_spatial_and_global_rows_fail_payload_parity(tmp_path):
    spatial = np.arange(64, dtype=np.float32).reshape(2, 32)
    global_pool = spatial.reshape(2, 16, 2).mean(axis=1, dtype=np.float32)
    for name, original in (("spatial", spatial), ("global", global_pool)):
        path = tmp_path / f"{name}.npy"
        np.save(path, original)
        metadata = dict(shape=original.shape, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        np.testing.assert_array_equal(verified_pool_rows(path, metadata, [1]), original[[1]])
        changed = original.copy()
        changed[0] += 8
        np.save(path, changed)
        with pytest.raises(ValueError, match="payload digest differs"):
            verified_pool_rows(path, metadata, [1])

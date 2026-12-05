"""Fit-sample fingerprints and estimated results shared by both IRM modes."""

import hashlib

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted


class _IRMResultsMixin:
    @staticmethod
    def _hash_array(arr: np.ndarray, *, dtype: np.dtype | None = None) -> str:
        """Hash the C-order byte stream used by earlier fitted estimators."""
        values = np.asarray(arr)
        digest = hashlib.blake2b(digest_size=16)
        target_dtype = values.dtype if dtype is None else np.dtype(dtype)
        if values.flags.c_contiguous and values.dtype == target_dtype:
            digest.update(values.reshape(-1).view(np.uint8))
        else:
            # Convert strided arrays and compact treatment indicators in chunks.
            with np.nditer(
                values, flags=["external_loop", "buffered", "zerosize_ok", "refs_ok"],
                op_dtypes=target_dtype, casting="unsafe", order="C", buffersize=65536,
            ) as chunks:
                for chunk in chunks:
                    digest.update(np.ascontiguousarray(chunk).view(np.uint8))
        return digest.hexdigest()

    @staticmethod
    def _hash_index(index: pd.Index) -> str:
        """Return the order-sensitive digest of a pandas index."""
        hashed = pd.util.hash_pandas_object(index, index=False).to_numpy(dtype=np.uint64, copy=False)
        return _IRMResultsMixin._hash_array(hashed)

    @property
    def coef(self) -> np.ndarray:
        """Estimated treatment effects."""
        check_is_fitted(self, attributes=["coef_"])
        return self.coef_

    @property
    def se(self) -> np.ndarray:
        """Standard errors of the estimated effects."""
        check_is_fitted(self, attributes=["se_"])
        return self.se_

    @property
    def pvalues(self) -> np.ndarray:
        """Two-sided p-values for the estimated effects."""
        check_is_fitted(self, attributes=["pval_"])
        return self.pval_

    @property
    def summary(self) -> pd.DataFrame:
        """Summary table from the latest estimate."""
        check_is_fitted(self, attributes=["summary_"])
        return self.summary_

    @property
    def orth_signal(self) -> np.ndarray:
        """Cross-fitted orthogonal signal (psi_b)."""
        check_is_fitted(self, attributes=["psi_b_"])
        return self.psi_b_

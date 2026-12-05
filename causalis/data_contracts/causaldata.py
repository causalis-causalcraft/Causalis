"""
Causalis Dataclass for storing Cross-sectional DataFrame and column metadata for causal inference.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pandas as pd
import numpy as np
import pandas.api.types as pdtypes
from typing import Union, List, Optional, Any, ClassVar
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator


_PARALLEL_DUPLICATE_CHECK_MIN_CELLS = 5_000_000
_MAX_DUPLICATE_CHECK_WORKERS = 8


def _frame_from_owned_columns(source: pd.DataFrame, columns: dict) -> pd.DataFrame:
    """Assemble independent columns and preserve metadata from the source frame."""
    frame = pd.DataFrame(columns, index=source.index.copy(), copy=False)
    frame.columns = source.columns.take(source.columns.get_indexer(frame.columns))
    if source.attrs:
        frame.attrs = deepcopy(source.attrs)
    if not source.flags.allows_duplicate_labels:
        frame.flags.allows_duplicate_labels = False
    return frame


class CausalData(BaseModel):
    """
    Container for causal inference datasets.

    Wraps a pandas DataFrame and stores treatment, outcome, optional confounders,
    and optional observation/cluster identifiers. The stored DataFrame is
    restricted to only those columns.
    Uses Pydantic for validation and as a data_contracts contract.

    Attributes
    ----------
    df : pd.DataFrame
        The DataFrame restricted to outcome, treatment, confounder, and identifier columns.
        Used columns cannot contain missing values. Numeric roles must contain
        real, finite values representable within the float64 range.
    treatment_name : str
        Name of the single binary treatment column, when applicable.
    treatment_names : list[str]
        Treatment columns in order. One-hot input takes 2 to 15 columns, with
        exactly one assigned group per row and at least one row per group.
    control_treatment : str, optional
        Required control column for one-hot input. It is ordered first.
    outcome_name : str
        Column name representing the outcome variable.
    confounders_names : List[str]
        Names of the confounder columns (may be empty).
    user_id_name : str, optional
        Column name representing the unique identifier for each observation/user.
    cluster_name : str, optional
        Column containing one-way cluster identifiers. Labels must be non-missing
        and hashable, with at least two observed clusters. Repeated labels and
        singleton clusters are allowed; the original dtype is preserved. This
        column is metadata and is not included in the confounder matrix. Storing
        it does not by itself enable cluster-robust inference in an estimator.

    Notes
    -----
    A scalar ``treatment`` uses exact 0/1 values. For one-hot input, values
    within 1e-12 of 0 or 1 are accepted and stored as int8. The ``treatment``
    accessor returns a Series in the scalar case and an independent DataFrame
    for one-hot input. ``treatments`` always returns an independent DataFrame.
    Validation applies at initialization; the public DataFrame remains mutable.
    Estimator-specific requirements, such as nonempty confounders, fold support,
    learner compatibility, and overlap after fitting, are checked by estimators.
    """
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
        extra="forbid",
    )

    MAX_TREATMENTS: ClassVar[int] = 15
    FLOAT_TOL: ClassVar[float] = 1e-12

    df: pd.DataFrame
    treatment_names: list[str]
    control_treatment: str | None = None
    outcome_name: str = Field(alias="outcome")
    confounders_names: List[str] = Field(alias="confounders", default_factory=list)
    user_id_name: Optional[str] = Field(alias="user_id", default=None)
    cluster_name: Optional[str] = Field(alias="cluster", default=None, strict=True)

    @classmethod
    def from_df(
            cls,
            df: pd.DataFrame,
            treatment: str | None = None,
            outcome: str | None = None,
            confounders: Optional[Union[str, List[str]]] = None,
            user_id: Optional[str] = None,
            *,
            treatment_names: list[str] | None = None,
            control_treatment: str | None = None,
            cluster: Optional[str] = None,
            **kwargs: Any
    ) -> 'CausalData':
        """
        Friendly constructor for CausalData.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame containing the data_contracts.
        treatment : str, optional
            Single binary treatment column, with control encoded as 0.
        treatment_names : list[str], optional
            One-hot columns for all groups, including the control. Supply
            either this argument or a single binary ``treatment``.
        control_treatment : str, optional
            Name of the control column when using one-hot treatment.
        outcome : str
            Column name representing the outcome  variable.
        confounders : Union[str, List[str]], optional
            Column name(s) representing the confounders/covariates.
        user_id : str, optional
            Column name representing the unique identifier for each observation/user.
        cluster : str, optional
            Column containing one-way cluster identifiers, separate from all
            other column roles. Retained as metadata for clustered inference.
        **kwargs : Any
            Additional arguments passed to the Pydantic model constructor.

        Returns
        -------
        CausalData
            A validated CausalData instance.
        """
        if treatment is not None:
            kwargs["treatment"] = treatment
        if treatment_names is not None:
            kwargs["treatment_names"] = treatment_names
        return cls(
            df=df,
            outcome=outcome,
            confounders=confounders,
            user_id=user_id,
            cluster=cluster,
            control_treatment=control_treatment,
            **kwargs
        )

    @model_validator(mode="before")
    @classmethod
    def _normalize_treatment_input(cls, data: Any) -> Any:
        """Distinguish the legacy scalar aliases from the explicit one-hot API."""
        if not isinstance(data, Mapping):
            return data
        fields = [key for key in ("treatment", "treatment_name", "treatment_names") if key in data]
        if len(fields) != 1:
            raise ValueError("Provide exactly one of treatment (or treatment_name) and treatment_names.")

        values = dict(data)
        key = fields[0]
        if key != "treatment_names":
            if values.get("control_treatment") is not None:
                raise ValueError("A single binary treatment uses 0 as control; omit control_treatment.")
            values["treatment_names"] = [values.pop(key)]
            return values

        names = values[key]
        if not isinstance(names, list) or not 2 <= len(names) <= cls.MAX_TREATMENTS:
            raise ValueError(f"treatment_names must contain 2 to {cls.MAX_TREATMENTS} one-hot columns.")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("treatment_names must contain non-empty column names.")
        if len(set(names)) != len(names):
            raise ValueError("treatment_names contains duplicate names.")
        # MultiCausalData accepts surrounding whitespace in these role arguments.
        for field in ("control_treatment", "outcome", "outcome_name", "user_id", "user_id_name"):
            if isinstance(values.get(field), str):
                values[field] = values[field].strip()
        control = values.get("control_treatment")
        if not isinstance(control, str) or control not in names:
            raise ValueError("control_treatment must name one of the one-hot treatment columns.")
        values[key] = [control, *(name for name in names if name != control)]
        return values

    @model_serializer(mode="wrap")
    def _serialize_treatment(self, handler, info):
        """Keep binary dumps readable by the legacy constructor and current one."""
        result = handler(self)
        if len(self.treatment_names) == 1:
            included = "treatment_names" in result or (info.include is not None and "treatment_name" in info.include)
            result.pop("treatment_names", None)
            if included and (info.exclude is None or "treatment_name" not in info.exclude):
                result["treatment" if info.by_alias else "treatment_name"] = self.treatment_name
            result.pop("control_treatment", None)
        return result

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the scalar field saved by earlier binary models and datasets."""
        super().__setstate__(state)
        fields = self.__dict__
        if "treatment_name" in fields and "treatment_names" not in fields:
            fields["treatment_names"] = [fields.pop("treatment_name")]
            fields["control_treatment"] = None
            fields.setdefault("cluster_name", None)
            self.__pydantic_fields_set__.discard("treatment_name")
            self.__pydantic_fields_set__.add("treatment_names")

    @field_validator("outcome_name", "user_id_name", "cluster_name")
    @classmethod
    def _validate_role_name(cls, value: Optional[str], info: Any) -> Optional[str]:
        if value is not None and not value.strip():
            role = info.field_name.removesuffix("_name")
            raise ValueError(f"{role} must be a non-empty column name.")
        return value

    @field_validator("confounders_names", mode="before")
    @classmethod
    def _normalize_confounders(cls, v: Any) -> List[str]:
        """
        Normalize confounders to a list of unique strings.

        Parameters
        ----------
        v : Any
            The confounders input, which can be None, a string, or a list of strings.

        Returns
        -------
        List[str]
            A list of unique confounder column names.

        Raises
        -------
        TypeError
            If any confounder name is not a string or if the input type is invalid.
        """
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            for item in v:
                if not isinstance(item, str):
                    raise TypeError(f"All confounder names must be strings. Found {type(item).__name__}: {item}")
            seen = set()
            unique_confs = []
            for c in v:
                if c not in seen:
                    unique_confs.append(c)
                    seen.add(c)
            return unique_confs
        raise TypeError("confounders must be None, a string, or a list of strings.")

    @model_validator(mode='after')
    def _validate_and_normalize(self) -> 'CausalData':
        """Check column roles and build an owned frame with canonical indicators."""
        df = self.df

        if df.columns.has_duplicates:
            dupes = df.columns[df.columns.duplicated()].unique().tolist()
            raise ValueError(f"DataFrame has duplicate column names: {dupes}. This is not supported.")
        if len(df) == 0:
            raise ValueError("DataFrame must contain at least one row; empty datasets are not allowed.")

        # Index roles by column only after checking for overlapping declarations.
        roles: dict[str, str] = {}
        declarations = self._get_roles() + [("confounder", col) for col in self.confounders_names]
        for role, col in declarations:
            if not col.strip():
                raise ValueError(f"Column name specified as {role} must be non-empty.")
            if col in roles:
                if role == "confounder":
                    raise ValueError(f"confounder columns must be disjoint from other roles; '{col}' is also {roles[col]}.")
                raise ValueError(f"Column '{col}' cannot be both {roles[col]} and {role}.")
            if col not in df.columns:
                raise ValueError(f"Column '{col}' specified as {role} does not exist in the DataFrame.")
            roles[col] = role

        # Missing values must be rejected before NumPy reductions, especially
        # for nullable extension dtypes. Keep only a column-sized mask alive.
        if any(df[col].isna().any() for col in roles):
            raise ValueError("DataFrame contains NaN values in used columns, which are not allowed.")

        for col, role in roles.items():
            if role in ("cluster", "user_id"):
                continue
            self._validate_numeric_values(df[col], role)
            if role in ("outcome", "confounder") and self._is_constant_series(df[col]):
                raise ValueError(f"Column '{col}' specified as {role} is constant (has zero variance).")

        self._validate_additional_roles(df)
        if self.cluster_name is not None:
            self._validate_cluster_values(df[self.cluster_name])
        self._check_user_id_uniqueness(df)

        one_hot = len(self.treatment_names) > 1
        counts = np.zeros(len(df), dtype=np.uint8) if one_hot else None
        indicators = {}
        for name in self.treatment_names:
            indicator = self._binary_indicator(df[name], one_hot=one_hot)
            indicators[name] = indicator
            if counts is not None:
                counts += indicator.view(np.uint8)
        if counts is not None and not (counts == 1).all():
            raise ValueError("Treatment columns must be one-hot encoded per row (exactly one assigned group).")
        del counts  # Release the row-sized scratch space before copying covariates.

        # Each stored column owns its data. Build the table directly in role
        # order to avoid copying a whole frame and replacing its indicators.
        columns = {}
        for col, role in roles.items():
            if role == "treatment":
                columns[col] = indicators[col]
                continue
            series = df[col]
            if role not in ("cluster", "user_id") and pdtypes.is_bool_dtype(series):
                columns[col] = series.to_numpy(dtype=np.int8, copy=True)
            else:
                columns[col] = series.array.copy()
        self.df = _frame_from_owned_columns(df, columns)
        self._check_duplicate_column_values(self.df)

        return self

    @staticmethod
    def _validate_numeric_values(series: pd.Series, role: str) -> None:
        """Validate a numeric role without converting or copying the column."""
        dtype = series.dtype
        if not (pdtypes.is_numeric_dtype(dtype) or pdtypes.is_bool_dtype(dtype)):
            raise ValueError(
                f"Column '{series.name}' specified as {role} must contain only int, float, or bool values."
            )
        if pdtypes.is_complex_dtype(dtype):
            raise ValueError(
                f"Column '{series.name}' specified as {role} must contain only real int, float, or bool values."
            )

        # Missing values have already been rejected. Integers and booleans
        # cannot contain infinity or overflow the float64 range.
        if pdtypes.is_integer_dtype(dtype) or pdtypes.is_bool_dtype(dtype):
            return
        if not np.isfinite(series).all():
            raise ValueError(
                f"Column '{series.name}' specified as {role} must contain only finite values."
            )

        # Wider native floats can be finite but overflow the float64 arrays
        # used by estimators and duplicate screening. Ordinary floats need no
        # additional scan or conversion.
        if isinstance(dtype, np.dtype) and dtype.kind == "f" and dtype.itemsize > np.dtype(np.float64).itemsize:
            limit = np.finfo(np.float64).max
            if series.min() < -limit or series.max() > limit:
                raise ValueError(
                    f"Column '{series.name}' specified as {role} must contain values within the finite float64 range."
                )

    @staticmethod
    def _validate_cluster_values(series: pd.Series) -> None:
        """Check observed cluster labels without sorting or allocating row codes.

        Missing values are checked with the other used columns. Hash-based
        uniqueness also validates hashability and ignores unused categories.
        Do not cache codes/counts: the public DataFrame can be mutated later.
        """
        try:
            labels = pd.unique(series)
        except TypeError as exc:
            raise ValueError(
                f"Column '{series.name}' specified as cluster must contain hashable identifiers."
            ) from exc
        if len(labels) < 2:
            raise ValueError(
                f"Column '{series.name}' specified as cluster must contain at least two observed clusters."
            )

    @classmethod
    def _binary_indicator(cls, series: pd.Series, *, one_hot: bool) -> np.ndarray:
        """Return owned int8 values after checking a finite, real numeric column."""
        values = series.to_numpy(dtype=getattr(series.dtype, "numpy_dtype", None), copy=False)
        if not (pdtypes.is_integer_dtype(series.dtype) or pdtypes.is_bool_dtype(series.dtype)):
            if one_hot and pdtypes.is_float_dtype(series.dtype):
                ones = np.isclose(values, 1, atol=cls.FLOAT_TOL, rtol=0)
                zeros = np.isclose(values, 0, atol=cls.FLOAT_TOL, rtol=0)
            else:
                ones = values == 1
                zeros = values == 0
            if not (zeros | ones).all():
                raise ValueError(f"Column '{series.name}' specified as treatment must be binary encoded in {{0,1}}.")
            values = ones

        low, high = values.min(), values.max()
        if low == high:
            raise ValueError(f"Column '{series.name}' specified as treatment is constant after binary normalization.")
        if low != 0 or high != 1:
            raise ValueError(
                f"Column '{series.name}' specified as treatment must be binary encoded in {{0,1}}."
            )
        return values.astype(np.int8)

    @staticmethod
    def _is_constant_series(series: pd.Series) -> bool:
        """Return whether all values are equal without building a unique-value set."""
        if len(series) == 0:
            return True

        values = series.to_numpy(copy=False)
        try:
            return bool(np.all(values == values[0]))
        except (TypeError, ValueError):
            return bool(series.nunique(dropna=False) <= 1)

    def _get_roles(self) -> list[tuple[str, str]]:
        """Return primary (role, column) pairs in storage order."""
        roles = []
        if self.user_id_name is not None:
            roles.append(("user_id", self.user_id_name))
        roles.append(("outcome", self.outcome_name))
        roles.extend(("treatment", name) for name in self.treatment_names)
        if self.cluster_name is not None:
            roles.append(("cluster", self.cluster_name))
        return roles

    def _validate_additional_roles(self, df: pd.DataFrame):
        """
        Hook for subclasses to validate additional roles.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame to validate.
        """
        pass

    def _check_user_id_uniqueness(self, df: pd.DataFrame):
        """
        Check if user_id column has unique values.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame to check.

        Raises
        ------
        ValueError
            If the user_id column contains duplicate values.
        """
        if self.user_id_name and df[self.user_id_name].duplicated().any():
            raise ValueError(f"Column '{self.user_id_name}' specified as user_id contains duplicate values.")

    def _check_duplicate_column_values(self, df: pd.DataFrame):
        """
        Check for identical values in different columns.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame to check.

        Raises
        ------
        ValueError
            If two columns have identical values.
        """
        cols = [self.outcome_name, *self.treatment_names, *self.confounders_names]
        # Cluster labels may legitimately match treatment assignments or other
        # columns. They are metadata, so exclude them from duplicate screening.
        if self.user_id_name:
            cols.append(self.user_id_name)

        duplicate = self._duplicate_column_pair(df, cols)
        if duplicate is not None:
            first, second = duplicate
            raise ValueError(
                f"Columns '{first}' ({self._get_column_type(first)}) and "
                f"'{second}' ({self._get_column_type(second)}) have identical values, "
                f"which is not allowed for causal inference. Only column names differ."
            )

    @classmethod
    def _duplicate_column_pair(cls, df: pd.DataFrame, cols: list[str]) -> tuple[str, str] | None:
        """Screen 64 rows first, then confirm candidates across every row."""
        candidates = cols
        if len(df) > 64:
            positions = np.linspace(0, len(df) - 1, 64, dtype=np.intp)
            sample = pd.DataFrame({col: df[col].array.take(positions) for col in cols}, copy=False)
            buckets = cls._column_value_signatures(sample, cols)
            candidates = [col for group in buckets.values() if len(group) > 1 for col in group]
        if len(candidates) < 2:
            return None

        for group in cls._column_value_signatures(df, candidates).values():
            for i, first in enumerate(group):
                for second in group[i + 1:]:
                    # Check exact mixed-dtype equality, including integers
                    # beyond float64 precision, without boxing entire columns.
                    equal = all(
                        np.array_equal(
                            df[first].iloc[start:start + 65536].to_numpy(dtype=object),
                            df[second].iloc[start:start + 65536].to_numpy(dtype=object),
                        )
                        for start in range(0, len(df), 65536)
                    )
                    if equal:
                        return first, second
        return None

    @staticmethod
    def _column_value_signatures(
        df: pd.DataFrame,
        cols: list[str],
    ) -> dict[tuple[str, int, str], list[str]]:
        """Return value fingerprints grouped by signature, parallelizing for large tables."""
        n_workers = CausalData._duplicate_check_worker_count(len(df), len(cols))

        if n_workers <= 1:
            items = ((col, CausalData._column_value_signature(df[col])) for col in cols)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                items = list(
                    zip(
                        cols,
                        executor.map(
                            CausalData._column_value_signature,
                            (df[col] for col in cols),
                        ),
                    ),
                )

        signatures: dict[tuple[str, int, str], list[str]] = {}
        for col, signature in items:
            signatures.setdefault(signature, []).append(col)
        return signatures

    @staticmethod
    def _duplicate_check_worker_count(n_rows: int, n_cols: int) -> int:
        """Choose the number of duplicate-check workers without changing public API."""
        if n_cols < 2:
            return 1

        n_cells = n_rows * n_cols
        if n_cells < _PARALLEL_DUPLICATE_CHECK_MIN_CELLS:
            return 1

        return min(_MAX_DUPLICATE_CHECK_WORKERS, os.cpu_count() or 1, n_cols)

    @staticmethod
    def _column_value_signature(series: pd.Series) -> tuple[str, int, str]:
        """Return a dtype-agnostic value fingerprint for duplicate-column screening."""
        hasher = hashlib.blake2b(digest_size=16)

        if pdtypes.is_numeric_dtype(series) or pdtypes.is_bool_dtype(series):
            values = series.to_numpy(dtype=np.float64, copy=True)
            # Keep dtype-agnostic equality consistent for 0.0 and -0.0.
            values[values == 0.0] = 0.0
            hasher.update(np.ascontiguousarray(values).view(np.uint8))
            return ("numeric", len(series), hasher.hexdigest())

        hashed = pd.util.hash_pandas_object(series, index=False, categorize=True).to_numpy(
            dtype=np.uint64,
            copy=False,
        )
        hasher.update(np.ascontiguousarray(hashed).view(np.uint8))
        return ("object", len(series), hasher.hexdigest())


    def _get_column_type(self, column_name: str) -> str:
        """
        Determine the type/role of a column.

        Parameters
        ----------
        column_name : str
            The name of the column.

        Returns
        -------
        str
            The role of the column ('outcome', 'treatment', 'user_id', 'cluster', 'confounder', or 'unknown').
        """
        if column_name == self.outcome_name:
            return "outcome"
        elif column_name in self.treatment_names:
            return "treatment"
        elif self.user_id_name and column_name == self.user_id_name:
            return "user_id"
        elif self.cluster_name is not None and column_name == self.cluster_name:
            return "cluster"
        elif column_name in self.confounders_names:
            return "confounder"
        return "unknown"

    @property
    def outcome(self) -> pd.Series:
        """
        Outcome column as a Series.

        Returns
        -------
        pd.Series
            The outcome column.
        """
        if not self.outcome_name or self.outcome_name not in self.df.columns:
            return pd.Series(dtype=float)
        return self.df[self.outcome_name]

    @property
    def treatment_name(self) -> str:
        """Single binary treatment name; multiple arms have no scalar name."""
        if len(self.treatment_names) != 1:
            raise ValueError("A single binary treatment column is required; use treatment_names for one-hot data.")
        return self.treatment_names[0]

    @treatment_name.setter
    def treatment_name(self, name: str) -> None:
        if len(self.treatment_names) != 1:
            raise ValueError("Cannot set a single treatment_name for one-hot data.")
        self.treatment_names = [name]

    @property
    def treatments(self) -> pd.DataFrame:
        """Independent indicator table, with control first for one-hot input."""
        return self._copy_columns(self.treatment_names)

    @property
    def treatment(self) -> pd.Series | pd.DataFrame:
        """Stored binary Series, or an independent table of one-hot indicators."""
        if len(self.treatment_names) > 1:
            return self.treatments
        if not self.treatment_name or self.treatment_name not in self.df.columns:
            return pd.Series(dtype=float)
        return self.df[self.treatment_name]

    @property
    def confounders(self) -> List[str]:
        """
        List of confounder column names.

        Returns
        -------
        List[str]
            Names of the confounder columns.
        """
        return list(self.confounders_names)

    @property
    def user_id(self) -> pd.Series:
        """
        user_id column as a Series.

        Returns
        -------
        pd.Series
            The user_id column.
        """
        if not self.user_id_name or self.user_id_name not in self.df.columns:
            return pd.Series(dtype=object)
        return self.df[self.user_id_name]

    @property
    def cluster(self) -> pd.Series:
        """Cluster labels in observation order, or an empty Series if omitted."""
        if self.cluster_name is None or self.cluster_name not in self.df.columns:
            return pd.Series(dtype=object)
        return self.df[self.cluster_name]

    @property
    def X(self) -> pd.DataFrame:
        """
        Design matrix of confounders.

        Returns
        -------
        pd.DataFrame
            The DataFrame containing only confounder columns.
        """
        return self._copy_columns(self.confounders_names)

    def _copy_columns(self, names: list[str]) -> pd.DataFrame:
        return _frame_from_owned_columns(self.df, {name: self.df[name].array.copy() for name in names})

    def get_df(
            self,
            columns: Optional[List[str]] = None,
            include_treatment: bool = True,
            include_outcome: bool = True,
            include_confounders: bool = True,
            include_user_id: bool = False,
            *,
            include_cluster: bool = False,
    ) -> pd.DataFrame:
        """
        Get a DataFrame with specified columns.

        Parameters
        ----------
        columns : List[str], optional
            Specific column names to include.
        include_treatment : bool, default True
            Whether to include all treatment columns.
        include_outcome : bool, default True
            Whether to include the outcome column.
        include_confounders : bool, default True
            Whether to include confounder columns.
        include_user_id : bool, default False
            Whether to include the user_id column.
        include_cluster : bool, default False
            Whether to include the cluster identifier column.

        Returns
        -------
        pd.DataFrame
            A copy of the internal DataFrame with selected columns.

        Raises
        ------
        ValueError
            If any specified columns do not exist.
        """
        cols_to_include = []
        if columns is not None:
            cols_to_include.extend(columns)

        if include_outcome:
            cols_to_include.append(self.outcome_name)
        if include_confounders:
            cols_to_include.extend(self.confounders_names)
        if include_treatment:
            cols_to_include.extend(self.treatment_names)
        if include_user_id and self.user_id_name:
            cols_to_include.append(self.user_id_name)
        if include_cluster and self.cluster_name is not None:
            cols_to_include.append(self.cluster_name)

        # Remove duplicates while preserving order
        seen = set()
        cols_to_include = [x for x in cols_to_include if not (x in seen or seen.add(x))]

        # Validate existence
        missing = [c for c in cols_to_include if c not in self.df.columns]
        if missing:
            raise ValueError(f"Column(s) {missing} do not exist in the DataFrame.")

        return self._copy_columns(cols_to_include)

    def __repr__(self) -> str:
        treatment = (
            f"treatment={self.treatment_name!r}" if len(self.treatment_names) == 1
            else f"treatment_names={self.treatment_names!r}, control_treatment={self.control_treatment!r}"
        )
        res = (
            f"{self.__class__.__name__}(df={self.df.shape}, "
            f"{treatment}, "
            f"outcome='{self.outcome_name}', "
            f"confounders={self.confounders_names}"
        )
        if self.user_id_name:
            res += f", user_id='{self.user_id_name}'"
        if self.cluster_name is not None:
            res += f", cluster='{self.cluster_name}'"
        res += ")"
        return res

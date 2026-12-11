"""Column contract for every IPUBID-Syn dataset.

Design rules
------------
1. This module is the sole authority on column names, dtypes, keys, roles,
   ranges, and categorical vocabularies. Generators, validators, feature
   builders, and leakage detection must read from these specs rather than
   hardcoding column names.
2. Roles encode scientific-integrity constraints at the data level:

   - ``IDENTIFIER``      never a feature, never a target
   - ``FEATURE``         safe as a feature
   - ``TARGET``          the declared model target; may be a feature in a
                         different experiment
   - ``POST_OUTCOME``    derived from a target; must be excluded when that
                         target is being predicted (downstream experiments
                         may still use it as a target)
   - ``AUDIT``           ground-truth label for diagnostics only
   - ``TIME``            temporal coordinate for splitting/windowing, not a raw
                         feature

3. Foreign-key relationships are declared on the child column via
   ``fk_target="<dataset>.<column>"``. The orchestrator and validator enforce
   them; the generators guarantee them.

4. The marketing dataset grain is **campaign x channel x day**. This is stated
   on :data:`MARKETING_CAMPAIGNS` and documented in ``data_dictionary.md``.
   It is the reason the row-count requirement can be met without violating
   any column's natural grain.

5. The tokenomics dataset column contract is fixed here, covering the seven
   mechanisms the research brief requests (issuance, redemption, reward
   allocation, referral rewards, loyalty participation, circulation,
   transaction frequency, reward effectiveness).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterator

__all__ = [
    "Role",
    "ColumnSpec",
    "DatasetSpec",
    "DatasetValidationError",
    "ExperimentSchemaError",
    "UNIVERSITIES",
    "STUDENTS",
    "MARKETING_CAMPAIGNS",
    "BLOCKCHAIN_TRANSACTIONS",
    "TOKEN_TRANSACTIONS",
    "DEFI_TRANSACTIONS",
    "INSTITUTIONAL_DECISIONS",
    "DATASETS",
    "get_spec",
    "iter_specs",
]


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Role(str, Enum):
    """Semantic role of a column, used for leakage prevention."""

    IDENTIFIER = "identifier"
    FEATURE = "feature"
    TARGET = "target"
    POST_OUTCOME = "post_outcome"
    AUDIT = "audit"
    TIME = "time"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class DatasetValidationError(ValueError):
    """Raised when a generated dataset violates its schema contract."""


class ExperimentSchemaError(ValueError):
    """Raised when an experiment references an unknown dataset, column, or group."""


# ---------------------------------------------------------------------------
# Spec dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """One column in a dataset.

    Parameters
    ----------
    name:
        Column name as written to CSV.
    dtype:
        pandas-compatible dtype string (``"string"``, ``"Int64"``, ``"Float64"``,
        ``"boolean"``, ``"datetime64[ns]"``). Nullable integer/boolean variants
        are used so that MCAR missingness can be represented.
    role:
        Semantic role; see :class:`Role`.
    description:
        Human-readable description, used by ``docs/data_dictionary.md``.
    feature_group:
        Coarse grouping used by feature builders and the E9 ablation study.
        ``None`` for columns that are never features.
    nullable:
        Whether MCAR missingness is permitted. Enforced by the validator.
    min_value, max_value:
        Inclusive numeric bounds. ``None`` if no bound applies.
    allowed_values:
        Fixed categorical vocabulary. ``None`` for free-text or numeric columns.
    fk_target:
        ``"<dataset>.<column>"`` for foreign keys. ``None`` otherwise.
    unit:
        Optional physical/logical unit for documentation.
    """

    name: str
    dtype: str
    role: Role
    description: str
    feature_group: str | None = None
    nullable: bool = False
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: tuple[str, ...] | None = None
    fk_target: str | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise DatasetValidationError("Column name must be non-empty.")
        if self.min_value is not None and self.max_value is not None:
            if self.min_value > self.max_value:
                raise DatasetValidationError(
                    f"Column '{self.name}': min_value {self.min_value} > "
                    f"max_value {self.max_value}."
                )
        if self.allowed_values is not None and len(set(self.allowed_values)) != len(
            self.allowed_values
        ):
            raise DatasetValidationError(
                f"Column '{self.name}': duplicate entries in allowed_values."
            )
        if self.role is Role.FEATURE and self.feature_group is None:
            raise DatasetValidationError(
                f"Column '{self.name}' has role FEATURE but no feature_group."
            )


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Specification for one dataset (a single CSV file)."""

    name: str
    filename: str
    primary_key: tuple[str, ...]
    columns: tuple[ColumnSpec, ...]
    grain_description: str

    # -- basic accessors ----------------------------------------------------

    def column_names(self) -> tuple[str, ...]:
        """Return all column names in declaration order."""
        return tuple(c.name for c in self.columns)

    def column(self, name: str) -> ColumnSpec:
        """Return the spec for ``name``, raising if it is not present."""
        for col in self.columns:
            if col.name == name:
                return col
        raise ExperimentSchemaError(
            f"Dataset '{self.name}' has no column '{name}'."
        )

    def has_column(self, name: str) -> bool:
        return any(c.name == name for c in self.columns)

    # -- role-based accessors -----------------------------------------------

    def columns_with_role(self, role: Role) -> tuple[ColumnSpec, ...]:
        return tuple(c for c in self.columns if c.role is role)

    def identifier_columns(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.role is Role.IDENTIFIER)

    def feature_columns(
        self,
        *,
        groups: tuple[str, ...] | None = None,
        exclude: tuple[str, ...] = (),
    ) -> tuple[str, ...]:
        """Return feature column names, optionally restricted to ``groups``.

        Only columns whose role is :attr:`Role.FEATURE` are returned. Columns
        whose role is target, post-outcome, audit, identifier, or time are
        never features by construction. The ``exclude`` tuple provides an
        additional per-experiment blocklist.
        """
        excluded = set(exclude)
        result: list[str] = []
        for col in self.columns:
            if col.role is not Role.FEATURE:
                continue
            if groups is not None and col.feature_group not in groups:
                continue
            if col.name in excluded:
                continue
            result.append(col.name)
        return tuple(result)

    def target_columns(self) -> tuple[str, ...]:
        return tuple(
            c.name for c in self.columns if c.role in (Role.TARGET, Role.POST_OUTCOME)
        )

    def time_columns(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.role is Role.TIME)

    def foreign_keys(self) -> tuple[tuple[str, str, str], ...]:
        """Return ``(column, target_dataset, target_column)`` for each FK."""
        result: list[tuple[str, str, str]] = []
        for col in self.columns:
            if col.fk_target is None:
                continue
            target_dataset, _, target_column = col.fk_target.partition(".")
            if not target_dataset or not target_column:
                raise DatasetValidationError(
                    f"Column '{self.name}.{col.name}': malformed fk_target "
                    f"'{col.fk_target}' (expected '<dataset>.<column>')."
                )
            result.append((col.name, target_dataset, target_column))
        return tuple(result)

    # -- dtype / nullability accessors -------------------------------------

    def dtype_map(self) -> dict[str, str]:
        return {c.name: c.dtype for c in self.columns}

    def nullable_columns(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.nullable)

    def non_nullable_columns(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if not c.nullable)

    def categorical_columns(self) -> dict[str, tuple[str, ...]]:
        return {
            c.name: c.allowed_values
            for c in self.columns
            if c.allowed_values is not None
        }

    def numeric_bounds(self) -> dict[str, tuple[float | None, float | None]]:
        return {
            c.name: (c.min_value, c.max_value)
            for c in self.columns
            if c.min_value is not None or c.max_value is not None
        }

    def feature_groups(self) -> tuple[str, ...]:
        """Return the distinct feature groups present on this dataset."""
        groups = {
            c.feature_group for c in self.columns if c.feature_group is not None
        }
        return tuple(sorted(groups))


# ---------------------------------------------------------------------------
# Categorical vocabularies (kept here so generators cannot diverge)
# ---------------------------------------------------------------------------

INDIA_STATES: tuple[str, ...] = (
    "Andhra Pradesh", "Assam", "Bihar", "Chhattisgarh", "Delhi",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Odisha",
    "Punjab", "Rajasthan", "Tamil Nadu", "Telangana", "Uttar Pradesh",
    "Uttarakhand", "West Bengal",
)

INDIA_REGIONS: tuple[str, ...] = (
    "North", "South", "East", "West", "Central", "Northeast",
)

UNIVERSITY_TYPES: tuple[str, ...] = (
    "Private Deemed", "Private State", "Private Autonomous",
)

INSTITUTION_SIZES: tuple[str, ...] = ("Small", "Medium", "Large")

ACADEMIC_PROGRAMS: tuple[str, ...] = (
    "BTech", "MTech", "BBA", "MBA", "BSc", "MSc",
    "BA", "MA", "BCom", "MCom", "BPharm", "LLB",
)

ADMISSION_CHANNELS: tuple[str, ...] = (
    "merit", "management_quota", "sports_quota", "NRI", "lateral_entry",
)

MARKETING_CHANNELS: tuple[str, ...] = (
    "email", "social_media", "search", "display", "webinar", "referral",
)

CAMPAIGN_TYPES: tuple[str, ...] = (
    "awareness", "lead_generation", "admission_conversion", "retention",
)

BLOCKCHAIN_TRANSACTION_TYPES: tuple[str, ...] = (
    "tuition_payment", "token_issuance", "token_redemption",
    "scholarship_disbursement", "fee_refund", "loyalty_reward",
)

BLOCKCHAIN_STATUSES: tuple[str, ...] = ("success", "failed", "pending")

BLOCKCHAIN_ANOMALY_TYPES: tuple[str, ...] = (
    "amount_spike", "rapid_succession", "duplicate_hash", "fee_outlier",
)

TOKEN_TRANSACTION_TYPES: tuple[str, ...] = (
    "issuance", "reward_allocation", "redemption",
    "referral_reward", "loyalty_participation",
)

DEFI_REPAYMENT_STATUSES: tuple[str, ...] = (
    "repaid", "outstanding", "defaulted",
)

DEFI_ANOMALY_TYPES: tuple[str, ...] = (
    "collateral_breach", "liquidation_cascade",
    "wash_pattern", "oracle_deviation",
)

RECOMMENDED_DECISIONS: tuple[str, ...] = (
    "increase_marketing_investment",
    "optimize_blockchain_readiness",
    "expand_token_loyalty_program",
    "tighten_financial_risk_controls",
    "maintain_current_strategy",
    "review_retention_initiatives",
)


# ---------------------------------------------------------------------------
# Dataset A — universities
# ---------------------------------------------------------------------------

UNIVERSITIES: DatasetSpec = DatasetSpec(
    name="universities",
    filename="universities.csv",
    primary_key=("university_id",),
    grain_description="One row per synthetic Indian private university.",
    columns=(
        ColumnSpec(
            name="university_id",
            dtype="string",
            role=Role.IDENTIFIER,
            description="Synthetic primary key of the form 'U-0001'.",
        ),
        ColumnSpec(
            name="university_name",
            dtype="string",
            role=Role.IDENTIFIER,
            description=(
                "Synthetic institutional identifier, always prefixed with "
                "'Synthetic' so no real institution can be confused with a row."
            ),
        ),
        ColumnSpec(
            name="university_state",
            dtype="string",
            role=Role.FEATURE,
            feature_group="institution_profile",
            allowed_values=INDIA_STATES,
            description="Indian state where the synthetic university is located.",
        ),
        ColumnSpec(
            name="university_region",
            dtype="string",
            role=Role.FEATURE,
            feature_group="institution_profile",
            allowed_values=INDIA_REGIONS,
            description="Indian region derived deterministically from state.",
        ),
        ColumnSpec(
            name="university_type",
            dtype="string",
            role=Role.FEATURE,
            feature_group="institution_profile",
            allowed_values=UNIVERSITY_TYPES,
            description="Synthetic institutional classification.",
        ),
        ColumnSpec(
            name="institution_size",
            dtype="string",
            role=Role.FEATURE,
            feature_group="institution_profile",
            allowed_values=INSTITUTION_SIZES,
            description="Bucket derived from enrollment_capacity.",
        ),
        ColumnSpec(
            name="enrollment_capacity",
            dtype="Int64",
            role=Role.FEATURE,
            feature_group="institution_profile",
            min_value=3000,
            max_value=60000,
            description="Total designed enrollment capacity.",
            unit="seats",
        ),
        ColumnSpec(
            name="marketing_budget",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="institution_profile",
            min_value=50_000.0,
            max_value=5_000_000.0,
            description="Annual marketing budget.",
            unit="INR",
        ),
        ColumnSpec(
            name="digital_maturity_score",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="institution_profile",
            min_value=0.0,
            max_value=1.0,
            description="Latent maturity of the institution's digital stack.",
        ),
        ColumnSpec(
            name="blockchain_readiness_score",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="institution_profile",
            min_value=0.0,
            max_value=1.0,
            description="Latent readiness to operate blockchain infrastructure.",
        ),
        ColumnSpec(
            name="institutional_engagement_score",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="institution_profile",
            min_value=0.0,
            max_value=1.0,
            description="Latent institutional-level engagement with students.",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Dataset B — students
# ---------------------------------------------------------------------------

STUDENTS: DatasetSpec = DatasetSpec(
    name="students",
    filename="students.csv",
    primary_key=("student_id",),
    grain_description="One row per synthetic student.",
    columns=(
        ColumnSpec(
            name="student_id",
            dtype="string",
            role=Role.IDENTIFIER,
            description="Synthetic primary key of the form 'S-000001'.",
        ),
        ColumnSpec(
            name="university_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="universities.university_id",
            description="Foreign key to universities.csv.",
        ),
        ColumnSpec(
            name="academic_program",
            dtype="string",
            role=Role.FEATURE,
            feature_group="student_demographics",
            allowed_values=ACADEMIC_PROGRAMS,
            description="Enrolled academic program.",
        ),
        ColumnSpec(
            name="study_year",
            dtype="Int64",
            role=Role.FEATURE,
            feature_group="student_demographics",
            min_value=1,
            max_value=4,
            description="Current study year (1-4).",
        ),
        ColumnSpec(
            name="admission_channel",
            dtype="string",
            role=Role.FEATURE,
            feature_group="student_demographics",
            allowed_values=ADMISSION_CHANNELS,
            description="Admission channel through which the student enrolled.",
        ),
        ColumnSpec(
            name="engagement_score",
            dtype="Float64",
            role=Role.TARGET,
            description=(
                "Primary target of E1. Latent engagement level in [0,1]. "
                "Treated as a feature only in experiments whose target is not "
                "engagement (e.g. E4 retention)."
            ),
            min_value=0.0,
            max_value=1.0,
        ),
        ColumnSpec(
            name="website_visits",
            dtype="Int64",
            role=Role.FEATURE,
            feature_group="digital_behaviour",
            min_value=0,
            max_value=500,
            description="Count of website visits during the observation window.",
        ),
        ColumnSpec(
            name="campaign_interactions",
            dtype="Int64",
            role=Role.FEATURE,
            feature_group="digital_behaviour",
            min_value=0,
            max_value=100,
            description="Count of marketing campaign interactions.",
        ),
        ColumnSpec(
            name="application_completion",
            dtype="boolean",
            role=Role.FEATURE,
            feature_group="marketing_interaction",
            description="Whether the student completed an application form.",
        ),
        ColumnSpec(
            name="scholarship_interest",
            dtype="boolean",
            role=Role.FEATURE,
            feature_group="academic",
            nullable=True,
            description="Whether the student expressed scholarship interest.",
        ),
        ColumnSpec(
            name="token_participation",
            dtype="Int64",
            role=Role.POST_OUTCOME,
            description=(
                "Count of token transactions initiated by the student. "
                "Depends on engagement; must be excluded when engagement is a target."
            ),
            min_value=0,
            max_value=500,
        ),
        ColumnSpec(
            name="loyalty_score",
            dtype="Float64",
            role=Role.POST_OUTCOME,
            description=(
                "Composite loyalty score in [0,1], derived from token "
                "participation and engagement. Must be excluded when engagement "
                "is a target."
            ),
            nullable=True,
            min_value=0.0,
            max_value=1.0,
        ),
        ColumnSpec(
            name="retention_status",
            dtype="boolean",
            role=Role.POST_OUTCOME,
            description=(
                "Whether the student returned for the next academic year. "
                "Target for E4. Never a feature."
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Dataset C — marketing_campaigns  (grain: campaign x channel x day)
# ---------------------------------------------------------------------------

MARKETING_CAMPAIGNS: DatasetSpec = DatasetSpec(
    name="marketing_campaigns",
    filename="marketing_campaigns.csv",
    primary_key=("campaign_id", "marketing_channel", "campaign_date"),
    grain_description=(
        "One row per (campaign, channel, day). A campaign is a university-scoped "
        "initiative; each campaign runs on one or more channels; each "
        "campaign-channel pair contributes one row per day it was active."
    ),
    columns=(
        ColumnSpec(
            name="campaign_id",
            dtype="string",
            role=Role.IDENTIFIER,
            description="Synthetic primary key of the form 'C-000001'.",
        ),
        ColumnSpec(
            name="university_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="universities.university_id",
            description="Foreign key to universities.csv.",
        ),
        ColumnSpec(
            name="campaign_type",
            dtype="string",
            role=Role.FEATURE,
            feature_group="campaign_attributes",
            allowed_values=CAMPAIGN_TYPES,
            description="Type of campaign objective.",
        ),
        ColumnSpec(
            name="marketing_channel",
            dtype="string",
            role=Role.FEATURE,
            feature_group="channel",
            allowed_values=MARKETING_CHANNELS,
            description="Delivery channel.",
        ),
        ColumnSpec(
            name="campaign_date",
            dtype="datetime64[ns]",
            role=Role.TIME,
            description="Day on which this campaign-channel record was generated.",
        ),
        ColumnSpec(
            name="campaign_budget",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="budget",
            min_value=100.0,
            max_value=200_000.0,
            description="Daily budget allocated to this campaign-channel-day.",
            unit="INR",
        ),
        ColumnSpec(
            name="impressions",
            dtype="Int64",
            role=Role.FEATURE,
            feature_group="campaign_attributes",
            min_value=0,
            max_value=2_000_000,
            description="Observed impressions.",
        ),
        ColumnSpec(
            name="clicks",
            dtype="Int64",
            role=Role.FEATURE,
            feature_group="campaign_attributes",
            min_value=0,
            max_value=2_000_000,
            description="Observed clicks.",
        ),
        ColumnSpec(
            name="leads",
            dtype="Int64",
            role=Role.POST_OUTCOME,
            min_value=0,
            max_value=2_000_000,
            description="Leads generated; downstream of clicks.",
        ),
        ColumnSpec(
            name="applications",
            dtype="Int64",
            role=Role.POST_OUTCOME,
            min_value=0,
            max_value=2_000_000,
            description="Applications received; downstream of leads.",
        ),
        ColumnSpec(
            name="conversions",
            dtype="Int64",
            role=Role.POST_OUTCOME,
            min_value=0,
            max_value=2_000_000,
            description="Admissions converted; downstream of applications.",
        ),
        ColumnSpec(
            name="conversion_rate",
            dtype="Float64",
            role=Role.POST_OUTCOME,
            min_value=0.0,
            max_value=1.0,
            description="conversions / max(impressions, 1).",
        ),
        ColumnSpec(
            name="campaign_roi",
            dtype="Float64",
            role=Role.POST_OUTCOME,
            description="(attributed_value - budget) / budget; can be negative.",
            nullable=True,
            min_value=-1.0,
            max_value=500.0,
        ),
        ColumnSpec(
            name="converted",
            dtype="boolean",
            role=Role.TARGET,
            description=(
                "Primary target of E2. True when conversion_rate >= 0.10. "
                "Threshold is a design choice fixed here so it cannot vary "
                "with the generated data distribution."
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Dataset D — blockchain_transactions
# ---------------------------------------------------------------------------

BLOCKCHAIN_TRANSACTIONS: DatasetSpec = DatasetSpec(
    name="blockchain_transactions",
    filename="blockchain_transactions.csv",
    primary_key=("transaction_id",),
    grain_description="One row per simulated blockchain transaction.",
    columns=(
        ColumnSpec(
            name="transaction_id",
            dtype="string",
            role=Role.IDENTIFIER,
            description="Synthetic primary key of the form 'TX-00000001'.",
        ),
        ColumnSpec(
            name="university_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="universities.university_id",
            description="Foreign key to universities.csv.",
        ),
        ColumnSpec(
            name="student_id",
            dtype="string",
            role=Role.IDENTIFIER,
            nullable=True,
            fk_target="students.student_id",
            description=(
                "Foreign key to students.csv. Null for institution-level "
                "transactions (e.g. scholarship_disbursement batches)."
            ),
        ),
        ColumnSpec(
            name="wallet_id",
            dtype="string",
            role=Role.IDENTIFIER,
            description="Synthetic wallet identifier assigned per (university, student).",
        ),
        ColumnSpec(
            name="transaction_type",
            dtype="string",
            role=Role.FEATURE,
            feature_group="transaction_features",
            allowed_values=BLOCKCHAIN_TRANSACTION_TYPES,
            description="Type of transaction.",
        ),
        ColumnSpec(
            name="transaction_amount",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="transaction_features",
            min_value=0.0,
            description="Amount in INR-equivalent token units.",
            unit="INR",
        ),
        ColumnSpec(
            name="transaction_timestamp",
            dtype="datetime64[ns]",
            role=Role.TIME,
            description="Simulated transaction time.",
        ),
        ColumnSpec(
            name="block_number",
            dtype="Int64",
            role=Role.FEATURE,
            feature_group="temporal_features",
            min_value=0,
            description="Block number containing the transaction.",
        ),
        ColumnSpec(
            name="smart_contract_id",
            dtype="string",
            role=Role.FEATURE,
            feature_group="transaction_features",
            description="Identifier of the contract that executed the transaction.",
        ),
        ColumnSpec(
            name="transaction_fee",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="transaction_features",
            min_value=0.0,
            description="Simulated transaction fee.",
        ),
        ColumnSpec(
            name="transaction_hash",
            dtype="string",
            role=Role.IDENTIFIER,
            description="SHA-256 transaction hash.",
        ),
        ColumnSpec(
            name="previous_block_hash",
            dtype="string",
            role=Role.AUDIT,
            description="Chain linkage; validated but never used as a feature.",
        ),
        ColumnSpec(
            name="transaction_status",
            dtype="string",
            role=Role.FEATURE,
            feature_group="transaction_features",
            allowed_values=BLOCKCHAIN_STATUSES,
            description="Final status of the transaction.",
        ),
        ColumnSpec(
            name="is_anomaly",
            dtype="boolean",
            role=Role.TARGET,
            description="Primary target of E3. Ground truth of injected anomaly.",
        ),
        ColumnSpec(
            name="anomaly_type",
            dtype="string",
            role=Role.AUDIT,
            nullable=True,
            description="Subtype of the injected anomaly; null for normal transactions.",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Dataset E — token_transactions
# ---------------------------------------------------------------------------

TOKEN_TRANSACTIONS: DatasetSpec = DatasetSpec(
    name="token_transactions",
    filename="token_transactions.csv",
    primary_key=("token_tx_id",),
    grain_description="One row per simulated token transaction.",
    columns=(
        ColumnSpec(
            name="token_tx_id",
            dtype="string",
            role=Role.IDENTIFIER,
            description="Synthetic primary key of the form 'TT-0000001'.",
        ),
        ColumnSpec(
            name="university_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="universities.university_id",
            description="Foreign key to universities.csv.",
        ),
        ColumnSpec(
            name="student_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="students.student_id",
            description="Foreign key to students.csv.",
        ),
        ColumnSpec(
            name="transaction_type",
            dtype="string",
            role=Role.FEATURE,
            feature_group="token_activity",
            allowed_values=TOKEN_TRANSACTION_TYPES,
            description="Category of token movement.",
        ),
        ColumnSpec(
            name="token_amount",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="token_activity",
            min_value=0.0,
            description="Quantity of tokens issued, rewarded, or redeemed.",
            unit="tokens",
        ),
        ColumnSpec(
            name="transaction_timestamp",
            dtype="datetime64[ns]",
            role=Role.TIME,
            description="Simulated transaction time.",
        ),
        ColumnSpec(
            name="token_circulation_delta",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="token_activity",
            description="Change to total circulating supply caused by this transaction.",
            unit="tokens",
        ),
        ColumnSpec(
            name="reward_effectiveness",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="reward_history",
            min_value=0.0,
            max_value=1.0,
            description=(
                "Latent effectiveness of the reward scheme for this student at "
                "this point in time."
            ),
        ),
        ColumnSpec(
            name="participation_channel",
            dtype="string",
            role=Role.FEATURE,
            feature_group="participation",
            allowed_values=MARKETING_CHANNELS,
            description="Channel through which the student participated.",
        ),
        ColumnSpec(
            name="referral_id",
            dtype="string",
            role=Role.IDENTIFIER,
            nullable=True,
            description="Synthetic referral identifier; populated only for referral_reward.",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Dataset F — defi_transactions
# ---------------------------------------------------------------------------

DEFI_TRANSACTIONS: DatasetSpec = DatasetSpec(
    name="defi_transactions",
    filename="defi_transactions.csv",
    primary_key=("transaction_id",),
    grain_description="One row per simulated DeFi transaction.",
    columns=(
        ColumnSpec(
            name="transaction_id",
            dtype="string",
            role=Role.IDENTIFIER,
            description="Synthetic primary key of the form 'DF-0000001'.",
        ),
        ColumnSpec(
            name="university_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="universities.university_id",
            description="Foreign key to universities.csv.",
        ),
        ColumnSpec(
            name="student_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="students.student_id",
            description="Foreign key to students.csv.",
        ),
        ColumnSpec(
            name="transaction_amount",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="transaction_features",
            min_value=0.0,
            description="Notional value of the simulated DeFi transaction.",
            unit="INR",
        ),
        ColumnSpec(
            name="liquidity_score",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="liquidity_features",
            min_value=0.0,
            max_value=1.0,
            description="Simulated liquidity score of the pool.",
        ),
        ColumnSpec(
            name="volatility_index",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="liquidity_features",
            min_value=0.0,
            max_value=1.0,
            description="Simulated volatility index.",
        ),
        ColumnSpec(
            name="collateral_ratio",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="collateral_features",
            min_value=1.05,
            max_value=3.00,
            description="Simulated collateral ratio at transaction time.",
        ),
        ColumnSpec(
            name="lending_activity",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="liquidity_features",
            min_value=0.0,
            max_value=1.0,
            description="Simulated lending intensity.",
        ),
        ColumnSpec(
            name="repayment_status",
            dtype="string",
            role=Role.FEATURE,
            feature_group="contract_features",
            allowed_values=DEFI_REPAYMENT_STATUSES,
            description="Repayment state at end of observation window.",
        ),
        ColumnSpec(
            name="smart_contract_risk",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="contract_features",
            min_value=0.0,
            max_value=1.0,
            description="Simulated smart-contract risk score.",
        ),
        ColumnSpec(
            name="transaction_timestamp",
            dtype="datetime64[ns]",
            role=Role.TIME,
            description="Simulated transaction time.",
        ),
        ColumnSpec(
            name="transaction_anomaly",
            dtype="boolean",
            role=Role.AUDIT,
            description=(
                "Injected anomaly flag for diagnostics only. Separate from "
                "financial_risk_label; not a target of E5."
            ),
        ),
        ColumnSpec(
            name="financial_risk_label",
            dtype="boolean",
            role=Role.TARGET,
            description=(
                "Primary target of E5. True when the latent risk score "
                "exceeds the configured threshold; class imbalance controlled "
                "by generator to approximately 8% positives."
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Dataset G — institutional_decisions
# ---------------------------------------------------------------------------

INSTITUTIONAL_DECISIONS: DatasetSpec = DatasetSpec(
    name="institutional_decisions",
    filename="institutional_decisions.csv",
    primary_key=("university_id", "period"),
    grain_description=(
        "One row per (university, monthly period). 24 periods per university."
    ),
    columns=(
        ColumnSpec(
            name="university_id",
            dtype="string",
            role=Role.IDENTIFIER,
            fk_target="universities.university_id",
            description="Foreign key to universities.csv.",
        ),
        ColumnSpec(
            name="period",
            dtype="Int64",
            role=Role.IDENTIFIER,
            min_value=1,
            max_value=24,
            description="Monthly period index (1 = first month of 2023-01).",
        ),
        ColumnSpec(
            name="marketing_efficiency",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_marketing",
            min_value=0.0,
            max_value=1.0,
            description="Aggregated marketing efficiency for the period.",
        ),
        ColumnSpec(
            name="engagement_index",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_engagement",
            min_value=0.0,
            max_value=1.0,
            description="Aggregated student engagement index for the period.",
        ),
        ColumnSpec(
            name="blockchain_trust_score",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_blockchain",
            min_value=0.0,
            max_value=1.0,
            description="Derived from ledger integrity and transaction anomaly rate.",
        ),
        ColumnSpec(
            name="token_adoption_rate",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_tokenomics",
            min_value=0.0,
            max_value=1.0,
            description="Fraction of students participating in the token programme.",
        ),
        ColumnSpec(
            name="financial_risk_score",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_defi",
            min_value=0.0,
            max_value=1.0,
            description="Aggregated DeFi-inspired risk score for the period.",
        ),
        ColumnSpec(
            name="fraud_probability",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_blockchain",
            min_value=0.0,
            max_value=1.0,
            description="Model-derived fraud probability at decision time.",
        ),
        ColumnSpec(
            name="admission_conversion_probability",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_marketing",
            min_value=0.0,
            max_value=1.0,
            description="Model-derived conversion probability at decision time.",
        ),
        ColumnSpec(
            name="retention_probability",
            dtype="Float64",
            role=Role.FEATURE,
            feature_group="domain_engagement",
            min_value=0.0,
            max_value=1.0,
            description="Model-derived retention probability at decision time.",
        ),
        ColumnSpec(
            name="institutional_performance_score",
            dtype="Float64",
            role=Role.TARGET,
            min_value=0.0,
            max_value=1.0,
            description="Primary target of E7.",
        ),
        ColumnSpec(
            name="recommended_decision",
            dtype="string",
            role=Role.POST_OUTCOME,
            allowed_values=RECOMMENDED_DECISIONS,
            description=(
                "Derived recommendation; a downstream outcome of the score. "
                "Excluded as a feature when predicting institutional performance."
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

DATASETS: dict[str, DatasetSpec] = {
    UNIVERSITIES.name: UNIVERSITIES,
    STUDENTS.name: STUDENTS,
    MARKETING_CAMPAIGNS.name: MARKETING_CAMPAIGNS,
    BLOCKCHAIN_TRANSACTIONS.name: BLOCKCHAIN_TRANSACTIONS,
    TOKEN_TRANSACTIONS.name: TOKEN_TRANSACTIONS,
    DEFI_TRANSACTIONS.name: DEFI_TRANSACTIONS,
    INSTITUTIONAL_DECISIONS.name: INSTITUTIONAL_DECISIONS,
}


def get_spec(name: str) -> DatasetSpec:
    """Return the spec for ``name``, raising if unknown."""
    try:
        return DATASETS[name]
    except KeyError as exc:
        raise ExperimentSchemaError(
            f"Unknown dataset '{name}'. Known: {sorted(DATASETS)}."
        ) from exc


def iter_specs() -> Iterator[DatasetSpec]:
    """Yield every dataset spec in canonical dependency order."""
    for name in (
        "universities",
        "students",
        "marketing_campaigns",
        "blockchain_transactions",
        "token_transactions",
        "defi_transactions",
        "institutional_decisions",
    ):
        yield DATASETS[name]


# ---------------------------------------------------------------------------
# Self-consistency check
# ---------------------------------------------------------------------------

def _self_check() -> None:
    """Validate internal consistency of the schema registry.

    Checks:

    - Every dataset's primary key exists and its columns are non-nullable.
    - Every foreign key resolves to a real dataset and column.
    - Every feature column has a non-empty feature_group.
    - No duplicate column names within a dataset.
    - Every feature_group is a non-empty string.
    """
    for name, spec in DATASETS.items():
        if not spec.columns:
            raise DatasetValidationError(f"Dataset '{name}' has no columns.")

        declared = set(spec.column_names())
        if len(declared) != len(spec.columns):
            raise DatasetValidationError(
                f"Dataset '{name}' has duplicate column names."
            )

        for pk in spec.primary_key:
            if pk not in declared:
                raise DatasetValidationError(
                    f"Dataset '{name}' primary key '{pk}' is not a declared column."
                )
            col = spec.column(pk)
            if col.nullable:
                raise DatasetValidationError(
                    f"Dataset '{name}' primary key '{pk}' must be non-nullable."
                )

        for fk_col, target_ds, target_col in spec.foreign_keys():
            if target_ds not in DATASETS:
                raise DatasetValidationError(
                    f"Dataset '{name}.{fk_col}': FK targets unknown dataset "
                    f"'{target_ds}'."
                )
            target = DATASETS[target_ds]
            if not target.has_column(target_col):
                raise DatasetValidationError(
                    f"Dataset '{name}.{fk_col}': FK targets unknown column "
                    f"'{target_ds}.{target_col}'."
                )

        for col in spec.columns:
            if col.role is Role.FEATURE and not col.feature_group:
                raise DatasetValidationError(
                    f"Dataset '{name}.{col.name}': feature columns require a group."
                )


_self_check()
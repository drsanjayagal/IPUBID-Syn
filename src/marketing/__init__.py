"""Marketing analytics for IPUBID-Syn.

Every function in this package:

- accepts either a ``pandas.DataFrame`` or a path to a CSV file,
- returns a ``dict[str, pd.DataFrame]``,
- is deterministic given its input,
- does not plot, write files, or access the filesystem beyond reading the
  input path,
- is exhaustively aggregated over the declared channel and campaign-type
  vocabularies from :mod:`src.data_generation.schema`.
"""

from __future__ import annotations

from .campaign_analytics import channel_summary, campaign_type_summary, full_analytics
from .conversion_analysis import (
    conversion_by_channel,
    conversion_by_campaign_type,
    funnel_by_channel,
    converted_rate_summary,
)
from .engagement_analysis import (
    engagement_correlation,
    engagement_by_program,
    engagement_by_study_year,
)
from .marketing_roi import (
    roi_by_channel,
    budget_efficiency_curve,
    marginal_return_table,
)

__all__ = [
    # campaign analytics
    "channel_summary",
    "campaign_type_summary",
    "full_analytics",
    # conversion
    "conversion_by_channel",
    "conversion_by_campaign_type",
    "funnel_by_channel",
    "converted_rate_summary",
    # engagement
    "engagement_correlation",
    "engagement_by_program",
    "engagement_by_study_year",
    # ROI
    "roi_by_channel",
    "budget_efficiency_curve",
    "marginal_return_table",
]
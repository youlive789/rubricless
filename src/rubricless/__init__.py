"""rubricless — rubric-free LLM evaluation from production feedback logs."""
__version__ = "0.0.13"  # defined first: evaluator records it in every manifest

from .audit import DisagreementAudit, cost_matrix, label_from_signals
from .calibration import LabeledDelta, gold_accuracy, ppi_delta, rank_agreement
from .candidate import INVALID, Candidate, parse_label
from .clients import AnthropicClient, LLMClient, OpenAIClient
from .constraints import HardConstraint, must_be_valid_label
from .estimators import Estimator, KNNEstimator, LLMInContextEstimator
from .evaluator import Evaluator, format_report
from .registry import RunRegistry, make_run_id
from .reward import RewardDef
from .router import Judgment, JudgmentRouter, exact_match
from .schema import SCHEMA_VERSION, LogRecord, json_schema
from .sources import DecisionSource, JSONLSource, LogSource, open_source

__all__ = [
    "AnthropicClient", "Candidate", "DecisionSource", "DisagreementAudit", "Estimator", "Evaluator", "HardConstraint", "INVALID",
    "JSONLSource", "Judgment", "JudgmentRouter", "KNNEstimator", "LLMClient", "LLMInContextEstimator", "LabeledDelta",
    "LogRecord", "LogSource", "OpenAIClient", "RewardDef", "RunRegistry", "SCHEMA_VERSION",
    "cost_matrix", "exact_match", "format_report", "gold_accuracy", "json_schema", "label_from_signals", "make_run_id",
    "must_be_valid_label", "open_source", "parse_label", "ppi_delta", "rank_agreement",
]

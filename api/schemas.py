"""Pydantic request/response schemas for the NIDS API."""


from pydantic import BaseModel, Field


class ConnectionRecord(BaseModel):
    """A single NSL-KDD-style network connection record. Any field omitted
    defaults to 0 / 'tcp' / 'SF' as appropriate — useful for quick manual
    testing where only a handful of features actually matter."""

    duration: float = 0
    protocol_type: str = "tcp"
    service: str = "http"
    flag: str = "SF"
    src_bytes: float = 0
    dst_bytes: float = 0
    land: int = 0
    wrong_fragment: int = 0
    urgent: int = 0
    hot: int = 0
    num_failed_logins: int = 0
    logged_in: int = 0
    num_compromised: int = 0
    root_shell: int = 0
    su_attempted: int = 0
    num_root: int = 0
    num_file_creations: int = 0
    num_shells: int = 0
    num_access_files: int = 0
    num_outbound_cmds: int = 0
    is_host_login: int = 0
    is_guest_login: int = 0
    count: int = 1
    srv_count: int = 1
    serror_rate: float = 0
    srv_serror_rate: float = 0
    rerror_rate: float = 0
    srv_rerror_rate: float = 0
    same_srv_rate: float = 1
    diff_srv_rate: float = 0
    srv_diff_host_rate: float = 0
    dst_host_count: int = 1
    dst_host_srv_count: int = 1
    dst_host_same_srv_rate: float = 1
    dst_host_diff_srv_rate: float = 0
    dst_host_same_src_port_rate: float = 0
    dst_host_srv_diff_host_rate: float = 0
    dst_host_serror_rate: float = 0
    dst_host_srv_serror_rate: float = 0
    dst_host_rerror_rate: float = 0
    dst_host_srv_rerror_rate: float = 0

    model_config = {
        "json_schema_extra": {
            "example": {
                "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
                "src_bytes": 491, "dst_bytes": 300, "logged_in": 1, "count": 2, "srv_count": 2,
                "same_srv_rate": 1.0, "dst_host_count": 150, "dst_host_srv_count": 25,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="'normal' or 'anomaly'")
    is_attack: bool
    confidence: float = Field(..., description="Model confidence in the predicted label")
    attack_probability: float = Field(..., description="Raw P(attack) from the binary classifier")
    attack_family: str = Field(..., description="normal | DoS | Probe | R2L | U2R")
    unsupervised_outlier: bool = Field(..., description="Isolation Forest outlier flag (label-free signal)")


class BatchPredictRequest(BaseModel):
    records: list[ConnectionRecord]


class BatchPredictResponse(BaseModel):
    results: list[PredictionResponse]
    summary: dict


class ShapFeatureContribution(BaseModel):
    feature: str
    shap_value: float


class ExplainResponse(BaseModel):
    supported: bool
    base_value: float | None = None
    top_features: list[ShapFeatureContribution] | None = None
    reason: str | None = None


class HealthResponse(BaseModel):
    status: str
    champion_model: str
    trained_on: str
    n_features: int


class MetricsResponse(BaseModel):
    trained_on: str
    n_features: int
    attack_families: list[str]
    champion_binary_model: str
    binary_models: dict
    multiclass_model: dict
    anomaly_detector: dict

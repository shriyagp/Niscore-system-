import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def sample_normal_record():
    return {
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
        "src_bytes": 491, "dst_bytes": 300, "land": 0, "wrong_fragment": 0, "urgent": 0,
        "hot": 0, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
        "root_shell": 0, "su_attempted": 0, "num_root": 0, "count": 2, "srv_count": 2,
        "serror_rate": 0, "srv_serror_rate": 0, "rerror_rate": 0, "srv_rerror_rate": 0,
        "same_srv_rate": 1, "diff_srv_rate": 0, "srv_diff_host_rate": 0,
        "dst_host_count": 150, "dst_host_srv_count": 25,
    }


@pytest.fixture
def sample_dos_record():
    return {
        "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "S0",
        "src_bytes": 0, "dst_bytes": 0, "logged_in": 0, "count": 511, "srv_count": 511,
        "serror_rate": 1.0, "srv_serror_rate": 1.0, "same_srv_rate": 1.0,
        "dst_host_count": 255, "dst_host_srv_count": 255,
        "dst_host_serror_rate": 1.0, "dst_host_srv_serror_rate": 1.0,
    }

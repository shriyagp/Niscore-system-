"""
Canonical NSL-KDD column schema.

The raw KDDTrain+/KDDTest+ .txt files ship with no header row, so the
column order below (the official NSL-KDD feature list) is required to
correctly interpret every file we read.
"""

FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

# The raw files append two trailing columns after the 41 features:
# the textual attack label, and a numeric "difficulty" score (NSL-KDD-specific).
ALL_COLUMNS = FEATURE_COLUMNS + ["class", "difficulty"]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
TARGET_COL = "class"

# Maps every one of the 40 attack labels found in NSL-KDD (train + test,
# including the 17 attacks that ONLY appear in the test set to evaluate
# generalisation to unseen attacks) into 4 canonical families.
ATTACK_FAMILY_MAP = {
    "normal": "normal",
    # Denial of Service
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Surveillance / Probing
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # Remote to Local
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # User to Root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

LOG_TRANSFORM_COLS = ["src_bytes", "dst_bytes", "num_compromised", "num_root", "duration"]

DROP_COLS = ["difficulty"]

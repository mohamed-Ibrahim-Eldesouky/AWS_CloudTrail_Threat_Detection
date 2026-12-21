"""Feature engineering for CloudTrail events. Uses ONLY fields available at prediction time.
Never uses: attack_name, should_sample, eventID, requestID, account/principal IDs, raw IP, raw eventTime."""
import ipaddress
import numpy as np
import pandas as pd

CAT_COLS = ["eventSource", "eventName", "identity_type", "awsRegion",
            "eventCategory", "ua_family", "ip_kind"]
NUM_BASE = ["readOnly", "has_error"]
NUM_BEHAVIOR = ["epm_ident", "epm_ident_name", "buckets_per_min", "names_per_min"]
REQUIRED_RAW = ["eventTime", "eventSource", "eventName", "awsRegion",
                "sourceIPAddress", "userAgent"]


def _ua_family(ua):
    u = str(ua)
    if u.endswith(".amazonaws.com") and " " not in u: return "aws_service"
    if "Boto3" in u or "Botocore" in u: return "boto3"
    if "aws-cli" in u: return "aws_cli"
    if "Mozilla" in u: return "browser"
    if "AWS Internal" in u or "AWS_Internal" in u: return "aws_internal"
    if u in ("nan", "None", ""): return "none"
    return "other"


def _ip_kind(ip):
    s = str(ip)
    if s.endswith(".amazonaws.com") or s.endswith(".amazonaws.com."): return "aws_service"
    try:
        a = ipaddress.ip_address(s)
        return "private" if a.is_private else "public"
    except ValueError:
        return "other"


def validate_raw(df):
    missing = [c for c in REQUIRED_RAW if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("Empty input: no events.")
    t = pd.to_datetime(df["eventTime"], errors="coerce", utc=True)
    if t.isna().any():
        raise ValueError(f"{int(t.isna().sum())} events have an invalid eventTime.")
    return t


def build_features(df):
    """Raw json_normalize'd CloudTrail records -> model feature frame (fixed schema)."""
    t = validate_raw(df)
    g = lambda c, d=np.nan: df[c] if c in df.columns else pd.Series(d, index=df.index)
    out = pd.DataFrame(index=df.index)
    out["eventSource"] = g("eventSource").astype(str)
    out["eventName"] = g("eventName").astype(str)
    out["identity_type"] = g("userIdentity.type", "Unknown").fillna("Unknown").astype(str)
    out["awsRegion"] = g("awsRegion").astype(str)
    out["eventCategory"] = g("eventCategory", "Unknown").fillna("Unknown").astype(str)
    out["ua_family"] = g("userAgent").map(_ua_family)
    out["ip_kind"] = g("sourceIPAddress").map(_ip_kind)
    out["readOnly"] = g("readOnly", False).fillna(False).astype(bool).astype(int)
    out["has_error"] = g("errorCode").notna().astype(int)
    # behavioural features: how much one identity does within the same minute
    ident = out["identity_type"] + "|" + g("sourceIPAddress").astype(str)
    minute = t.dt.floor("min")
    k = pd.DataFrame({"ident": ident, "minute": minute, "name": out["eventName"],
                      "bucket": g("requestParameters.bucketName").astype(object)})
    out["epm_ident"] = k.groupby(["ident", "minute"])["name"].transform("size")
    out["epm_ident_name"] = k.groupby(["ident", "name", "minute"])["name"].transform("size")
    out["buckets_per_min"] = k.groupby(["ident", "minute"])["bucket"].transform("nunique")
    out["names_per_min"] = k.groupby(["ident", "minute"])["name"].transform("nunique")
    return out[CAT_COLS + NUM_BASE + NUM_BEHAVIOR]

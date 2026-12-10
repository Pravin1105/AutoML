import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict

SENSITIVE_KEY_PATTERN = re.compile(r"(password|secret|token|api_key|authorization|credential)", re.IGNORECASE)
URL_CREDENTIAL_RE = re.compile(r"://[^/\s:@]+:[^/\s@]+@")
BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
API_KEY_VALUE_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|api_key|apikey|authorization|credential)\s*[:=]\s*['\"]?[^\s'\";,]+['\"]?"
)
KNOWN_TOKEN_RE = re.compile(
    r"\b(AIza[0-9A-Za-z_\-]{20,}|sk-[0-9A-Za-z_\-]{16,}|gsk_[0-9A-Za-z_\-]{16,}|ghp_[0-9A-Za-z]{20,})\b"
)
ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s'\";,]+|/(?:Users|home|app|tmp|var|etc|opt)/[^\s'\";,]+)")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(text: str, max_length: int = 300) -> str:
    """Redact credentials, tokens, paths, and control characters from untrusted text."""
    cleaned = CONTROL_CHARS_RE.sub(" ", text or "")
    cleaned = URL_CREDENTIAL_RE.sub("://[REDACTED]@", cleaned)
    cleaned = BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = API_KEY_VALUE_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", cleaned)
    cleaned = KNOWN_TOKEN_RE.sub("[REDACTED]", cleaned)
    cleaned = ABS_PATH_RE.sub("[PATH]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_length]


def redact_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """Redact sensitive keys and values from structured log payloads."""
    sanitized: Dict[str, Any] = {}
    for key, value in data.items():
        if SENSITIVE_KEY_PATTERN.search(key):
            sanitized[key] = "[REDACTED]"
        elif isinstance(value, dict):
            sanitized[key] = redact_dict(value)
        elif isinstance(value, str):
            sanitized[key] = sanitize_text(value, max_length=500)
        else:
            sanitized[key] = value
    return sanitized


class JsonFormatter(logging.Formatter):
    """Structured JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload["details"] = redact_dict(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with structured JSON output."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root_logger.handlers = [handler]


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

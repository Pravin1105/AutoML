import React from "react";
import type { RunStatus } from "../types/api";

interface StatusBadgeProps {
  status: RunStatus | string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status }) => {
  let variant = "status-badge--neutral";
  if (status === "completed" || status === "approved") {
    variant = "status-badge--green";
  } else if (status === "running" || status === "budget_exhausted") {
    variant = "status-badge--amber";
  } else if (status === "failed") {
    variant = "status-badge--red";
  }

  return <span className={`status-badge ${variant}`}>{status}</span>;
};

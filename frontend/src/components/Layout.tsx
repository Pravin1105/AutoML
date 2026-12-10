import React from "react";
import { StatusBadge } from "./StatusBadge";

export type NavSection = "new-run" | "run-history" | "approved-models";
export type ThemeMode = "light" | "dark";
export type WorkflowStep = "Upload" | "Configure" | "Run" | "Review" | "Approve";

interface LayoutProps {
  activeSection: NavSection;
  onNavigate: (section: NavSection) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  activeContextLabel: string;
  statusLabel: string;
  currentStep: WorkflowStep;
  primaryAction?: { label: string; onClick: () => void; disabled?: boolean } | null;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ id: NavSection; label: string }> = [
  { id: "new-run", label: "New Run" },
  { id: "run-history", label: "Run History" },
  { id: "approved-models", label: "Approved Models" },
];

const WORKFLOW_STEPS: WorkflowStep[] = ["Upload", "Configure", "Run", "Review", "Approve"];

export const Layout: React.FC<LayoutProps> = ({
  activeSection,
  onNavigate,
  theme,
  onToggleTheme,
  activeContextLabel,
  statusLabel,
  currentStep,
  primaryAction,
  children,
}) => {
  const currentIdx = WORKFLOW_STEPS.indexOf(currentStep);

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Primary navigation">
        <div className="brand">AutoML Agent</div>
        <nav className="nav-list">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="nav-button"
              aria-current={activeSection === item.id ? "page" : undefined}
              onClick={() => onNavigate(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </aside>

      <div className="main-area">
        <header className="header">
          <div className="header-context">
            <h1 className="header-title">{activeContextLabel}</h1>
            <StatusBadge status={statusLabel} />
          </div>
          <div className="header-actions">
            <button
              type="button"
              className="btn"
              onClick={onToggleTheme}
              aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
            >
              {theme === "light" ? "Dark theme" : "Light theme"}
            </button>
            {primaryAction && (
              <button
                type="button"
                className="btn btn--primary"
                disabled={primaryAction.disabled}
                onClick={primaryAction.onClick}
              >
                {primaryAction.label}
              </button>
            )}
          </div>
        </header>

        <div className="stepper" aria-label="Workflow steps">
          {WORKFLOW_STEPS.map((step, idx) => {
            const cls =
              idx < currentIdx
                ? "step-pill step-pill--done"
                : idx === currentIdx
                ? "step-pill step-pill--active"
                : "step-pill";
            return (
              <span key={step} className={cls}>
                {idx + 1}. {step}
              </span>
            );
          })}
        </div>

        <main className="workspace">{children}</main>
      </div>
    </div>
  );
};

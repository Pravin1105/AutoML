import React, { useCallback, useEffect, useState } from "react";
import { Layout, NavSection, ThemeMode, WorkflowStep } from "./components/Layout";
import { ActiveRunScreen } from "./screens/ActiveRunScreen";
import { ApprovedModelsScreen } from "./screens/ApprovedModelsScreen";
import { NewRunScreen } from "./screens/NewRunScreen";
import { RunHistoryScreen } from "./screens/RunHistoryScreen";
import { RunResultsScreen } from "./screens/RunResultsScreen";
import type {
  ApprovedModelResponse,
  DatasetConfigurationResponse,
  DatasetResponse,
  RunResponse,
} from "./types/api";

type RunSubView = "setup" | "active" | "results";
const TERMINAL_STATUSES = new Set(["completed", "failed", "cancelled", "budget_exhausted"]);

export const App: React.FC = () => {
  const [activeSection, setActiveSection] = useState<NavSection>("new-run");
  const [runSubView, setRunSubView] = useState<RunSubView>("setup");

  const [dataset, setDataset] = useState<DatasetResponse | null>(null);
  const [configuration, setConfiguration] = useState<DatasetConfigurationResponse | null>(null);
  const [activeRun, setActiveRun] = useState<RunResponse | null>(null);

  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = typeof window !== "undefined" ? window.localStorage?.getItem("automl-theme") : null;
    return saved === "dark" ? "dark" : "light";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage?.setItem("automl-theme", theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === "light" ? "dark" : "light"));
  };

  const handleNavigate = (section: NavSection) => {
    setActiveSection(section);
    if (section === "new-run" && !activeRun) {
      setRunSubView("setup");
    }
  };

  const handleDatasetUploaded = (ds: DatasetResponse) => {
    setDataset(ds);
    setConfiguration(null);
    setActiveRun(null);
  };

  const handleRunCreated = (run: RunResponse) => {
    setActiveRun(run);
    setRunSubView("active");
    setActiveSection("new-run");
  };

  const handleRunUpdated = useCallback((updated: RunResponse) => {
    setActiveRun(updated);
  }, []);

  const handleOpenRunFromHistory = (run: RunResponse) => {
    setActiveRun(run);
    setActiveSection("new-run");
    setRunSubView(TERMINAL_STATUSES.has(run.status) ? "results" : "active");
  };

  const handleApproved = (model: ApprovedModelResponse) => {
    setActiveRun((prev) => (prev ? { ...prev, approved_model_id: model.id } : prev));
  };

  let currentStep: WorkflowStep = "Upload";
  if (activeRun) {
    if (activeRun.approved_model_id) {
      currentStep = "Approve";
    } else if (runSubView === "results" || TERMINAL_STATUSES.has(activeRun.status)) {
      currentStep = "Review";
    } else {
      currentStep = "Run";
    }
  } else if (dataset) {
    currentStep = "Configure";
  }

  const contextLabel = activeRun
    ? `Run ${activeRun.id.slice(0, 8)}`
    : dataset
    ? dataset.name
    : "No active dataset";

  const statusLabel = activeRun ? activeRun.status : dataset ? "configured" : "ready";

  const primaryAction =
    activeSection === "new-run" && runSubView !== "setup"
      ? {
          label: "Start Another Run",
          onClick: () => {
            setActiveRun(null);
            setRunSubView("setup");
          },
        }
      : null;

  return (
    <Layout
      activeSection={activeSection}
      onNavigate={handleNavigate}
      theme={theme}
      onToggleTheme={toggleTheme}
      activeContextLabel={contextLabel}
      statusLabel={statusLabel}
      currentStep={currentStep}
      primaryAction={primaryAction}
    >
      {activeSection === "new-run" && runSubView === "setup" && (
        <NewRunScreen
          dataset={dataset}
          configuration={configuration}
          onDatasetUploaded={handleDatasetUploaded}
          onConfigured={setConfiguration}
          onRunCreated={handleRunCreated}
        />
      )}

      {activeSection === "new-run" && runSubView === "active" && activeRun && (
        <ActiveRunScreen
          run={activeRun}
          onRunUpdated={handleRunUpdated}
          onViewResults={() => setRunSubView("results")}
        />
      )}

      {activeSection === "new-run" && runSubView === "results" && activeRun && (
        <RunResultsScreen
          run={activeRun}
          onApproved={handleApproved}
          onGoToApprovedModels={() => setActiveSection("approved-models")}
        />
      )}

      {activeSection === "run-history" && (
        <RunHistoryScreen onOpenRun={handleOpenRunFromHistory} />
      )}

      {activeSection === "approved-models" && <ApprovedModelsScreen />}
    </Layout>
  );
};

export default App;

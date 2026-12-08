import type { ReactNode } from "react";
import { Icon } from "./Icon";
import type { Loadable } from "../lib/data";

export function Skeleton({ height = 280, label = "Loading" }: { height?: number; label?: string }) {
  return (
    <div className="skeleton" style={{ height }} role="status" aria-live="polite">
      <span className="sr-only">{label}…</span>
    </div>
  );
}

export function ErrorState({ title, detail, onRetry }: { title: string; detail: ReactNode; onRetry?: () => void }) {
  return (
    <div className="state state-error" role="alert">
      <Icon name="alert" />
      <div>
        <p className="state-title">{title}</p>
        <p className="state-detail">{detail}</p>
        {onRetry && (
          <button type="button" className="btn btn-quiet" onClick={onRetry}>
            <Icon name="refresh" size={16} /> Try again
          </button>
        )}
      </div>
    </div>
  );
}

export function EmptyState({ title, detail }: { title: string; detail: ReactNode }) {
  return (
    <div className="state state-empty" role="status">
      <Icon name="info" />
      <div>
        <p className="state-title">{title}</p>
        <p className="state-detail">{detail}</p>
      </div>
    </div>
  );
}

/** Renders loading / error states for a report; calls children only when data is ready. */
export function ReportGate<T>({
  state,
  retry,
  file,
  height,
  children,
}: {
  state: Loadable<T>;
  retry: () => void;
  file: string;
  height?: number;
  children: (data: T) => ReactNode;
}) {
  if (state.status === "loading") return <Skeleton height={height} label={`Loading ${file}`} />;
  if (state.status === "error")
    return (
      <ErrorState
        title="Couldn't load this report"
        detail={
          <>
            {state.message}. Run <code>make eval</code> (and <code>make loadtest</code> for speed), then
            restart the app so it copies fresh files from <code>reports/</code>.
          </>
        }
        onRetry={retry}
      />
    );
  return <>{children(state.data)}</>;
}

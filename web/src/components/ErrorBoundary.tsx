import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
  name: string;
}
interface State {
  error: Error | null;
}

/** Keeps one broken view (e.g. a stale data file) from blanking the whole app. */
export class ViewBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`[${this.props.name}]`, error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="view">
        <div className="state state-error" role="alert">
          <p className="state-title">This view could not be drawn</p>
          <p className="state-detail">
            Its data file is probably out of date. Run <code>npm run sync</code> in <code>web/</code> (or{" "}
            <code>make eval</code> first if the reports are missing), then reload. Details: {this.state.error.message}
          </p>
          <button type="button" className="btn" onClick={() => this.setState({ error: null })}>
            Try again
          </button>
        </div>
      </div>
    );
  }
}

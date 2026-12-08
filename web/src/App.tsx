import { useEffect, useRef, useState, type ComponentType } from "react";
import { ViewBoundary } from "./components/ErrorBoundary";
import { Icon } from "./components/Icon";
import { useReport, type Summary } from "./lib/data";
import { fmtInt } from "./lib/format";
import { CalibrationView } from "./views/Calibration";
import { DriversView } from "./views/Drivers";
import { MoneyView } from "./views/Money";
import { PriceView } from "./views/Price";
import { SpeedView } from "./views/Speed";

const VIEWS: { id: string; label: string; icon: string; View: ComponentType }[] = [
  { id: "price", label: "Price an impression", icon: "price", View: PriceView },
  { id: "calibration", label: "Calibration", icon: "calibration", View: CalibrationView },
  { id: "money", label: "Money", icon: "money", View: MoneyView },
  { id: "speed", label: "Speed", icon: "speed", View: SpeedView },
  { id: "drivers", label: "What drives the model", icon: "drivers", View: DriversView },
];

type Theme = "system" | "light" | "dark";

function readHash(): string {
  const h = window.location.hash.replace(/^#\/?/, "");
  return VIEWS.some((v) => v.id === h) ? h : "price";
}

function storedTheme(): Theme {
  try {
    const t = window.localStorage.getItem("bid-explorer-theme");
    return t === "light" || t === "dark" ? t : "system";
  } catch {
    return "system";
  }
}

export default function App() {
  const [route, setRoute] = useState(readHash);
  const [theme, setTheme] = useState<Theme>(storedTheme);
  const mainRef = useRef<HTMLElement>(null);
  const first = useRef(true);

  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const label = VIEWS.find((v) => v.id === route)?.label ?? "";
    document.title = `${label} · Bid Explorer`;
    if (first.current) {
      first.current = false;
      return;
    }
    mainRef.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }, [route]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    try {
      if (theme === "system") window.localStorage.removeItem("bid-explorer-theme");
      else window.localStorage.setItem("bid-explorer-theme", theme);
    } catch {
      /* storage blocked: theme still applies for this visit */
    }
  }, [theme]);

  const nextTheme: Record<Theme, Theme> = { system: "light", light: "dark", dark: "system" };
  const themeLabel: Record<Theme, string> = { system: "Theme: match system", light: "Theme: light", dark: "Theme: dark" };
  const { View } = VIEWS.find((v) => v.id === route) ?? VIEWS[0];

  return (
    <div className="shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="topbar">
        <a className="brand" href="#price" aria-label="Bid Explorer, go to Price an impression">
          <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true" className="brand-mark">
            <rect x="2" y="12" width="4" height="8" rx="1" />
            <rect x="9" y="7" width="4" height="13" rx="1" />
            <rect x="16" y="2" width="4" height="18" rx="1" />
          </svg>
          <span>Bid Explorer</span>
        </a>
        <Lineage />
        <button
          type="button"
          className="btn btn-icon"
          onClick={() => setTheme(nextTheme[theme])}
          aria-label={`${themeLabel[theme]}. Switch to ${themeLabel[nextTheme[theme]].replace("Theme: ", "")}`}
          title={themeLabel[theme]}
        >
          <Icon name={theme === "system" ? "system" : theme === "light" ? "sun" : "moon"} />
        </button>
      </header>
      <nav className="sidenav" aria-label="Views">
        <ul>
          {VIEWS.map((v) => (
            <li key={v.id}>
              <a href={`#${v.id}`} aria-current={route === v.id ? "page" : undefined}>
                <Icon name={v.icon} />
                <span>{v.label}</span>
              </a>
            </li>
          ))}
        </ul>
      </nav>
      <main id="main" ref={mainRef} tabIndex={-1}>
        <ViewBoundary key={route} name={route}>
          <View />
        </ViewBoundary>
      </main>
    </div>
  );
}

function Lineage() {
  const [s] = useReport<Summary>("summary.json");
  if (s.status !== "ready") return <span className="lineage" />;
  const l = s.data.lineage;
  return (
    <p className="lineage">
      <span>Test window: {fmtInt(s.data.n_test)} impressions</span>
      <span className="lineage-ids" title="Run lineage: git commit, data hash, config hash">
        git <code>{l.git_sha}</code> · data <code>{l.data_sha}</code> · config <code>{l.config_hash}</code>
      </span>
    </p>
  );
}

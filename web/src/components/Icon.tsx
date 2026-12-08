/** One authored icon set: 20px grid, 1.6 stroke, round caps. Decorative unless labelled. */
const PATHS: Record<string, string> = {
  price: "M4 10.5 10.5 4H16v5.5L9.5 16zM13 7.2h.01",
  calibration: "M4 16 16 4M4 16h12M4 16V4M7.5 11.5l.01 0M11 9.5l.01 0M13.5 6l.01 0",
  money: "M3 6.5h14v8H3zM10 12.5a2 2 0 1 0 0-4 2 2 0 0 0 0 4M5.5 8.5v2M14.5 8.5v2",
  speed: "M10 16a6 6 0 1 1 6-6M10 10l3.5-3M3.5 16h13",
  drivers: "M4 5h9M4 10h12M4 15h6",
  sun: "M10 13.2a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4M10 2.5v1.6M10 15.9v1.6M2.5 10h1.6M15.9 10h1.6M4.7 4.7l1.1 1.1M14.2 14.2l1.1 1.1M4.7 15.3l1.1-1.1M14.2 5.8l1.1-1.1",
  moon: "M16 12.2A6.5 6.5 0 0 1 7.8 4a6.5 6.5 0 1 0 8.2 8.2",
  system: "M3 4.5h14v9H3zM7.5 16.5h5M10 13.5v3",
  up: "M10 15.5v-11M5.5 9 10 4.5 14.5 9",
  down: "M10 4.5v11M5.5 11 10 15.5 14.5 11",
  dot: "M10 11a1 1 0 1 0 0-2 1 1 0 0 0 0 2",
  alert: "M10 3.5 17.5 16h-15zM10 8.5v3.5M10 14.2v.01",
  check: "M4.5 10.5 8.2 14 15.5 6",
  info: "M10 17a7 7 0 1 0 0-14 7 7 0 0 0 0 14M10 9.2V14M10 6.4v.01",
  shuffle: "M3 6h3.5l7 8H17M3 14h3.5l1.8-2M11.7 8l1.8-2H17M15 4l2 2-2 2M15 12l2 2-2 2",
  prev: "M12.5 4.5 7 10l5.5 5.5",
  next: "M7.5 4.5 13 10l-5.5 5.5",
  play: "M6.5 4.5v11l9-5.5z",
  refresh: "M16 10a6 6 0 1 1-1.8-4.3M16 3.5v3.2h-3.2",
  chart: "M4 16V9M8.5 16V5M13 16v-5M3 16.5h14",
  table: "M3.5 4.5h13v11h-13zM3.5 8.5h13M3.5 12h13M8 8.5v7",
};

export function Icon({ name, size = 18, label }: { name: keyof typeof PATHS | string; size?: number; label?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden={label ? undefined : true}
      role={label ? "img" : undefined}
      aria-label={label}
      focusable="false"
      className="icon"
    >
      <path d={PATHS[name] ?? PATHS.dot} />
    </svg>
  );
}

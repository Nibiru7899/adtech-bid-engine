import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

/**
 * A term with a plain-language definition. The definition is always in the accessibility tree
 * (aria-describedby) and appears visually on hover or keyboard focus; Escape dismisses it.
 */
export function Term({ tip, children }: { tip: string; children: ReactNode }) {
  const id = useId();
  const ref = useRef<HTMLSpanElement>(null);
  const tipRef = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ x: number; y: number; below: boolean }>({ x: 0, y: 0, below: false });

  const place = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const below = r.top < 120;
    setPos({ x: r.left + r.width / 2, y: below ? r.bottom + 8 : r.top - 8, below });
  }, []);

  useLayoutEffect(() => {
    if (!open || !tipRef.current) return;
    const t = tipRef.current.getBoundingClientRect();
    const margin = 12;
    let dx = 0;
    if (t.left < margin) dx = margin - t.left;
    else if (t.right > window.innerWidth - margin) dx = window.innerWidth - margin - t.right;
    if (dx) tipRef.current.style.translate = `${dx}px 0`;
  }, [open, pos]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    const onScroll = () => setOpen(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [open]);

  const show = () => {
    place();
    setOpen(true);
  };

  return (
    <>
      <span
        ref={ref}
        className="term"
        tabIndex={0}
        aria-describedby={id}
        onMouseEnter={show}
        onMouseLeave={() => setOpen(false)}
        onFocus={show}
        onBlur={() => setOpen(false)}
      >
        {children}
      </span>
      <span id={id} className="sr-only">
        {tip}
      </span>
      {open &&
        createPortal(
          <span
            ref={tipRef}
            className={`term-tip${pos.below ? " below" : ""}`}
            style={{ left: pos.x, top: pos.y }}
            aria-hidden="true"
          >
            {tip}
          </span>,
          document.body,
        )}
    </>
  );
}

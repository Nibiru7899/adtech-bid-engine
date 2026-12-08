/** Plain-language names for model features and metric definitions, shared by every view. */

const FEATURE_NAMES: Record<string, string> = {
  f_campaign: "Which campaign it is",
  f_camp_rate_asof: "Campaign's conversion rate so far",
  f_camp_n_matured: "How much campaign history exists",
  f_user_n_imps: "Ads this person has already seen",
  f_user_first_seen: "First time we see this person",
  f_user_secs_since_last: "Time since this person's last ad",
  f_ctx_tslc: "Time since this person's last click",
  f_time_day_sin: "Time of day (cycle, part 1)",
  f_time_day_cos: "Time of day (cycle, part 2)",
  f_time_dow: "Day of the week",
};

export function featureName(f: string): string {
  const cat = f.match(/^f_cat(\d)$/);
  if (cat) return `Hidden field ${cat[1]}`;
  return FEATURE_NAMES[f] ?? f;
}

export const HIDDEN_FIELD_NOTE =
  "Hidden fields 1–9 are ad and context attributes that Criteo anonymised. The model sees their values but nobody knows what they mean.";

/** "the cat3 setting lowers the chance" -> "Hidden field 3 lowers the chance". */
export function reasonText(r: string): { text: string; direction: "up" | "down" | "neutral" } {
  const text = r
    .replace(/\bthe cat(\d) setting\b/gi, "hidden field $1")
    .replace(/^./, (c) => c.toUpperCase());
  const lower = r.toLowerCase();
  const down = /lowers|not to convert|tends not|less likely/.test(lower);
  const up = !down && /raises|suits|tends to convert|converted well|many of our ads|more likely/.test(lower);
  return { text, direction: down ? "down" : up ? "up" : "neutral" };
}

export const METRIC_TIPS: Record<string, string> = {
  LogLoss: "Average surprise at what really happened. Lower is better.",
  NE: "Normalized entropy: our log loss divided by the log loss of always guessing the average rate. Below 1 means we beat the guess.",
  "PR-AUC": "How well the model ranks the rare converters near the top. Higher is better.",
  "ROC-AUC": "Chance that a random converter is ranked above a random non-converter. 0.5 is a coin flip.",
  ECE: "Calibration error: the average gap between the predicted rate and the real rate across 20 equal-size groups. Lower is better.",
  "Σp/Σy": "Predicted conversions divided by real ones. 1.000 means the totals match.",
};

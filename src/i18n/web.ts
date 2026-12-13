/** Browser-native localization helpers. No global locale mutation or dependency. */
export type TextDirection = "ltr" | "rtl";

const RTL_LANGUAGES = new Set(["ar", "dv", "fa", "he", "ku", "ps", "ur", "yi"]);

export function normalizeLocale(locale: string, fallback = "en"): string {
  const candidate = (locale || fallback).trim().replace(/_/g, "-");
  try {
    const canonical = Intl.getCanonicalLocales(candidate)[0];
    if (!canonical) throw new RangeError("Empty locale");
    return canonical;
  } catch {
    throw new RangeError(`Invalid locale tag: ${locale}`);
  }
}

export function directionForLocale(locale: string): TextDirection {
  const language = normalizeLocale(locale).split("-")[0].toLowerCase();
  return RTL_LANGUAGES.has(language) ? "rtl" : "ltr";
}

export interface LocaleRuntimeOptions {
  locale: string;
  timeZone?: string;
  numberingSystem?: string;
  calendar?: string;
}

/** Immutable formatter bundle; formatter instances are safe to reuse. */
export class LocaleRuntime {
  readonly locale: string;
  readonly direction: TextDirection;
  readonly timeZone?: string;
  private readonly numberFormatter: Intl.NumberFormat;
  private readonly percentFormatter: Intl.NumberFormat;
  private readonly dateFormatter: Intl.DateTimeFormat;
  private readonly dateTimeFormatter: Intl.DateTimeFormat;

  constructor(options: LocaleRuntimeOptions) {
    this.locale = normalizeLocale(options.locale);
    this.direction = directionForLocale(this.locale);
    this.timeZone = options.timeZone;
    const intlOptions = {
      ...(options.timeZone ? { timeZone: options.timeZone } : {}),
      ...(options.numberingSystem ? { numberingSystem: options.numberingSystem } : {}),
      ...(options.calendar ? { calendar: options.calendar } : {}),
    };
    this.numberFormatter = new Intl.NumberFormat(this.locale, intlOptions);
    this.percentFormatter = new Intl.NumberFormat(this.locale, {
      ...intlOptions, style: "percent",
    });
    this.dateFormatter = new Intl.DateTimeFormat(this.locale, {
      ...intlOptions, dateStyle: "medium",
    });
    this.dateTimeFormatter = new Intl.DateTimeFormat(this.locale, {
      ...intlOptions, dateStyle: "medium", timeStyle: "short",
    });
  }

  formatNumber(value: number): string {
    if (!Number.isFinite(value)) throw new RangeError("Number must be finite");
    return this.numberFormatter.format(value);
  }

  formatPercent(value: number): string {
    if (!Number.isFinite(value)) throw new RangeError("Number must be finite");
    return this.percentFormatter.format(value);
  }

  formatDate(value: Date): string {
    this.assertValidDate(value);
    return this.dateFormatter.format(value);
  }

  formatDateTime(value: Date): string {
    this.assertValidDate(value);
    return this.dateTimeFormatter.format(value);
  }

  applyTo(root: HTMLElement): void {
    root.lang = this.locale;
    root.dir = this.direction;
    root.dataset.textDirection = this.direction;
  }

  private assertValidDate(value: Date): void {
    if (!(value instanceof Date) || Number.isNaN(value.getTime())) {
      throw new RangeError("A valid Date instance is required");
    }
  }
}

/** Prefer logical CSS properties; this helper exposes stable direction metadata. */
export function applyDocumentLocale(root: HTMLElement, locale: string): LocaleRuntime {
  const runtime = new LocaleRuntime({ locale });
  runtime.applyTo(root);
  return runtime;
}

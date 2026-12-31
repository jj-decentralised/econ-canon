import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ELLIPSIS,
  EM_DASH,
  EN_DASH,
  FORMAT_LOCALE,
  FORMAT_TIME_ZONE,
  NBSP,
  UNICODE_MINUS,
  formatBytes,
  formatCompactNumber,
  formatDateUtc,
  formatDoiHref,
  formatInteger,
  formatNumber,
  formatPValue,
  formatPercent,
  formatSignedNumber,
  formatSignedPercent,
  formatWithUnit,
  formatYearRange,
  isSafeHttpUrl,
  toCsv,
  triggerClientDownload,
} from "../format";

describe("format constants", () => {
  it("exports exact Unicode codepoints and en-GB / UTC defaults", () => {
    expect(UNICODE_MINUS).toBe("\u2212");
    expect(EN_DASH).toBe("\u2013");
    expect(EM_DASH).toBe("\u2014");
    expect(NBSP).toBe("\u00A0");
    expect(ELLIPSIS).toBe("\u2026");
    expect(FORMAT_LOCALE).toBe("en-GB");
    expect(FORMAT_TIME_ZONE).toBe("UTC");
  });
});

describe("formatNumber", () => {
  it("formats grouped numbers, fixed decimals, and Unicode minus", () => {
    expect(formatNumber(1234.5)).toBe("1,234.5");
    expect(formatNumber(1234.5, { decimals: 2 })).toBe("1,234.50");
    const neg = formatNumber(-1234.567);
    expect(neg).toBe(`${UNICODE_MINUS}1,234.57`);
    expect(neg.includes("-")).toBe(false);
    expect(formatNumber(1984, { useGrouping: false })).toBe("1984");
  });

  it("normalizes negative zero and tiny negatives rounding to zero", () => {
    expect(formatNumber(-0)).toBe("0");
    expect(formatNumber(-0, { decimals: 2 })).toBe("0.00");
    expect(formatNumber(-0.0001, { decimals: 2 })).toBe("0.00");
    expect(formatNumber(-0.0049, { decimals: 2 })).toBe("0.00");
    expect(formatNumber(-0.005, { decimals: 2 })).toBe(`${UNICODE_MINUS}0.01`);
  });

  it("returns fallback for non-finite and nullish inputs", () => {
    expect(formatNumber(null)).toBe(EM_DASH);
    expect(formatNumber(undefined)).toBe(EM_DASH);
    expect(formatNumber(Number.NaN)).toBe(EM_DASH);
    expect(formatNumber(Number.POSITIVE_INFINITY)).toBe(EM_DASH);
    expect(formatNumber(Number.NEGATIVE_INFINITY)).toBe(EM_DASH);
    expect(formatNumber(null, { fallback: "n/a" })).toBe("n/a");
  });

  it("clamps out-of-range decimal options without throwing RangeError", () => {
    expect(formatNumber(12.345, { decimals: -2 })).toBe("12");
    expect(formatNumber(12.345, { minimumFractionDigits: 4 })).toBe("12.3450");
    expect(formatNumber(12.345, { maximumFractionDigits: 0 })).toBe("12");
    expect(
      formatNumber(12.3, { minimumFractionDigits: 3, maximumFractionDigits: 1 }),
    ).toBe("12.300");
  });
});

describe("formatInteger", () => {
  it("formats integers with grouping, Unicode minus, and zero normalization", () => {
    expect(formatInteger(74175)).toBe("74,175");
    expect(formatInteger(-987654)).toBe(`${UNICODE_MINUS}987,654`);
    expect(formatInteger(-0.4)).toBe("0");
    expect(formatInteger(-0.5)).toBe(`${UNICODE_MINUS}1`);
    expect(formatInteger(1984, { useGrouping: false })).toBe("1984");
    expect(formatInteger(Number.NaN)).toBe(EM_DASH);
  });
});

describe("formatSignedNumber", () => {
  it("emits explicit + and Unicode minus while stripping signs on rounded zero", () => {
    expect(formatSignedNumber(12.3)).toBe("+12.3");
    expect(formatSignedNumber(-12.3)).toBe(`${UNICODE_MINUS}12.3`);
    expect(formatSignedNumber(0, { decimals: 2 })).toBe("0.00");
    expect(formatSignedNumber(-0, { decimals: 2 })).toBe("0.00");
    expect(formatSignedNumber(-0.001, { decimals: 2 })).toBe("0.00");
    expect(formatSignedNumber(0.001, { decimals: 2 })).toBe("0.00");
    expect(formatSignedNumber(undefined)).toBe(EM_DASH);
  });
});

describe("formatPercent & formatSignedPercent", () => {
  it("formats percentage-point scale by default and 0..1 ratios when isRatio is true", () => {
    expect(formatPercent(12.34)).toBe("12.3%");
    expect(formatPercent(-0.1)).toBe(`${UNICODE_MINUS}0.1%`);
    expect(formatPercent(-0.001)).toBe("0.0%");
    expect(formatPercent(0.853, { isRatio: true })).toBe("85.3%");
    expect(formatPercent(0.29, { isRatio: true })).toBe("29.0%");
    expect(formatPercent(-0.142, { isRatio: true })).toBe(
      `${UNICODE_MINUS}14.2%`,
    );
    expect(formatPercent(null)).toBe(EM_DASH);
  });

  it("formats signed percentages with no space before % and clean zero", () => {
    expect(formatSignedPercent(14.2)).toBe("+14.2%");
    expect(formatSignedPercent(-14.2)).toBe(`${UNICODE_MINUS}14.2%`);
    expect(formatSignedPercent(0)).toBe("0.0%");
    expect(formatSignedPercent(-0.001)).toBe("0.0%");
    expect(formatSignedPercent(0.001)).toBe("0.0%");
    expect(formatSignedPercent(0.125, { isRatio: true })).toBe("+12.5%");
    expect(formatSignedPercent(Number.NaN)).toBe(EM_DASH);
  });

  it("returns fallback on ratio multiplication overflow and handles NaN fraction digits", () => {
    expect(formatPercent(1e307, { isRatio: true })).toBe(EM_DASH);
    expect(formatPercent(-1e307, { isRatio: true })).toBe(EM_DASH);
    expect(formatSignedPercent(1e307, { isRatio: true })).toBe(EM_DASH);
    expect(formatSignedPercent(-Number.MAX_VALUE, { isRatio: true })).toBe(
      EM_DASH,
    );
    expect(
      formatPercent(12.34, {
        minimumFractionDigits: Number.NaN,
        maximumFractionDigits: 0,
      }),
    ).toBe("12%");
  });
});

describe("formatCompactNumber", () => {
  it("uses British lowercase compact suffixes and Unicode minus", () => {
    expect(formatCompactNumber(0)).toBe("0");
    expect(formatCompactNumber(-0)).toBe("0");
    expect(formatCompactNumber(-0.01)).toBe("0");
    expect(formatCompactNumber(999)).toBe("999");
    expect(formatCompactNumber(1000)).toBe("1k");
    expect(formatCompactNumber(1250)).toBe("1.3k");
    expect(formatCompactNumber(-1250)).toBe(`${UNICODE_MINUS}1.3k`);
    expect(formatCompactNumber(1_000_000)).toBe("1m");
    expect(formatCompactNumber(-1_500_000)).toBe(`${UNICODE_MINUS}1.5m`);
    expect(formatCompactNumber(1_500_000_000)).toBe("1.5bn");
    expect(formatCompactNumber(1_200_000_000_000)).toBe("1.2tn");
  });

  it("supports signed compact notation", () => {
    expect(formatCompactNumber(1250, { signed: true })).toBe("+1.3k");
    expect(formatCompactNumber(-1250, { signed: true })).toBe(
      `${UNICODE_MINUS}1.3k`,
    );
    expect(formatCompactNumber(0, { signed: true })).toBe("0");
    expect(formatCompactNumber(null)).toBe(EM_DASH);
  });
});

describe("formatWithUnit", () => {
  it("attaches units with NBSP, no-space suffixes, and signed prefix placement", () => {
    expect(formatWithUnit(-2.4, "pp", { decimals: 1 })).toBe(
      `${UNICODE_MINUS}2.4${NBSP}pp`,
    );
    expect(formatWithUnit(1000, "papers", { decimals: 0 })).toBe(
      `1,000${NBSP}papers`,
    );
    expect(formatWithUnit(12.3, "%", { decimals: 1 })).toBe("12.3%");
    expect(formatWithUnit(5.2, "\u00D7", { decimals: 1 })).toBe("5.2\u00D7");
    expect(
      formatWithUnit(-12.5, "£", { prefix: true, decimals: 2 }),
    ).toBe(`${UNICODE_MINUS}£12.50`);
    expect(
      formatWithUnit(4.2, "$", { prefix: true, signed: true, decimals: 2 }),
    ).toBe("+$4.20");
    expect(
      formatWithUnit(-0.001, "£", { prefix: true, decimals: 2 }),
    ).toBe("£0.00");
    expect(
      formatWithUnit(1250, "citations", { compact: true }),
    ).toBe(`1.3k${NBSP}citations`);
    expect(formatWithUnit(42, "   ")).toBe("42");
    expect(formatWithUnit(null, "pp")).toBe(EM_DASH);
    expect(formatWithUnit(Number.NaN, "papers")).toBe(EM_DASH);
    expect(
      formatWithUnit(1234, "x", {
        compact: true,
        maximumFractionDigits: Number.NaN,
        decimals: 2,
      }),
    ).toBe(`1.23k${NBSP}x`);
  });
});

describe("formatYearRange", () => {
  it("formats closed, single-year, open-ended, reversed, and invalid ranges", () => {
    expect(formatYearRange(1984, 2007)).toBe(`1984${EN_DASH}2007`);
    expect(formatYearRange(2020, 2020)).toBe("2020");
    expect(formatYearRange(1984, null)).toBe(`1984${EN_DASH}present`);
    expect(formatYearRange(1984, undefined, { presentLabel: "" })).toBe(
      `1984${EN_DASH}`,
    );
    expect(formatYearRange(1984, null, { openEnded: false })).toBe("1984");
    expect(formatYearRange(2020, 1984)).toBe(`1984${EN_DASH}2020`);
    expect(formatYearRange(null, 2026)).toBe(`${EN_DASH}2026`);
    expect(formatYearRange(null, null)).toBe(EM_DASH);
    expect(formatYearRange(1984, Number.NaN)).toBe(EM_DASH);
    expect(formatYearRange(1984.5, 2020)).toBe(EM_DASH);
    expect(formatYearRange(-10, 2020)).toBe(EM_DASH);
  });
});

describe("formatDateUtc", () => {
  it("formats ISO dates, months, years, quarters, and Date objects in en-GB UTC", () => {
    expect(formatDateUtc("2026-12-30")).toBe("30 Dec 2026");
    expect(formatDateUtc("2026-09-15")).toBe("15 Sept 2026");
    expect(formatDateUtc("2026-12-30", { style: "long" })).toBe(
      "30 December 2026",
    );
    expect(formatDateUtc("2026-12-30", { style: "month-year" })).toBe(
      "Dec 2026",
    );
    expect(formatDateUtc("2026-12-30", { style: "iso" })).toBe("2026-12-30");
    expect(formatDateUtc("2026-12")).toBe("Dec 2026");
    expect(formatDateUtc("2026-09")).toBe("Sept 2026");
    expect(formatDateUtc("2026-09", { style: "long" })).toBe("September 2026");
    expect(formatDateUtc("2026-09", { style: "iso" })).toBe("2026-09");
    expect(formatDateUtc("2026")).toBe("2026");
    expect(formatDateUtc("2026-Q2")).toBe("Q2 2026");
    expect(formatDateUtc("2026-q2", { style: "iso" })).toBe("2026-Q2");
    expect(formatDateUtc("2024-02-29")).toBe("29 Feb 2024");
    expect(formatDateUtc(new Date(Date.UTC(2026, 11, 30, 12, 0, 0)))).toBe(
      "30 Dec 2026",
    );
  });

  it("handles full ISO datetimes including Python 6-digit microseconds and timezone offsets", () => {
    expect(formatDateUtc("2026-12-30T18:52:33Z")).toBe("30 Dec 2026");
    expect(formatDateUtc("2026-12-30T18:52:33.123456+00:00")).toBe(
      "30 Dec 2026",
    );
    expect(formatDateUtc("2026-12-30t18:52:33.123456z")).toBe("30 Dec 2026");
    expect(formatDateUtc("2026-12-30 18:52:33.123456789+0000")).toBe(
      "30 Dec 2026",
    );
    expect(formatDateUtc("2026-12-30T23:30:00-05:00")).toBe("31 Dec 2026");
    expect(formatDateUtc("2026-12-30T01:30:00+0530")).toBe("29 Dec 2026");
    expect(
      formatDateUtc("2026-12-30T23:30:00-05:00", { style: "iso" }),
    ).toBe("2026-12-31");
  });

  it("rejects impossible calendar dates, invalid times, and garbage inputs", () => {
    expect(formatDateUtc("2025-02-29")).toBe(EM_DASH);
    expect(formatDateUtc("2026-02-30")).toBe(EM_DASH);
    expect(formatDateUtc("2026-04-31")).toBe(EM_DASH);
    expect(formatDateUtc("2026-13-01")).toBe(EM_DASH);
    expect(formatDateUtc("2026-12-30T25:00:00Z")).toBe(EM_DASH);
    expect(formatDateUtc("2026-12-30T12:00:00+24:00")).toBe(EM_DASH);
    expect(formatDateUtc("0000")).toBe(EM_DASH);
    expect(formatDateUtc("0099")).toBe(EM_DASH);
    expect(formatDateUtc("0000-Q1")).toBe(EM_DASH);
    expect(formatDateUtc("0050-Q2", { style: "iso" })).toBe(EM_DASH);
    expect(formatDateUtc("0000-01")).toBe(EM_DASH);
    expect(formatDateUtc("0050-05")).toBe(EM_DASH);
    expect(formatDateUtc("0099-12")).toBe(EM_DASH);
    expect(formatDateUtc("0050-05", { style: "iso" })).toBe(EM_DASH);
    expect(formatDateUtc("0000-01-01")).toBe(EM_DASH);
    expect(formatDateUtc("bad")).toBe(EM_DASH);
    expect(formatDateUtc("")).toBe(EM_DASH);
    expect(formatDateUtc(new Date(Number.NaN))).toBe(EM_DASH);
    expect(formatDateUtc(null)).toBe(EM_DASH);
  });
});

describe("formatPValue", () => {
  it("formats default thresholds, prefixes, and domain boundaries", () => {
    expect(formatPValue(0)).toBe(`<${NBSP}0.001`);
    expect(formatPValue(-0)).toBe(`<${NBSP}0.001`);
    expect(formatPValue(0.0001)).toBe(`<${NBSP}0.001`);
    expect(formatPValue(0.00099)).toBe(`<${NBSP}0.001`);
    expect(formatPValue(0.001)).toBe("0.001");
    expect(formatPValue(0.042)).toBe("0.042");
    expect(formatPValue(0.05)).toBe("0.050");
    expect(formatPValue(1)).toBe("1.000");
    expect(formatPValue(0.0002, { includePrefix: true })).toBe(
      `p${NBSP}<${NBSP}0.001`,
    );
    expect(formatPValue(0.042, { includePrefix: true })).toBe(
      `p${NBSP}=${NBSP}0.042`,
    );
  });

  it("handles customized and invalid thresholds safely", () => {
    expect(formatPValue(0.005, { threshold: 0.01, decimals: 2 })).toBe(
      `<${NBSP}0.01`,
    );
    expect(formatPValue(0.00001, { threshold: 0.0001 })).toBe(
      `<${NBSP}0.0001`,
    );
    expect(formatPValue(0.0005, { threshold: 0 })).toBe(`<${NBSP}0.001`);
    expect(formatPValue(0.0005, { threshold: 1 })).toBe(`<${NBSP}0.001`);
    expect(formatPValue(0.0005, { threshold: -0.1 })).toBe(`<${NBSP}0.001`);
    expect(formatPValue(1e-30, { threshold: 1e-25 })).toBe(`<${NBSP}0.001`);
    expect(formatPValue(0.001, { decimals: 2 })).toBe(`<${NBSP}0.01`);
    expect(formatPValue(0.004, { decimals: 2, includePrefix: true })).toBe(
      `p${NBSP}<${NBSP}0.01`,
    );
    expect(formatPValue(0.004, { decimals: 2, threshold: 0.001 })).toBe(
      "0.004",
    );
    expect(formatPValue(0.05, { decimals: 0 })).toBe(`<${NBSP}0.1`);
    expect(formatPValue(-0.01)).toBe(EM_DASH);
    expect(formatPValue(1.01)).toBe(EM_DASH);
    expect(formatPValue(Number.NaN)).toBe(EM_DASH);
    expect(formatPValue(null)).toBe(EM_DASH);
  });
});

describe("formatBytes", () => {
  it("formats SI and IEC byte sizes with boundary promotion and NBSP", () => {
    expect(formatBytes(0)).toBe(`0${NBSP}B`);
    expect(formatBytes(-0)).toBe(`0${NBSP}B`);
    expect(formatBytes(512)).toBe(`512${NBSP}B`);
    expect(formatBytes(999)).toBe(`999${NBSP}B`);
    expect(formatBytes(1000)).toBe(`1.0${NBSP}KB`);
    expect(formatBytes(999_999)).toBe(`1.0${NBSP}MB`);
    expect(formatBytes(1_400_000)).toBe(`1.4${NBSP}MB`);
    expect(formatBytes(1536, { binary: true })).toBe(`1.5${NBSP}KiB`);
    expect(formatBytes(-1)).toBe(EM_DASH);
    expect(formatBytes(Number.NaN)).toBe(EM_DASH);
    expect(formatBytes(Number.POSITIVE_INFINITY)).toBe(EM_DASH);
    expect(formatBytes(null)).toBe(EM_DASH);
  });
});

describe("toCsv", () => {
  it("serializes RFC 4180 CSV with CRLF, proper quoting, and BOM support", () => {
    const rows = [
      {
        title: 'Growth in a Time of "Debt", Revised',
        note: "Line 1\nLine 2",
        score: -0,
        missing: null as number | null,
        bad: Number.NaN,
      },
    ];
    const cols = [
      { key: "title", header: 'Paper, "Title"' },
      { key: "note", header: "Note" },
      { key: "score", header: "Score" },
      { key: "missing", header: "Missing" },
      { key: "bad", header: "Bad" },
      { key: "derived", header: "Flag", value: () => true },
    ];

    const csv = toCsv(rows, cols);
    expect(csv).toBe(
      '"Paper, ""Title""",Note,Score,Missing,Bad,Flag\r\n' +
        '"Growth in a Time of ""Debt"", Revised","Line 1\nLine 2",0,,,true',
    );

    const noHeader = toCsv(rows, cols.slice(0, 2), {
      includeHeader: false,
      lineEnding: "\n",
    });
    expect(noHeader).toBe(
      '"Growth in a Time of ""Debt"", Revised","Line 1\nLine 2"',
    );

    const withBom = toCsv([], cols.slice(0, 1), { includeBom: true });
    expect(withBom.startsWith("\uFEFF")).toBe(true);

    expect(toCsv(rows, [])).toBe("");

    // Prototype property keys must resolve to empty string rather than inherited functions
    const protoCsv = toCsv(
      [{ a: 1 }],
      [
        { key: "a", header: "A" },
        { key: "toString", header: "ToStr" },
        { key: "constructor", header: "Ctor" },
      ],
    );
    expect(protoCsv).toBe("A,ToStr,Ctor\r\n1,,");
  });

  it("neutralizes spreadsheet formula injection strings while preserving finite signed numbers and safely rejecting non-primitive objects (G-SEC-03)", () => {
    const nullProto = Object.create(null) as Record<string, unknown>;
    const rows = [
      {
        cmd: "=CMD|' /C calc'!A0",
        plusFormula: "+1+1",
        minusFormula: "-2+3",
        atFormula: "@SUM(1+1)",
        tabFormula: "\t=1+1",
        crFormula: "\r=1+1",
        spaceEq: ' =HYPERLINK("http://x")',
        tabNeg: "\t-5",
        negNum: -0.42,
        negZero: -0,
        nanVal: Number.NaN,
        infVal: Number.POSITIVE_INFINITY,
        signedNegStr: "-5",
        signedPosStr: "+1",
        signedDecStr: "-5.82",
        signedSciStr: "-1.5e-3",
        plainObj: { a: 1 } as unknown as string,
        nullProtoObj: nullProto as unknown as string,
      },
    ];

    const cols = [
      { key: "cmd", header: "=HEADER" },
      { key: "plusFormula", header: "plus" },
      { key: "minusFormula", header: "minus" },
      { key: "atFormula", header: "at" },
      { key: "tabFormula", header: "tab" },
      { key: "crFormula", header: "cr" },
      { key: "spaceEq", header: "spaceEq" },
      { key: "tabNeg", header: "tabNeg" },
      { key: "negNum", header: "negNum" },
      { key: "negZero", header: "negZero" },
      { key: "nanVal", header: "nanVal" },
      { key: "infVal", header: "infVal" },
      { key: "signedNegStr", header: "signedNegStr" },
      { key: "signedPosStr", header: "signedPosStr" },
      { key: "signedDecStr", header: "signedDecStr" },
      { key: "signedSciStr", header: "signedSciStr" },
      { key: "plainObj", header: "plainObj" },
      { key: "nullProtoObj", header: "nullProtoObj" },
    ];

    const csv = toCsv(rows, cols);
    const [headerLine, dataLine] = csv.split("\r\n");
    expect(headerLine.startsWith("'=HEADER,")).toBe(true);
    expect(dataLine).toBe(
      "'=CMD|' /C calc'!A0,'+1+1,'-2+3,'@SUM(1+1),'\t=1+1,\"'\r=1+1\",\"' =HYPERLINK(\"\"http://x\"\")\",'\t-5,-0.42,0,,,-5,+1,-5.82,-1.5e-3,,",
    );
    expect(csv).not.toContain("[object Object]");
  });
});

describe("isSafeHttpUrl & formatDoiHref (G-SEC-08)", () => {
  it("accepts strictly http(s) URLs and rejects unsafe or malformed schemes", () => {
    expect(isSafeHttpUrl("https://fred.stlouisfed.org/series/UNRATE")).toBe(true);
    expect(isSafeHttpUrl("http://example.com/path?a=1")).toBe(true);
    expect(isSafeHttpUrl("  https://api.openalex.org/works  ")).toBe(true);

    for (const bad of [
      "javascript:alert(1)",
      "JAVASCRIPT:alert(1)",
      "data:text/html,<script>alert(1)</script>",
      "file:///etc/passwd",
      "//evil.com/path",
      "https://",
      "",
      "   ",
      null,
      undefined,
      42,
    ]) {
      expect(isSafeHttpUrl(bad)).toBe(false);
    }
  });

  it("encodes unsafe characters in DOI links while preserving canonical punctuation", () => {
    expect(formatDoiHref("10.1016/s0014-2921(01)00125-8")).toBe(
      "https://doi.org/10.1016/s0014-2921(01)00125-8",
    );
    expect(formatDoiHref("  10.1257/aer.100 2.573  ")).toBe(
      "https://doi.org/10.1257/aer.100%202.573",
    );
  });
});

describe("triggerClientDownload", () => {
  const originalCreate = Object.getOwnPropertyDescriptor(
    URL,
    "createObjectURL",
  );
  const originalRevoke = Object.getOwnPropertyDescriptor(
    URL,
    "revokeObjectURL",
  );

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    if (originalCreate) {
      Object.defineProperty(URL, "createObjectURL", originalCreate);
    } else {
      delete (URL as unknown as Record<string, unknown>).createObjectURL;
    }
    if (originalRevoke) {
      Object.defineProperty(URL, "revokeObjectURL", originalRevoke);
    } else {
      delete (URL as unknown as Record<string, unknown>).revokeObjectURL;
    }
  });

  it("creates sanitized download anchor, clicks it, removes it, and revokes URL", () => {
    vi.useFakeTimers();
    const createMock = vi.fn(() => "blob:econ-canon-test");
    const revokeMock = vi.fn();
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      writable: true,
      value: createMock,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      writable: true,
      value: revokeMock,
    });

    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);

    const appendSpy = vi.spyOn(document.body, "appendChild");

    const ok = triggerClientDownload(
      "../evil/name.csv",
      "a,b\r\n1,2",
      "text/csv;charset=utf-8",
    );

    expect(ok).toBe(true);
    expect(createMock).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(appendSpy).toHaveBeenCalledTimes(1);
    const createdAnchor = appendSpy.mock.calls[0]?.[0] as HTMLAnchorElement;
    expect(createdAnchor.download).toBe("evilname.csv");
    expect(createdAnchor.download.includes("/")).toBe(false);
    expect(createdAnchor.download.includes("..")).toBe(false);
    expect(document.body.contains(createdAnchor)).toBe(false);

    vi.runAllTimers();
    expect(revokeMock).toHaveBeenCalledWith("blob:econ-canon-test");
  });

  it("returns false cleanly when URL.createObjectURL is unavailable (SSR guard)", () => {
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      writable: true,
      value: undefined,
    });

    expect(triggerClientDownload("report.json", "{}")).toBe(false);
  });

  it("strips interleaved separator dot sequences and returns false when document.body is null", () => {
    vi.useFakeTimers();
    const createMock = vi.fn(() => "blob:econ-canon-interleaved");
    const revokeMock = vi.fn();
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      writable: true,
      value: createMock,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      writable: true,
      value: revokeMock,
    });

    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(
      () => undefined,
    );
    const appendSpy = vi.spyOn(document.body, "appendChild");

    for (const rawName of [
      "foo./.bar.csv",
      "foo.\\.bar.csv",
      "a.:.b.csv",
      "...trailing...",
    ]) {
      const ok = triggerClientDownload(rawName, "x");
      expect(ok).toBe(true);
      const anchor = appendSpy.mock.calls.at(-1)?.[0] as HTMLAnchorElement;
      expect(anchor.download.includes("..")).toBe(false);
      expect(anchor.download.startsWith(".")).toBe(false);
      expect(anchor.download.endsWith(".")).toBe(false);
    }

    vi.runAllTimers();
    expect(revokeMock).toHaveBeenCalledTimes(4);

    // Null document.body guard
    const bodySpy = vi
      .spyOn(document, "body", "get")
      .mockReturnValue(null as unknown as HTMLElement);
    expect(triggerClientDownload("safe.csv", "a,b")).toBe(false);
    bodySpy.mockRestore();
  });

  it("defers URL.revokeObjectURL by 1000ms and handles createObjectURL/click throws cleanly (G-SEC-06)", () => {
    vi.useFakeTimers();
    const createMock = vi.fn(() => "blob:econ-canon-delayed");
    const revokeMock = vi.fn();
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      writable: true,
      value: createMock,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      writable: true,
      value: revokeMock,
    });

    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);

    expect(triggerClientDownload("delayed.csv", "a,b")).toBe(true);
    vi.advanceTimersByTime(500);
    expect(revokeMock).not.toHaveBeenCalled();
    vi.advanceTimersByTime(500);
    expect(revokeMock).toHaveBeenCalledTimes(1);
    expect(revokeMock).toHaveBeenCalledWith("blob:econ-canon-delayed");

    // 1. URL.createObjectURL throw returns false without throwing
    createMock.mockImplementationOnce(() => {
      throw new Error("Quota exceeded");
    });
    expect(triggerClientDownload("fail-create.csv", "a,b")).toBe(false);

    // 2. anchor.click() throw returns false, removes anchor, and still revokes created URL at 1000ms
    createMock.mockImplementationOnce(() => "blob:econ-canon-click-throw");
    clickSpy.mockImplementationOnce(() => {
      throw new Error("Blocked navigation");
    });
    const appendSpy = vi.spyOn(document.body, "appendChild");
    expect(triggerClientDownload("fail-click.csv", "a,b")).toBe(false);
    const failedAnchor = appendSpy.mock.calls.at(-1)?.[0] as HTMLAnchorElement;
    expect(document.body.contains(failedAnchor)).toBe(false);

    vi.advanceTimersByTime(999);
    expect(revokeMock).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(1);
    expect(revokeMock).toHaveBeenCalledTimes(2);
    expect(revokeMock).toHaveBeenLastCalledWith("blob:econ-canon-click-throw");
  });
});

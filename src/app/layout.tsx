import type { Metadata, Viewport } from "next";
import { EB_Garamond, JetBrains_Mono } from "next/font/google";
import type { JSX, ReactNode } from "react";
import { BroadsheetShell } from "@/components/layout/BroadsheetShell";
import "./globals.css";

const ebGaramond = EB_Garamond({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  style: ["normal", "italic"],
  display: "swap",
  variable: "--font-garamond",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  display: "swap",
  variable: "--font-mono",
});

const EXPLICIT_SCHEME_PATTERN = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;
const HOST_PORT_PATTERN = /^[a-zA-Z0-9.-]+:\d+(?:[/?#]|$)/;

function parseHttpMetadataUrl(
  raw: string | undefined,
  allowBareHost: boolean,
): URL | undefined {
  if (typeof raw !== "string") {
    return undefined;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0 || trimmed.startsWith("//")) {
    return undefined;
  }

  const hasExplicitScheme =
    EXPLICIT_SCHEME_PATTERN.test(trimmed) && !HOST_PORT_PATTERN.test(trimmed);
  if (
    allowBareHost &&
    !hasExplicitScheme &&
    (trimmed.startsWith("/") || trimmed.startsWith("\\"))
  ) {
    return undefined;
  }

  const candidate =
    allowBareHost && !hasExplicitScheme ? `https://${trimmed}` : trimmed;

  try {
    const parsed = new URL(candidate);
    if (
      (parsed.protocol === "https:" || parsed.protocol === "http:") &&
      parsed.hostname.length > 0 &&
      parsed.username.length === 0 &&
      parsed.password.length === 0
    ) {
      return parsed;
    }
    return undefined;
  } catch {
    return undefined;
  }
}

function resolveMetadataBase(): URL | undefined {
  return (
    parseHttpMetadataUrl(process.env.NEXT_PUBLIC_SITE_URL, false) ??
    parseHttpMetadataUrl(process.env.VERCEL_PROJECT_PRODUCTION_URL, true)
  );
}

export const metadata: Metadata = {
  metadataBase: resolveMetadataBase(),
  title: {
    default:
      "Economic Canon \u2014 Audit & Live Replication Observatory | Decentralised.co",
    template: "%s | DCo Economic Canon",
  },
  description:
    "Forensic integrity audit of the 1,000 most-cited economics and finance papers alongside 70 live empirical replications against public FRED, World Bank, IMF, BIS and Our World in Data series.",
  applicationName: "DCo Economic Canon",
  authors: [{ name: "Decentralised.co" }],
  creator: "Decentralised.co",
  publisher: "Decentralised.co",
  keywords: [
    "economics",
    "finance",
    "empirical replication",
    "research audit",
    "macroeconomics",
    "FRED",
    "World Bank",
    "IMF",
    "BIS",
    "OWID",
    "Decentralised.co",
  ],
  openGraph: {
    type: "website",
    locale: "en_GB",
    siteName: "DCo Economic Canon",
    title:
      "Economic Canon \u2014 Audit & Live Replication Observatory | Decentralised.co",
    description:
      "Forensic integrity audit of the 1,000 most-cited economics and finance papers alongside 70 live empirical replications analysed in Decentralised.co\u2019s broadsheet visual system.",
  },
  twitter: {
    card: "summary",
    title:
      "Economic Canon \u2014 Audit & Live Replication Observatory | Decentralised.co",
    description:
      "Forensic audit of 1,000 landmark economics and finance papers and 70 live empirical replications against public macroeconomic data.",
  },
  robots: {
    index: true,
    follow: true,
  },
};

export const viewport: Viewport = {
  themeColor: "#FFFFFF",
  colorScheme: "light",
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: ReactNode;
}>): JSX.Element {
  return (
    <html
      lang="en-GB"
      className={`${ebGaramond.variable} ${jetbrainsMono.variable}`}
    >
      <body>
        <BroadsheetShell>{children}</BroadsheetShell>
      </body>
    </html>
  );
}

const LATEST_PDF_URL =
  "https://github.com/krishna000627-pixel/LLMarchitecturalboundaries/releases/latest/download/Safe_in_Isolation_Unsafe_in_Composition_Preprint.pdf";

module.exports = async (req, res) => {
  try {
    const upstream = await fetch(LATEST_PDF_URL, {
      method: req.method === "HEAD" ? "HEAD" : "GET",
      redirect: "follow",
      headers: { "User-Agent": "Vercel-Inline-PDF-Proxy" },
    });

    if (!upstream.ok) {
      res.writeHead(307, { Location: LATEST_PDF_URL });
      return res.end();
    }

    res.setHeader("Content-Type", "application/pdf");
    res.setHeader(
      "Content-Disposition",
      'inline; filename="Safe_in_Isolation_Unsafe_in_Composition_Preprint.pdf"'
    );
    res.setHeader(
      "Cache-Control",
      "public, s-maxage=60, stale-while-revalidate=300"
    );

    if (req.method === "HEAD") {
      const len = upstream.headers.get("content-length");
      if (len) res.setHeader("Content-Length", len);
      return res.status(200).end();
    }

    const buf = Buffer.from(await upstream.arrayBuffer());
    res.setHeader("Content-Length", String(buf.length));
    return res.status(200).send(buf);
  } catch (err) {
    res.writeHead(307, { Location: LATEST_PDF_URL });
    return res.end();
  }
};

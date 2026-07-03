"use client";

import { useEffect, useMemo, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import type { SourceBlock } from "@/lib/api";

type Props = {
  docId: string | null;
  fileUrl: string;
  chunks: SourceBlock[];
};

pdfjs.GlobalWorkerOptions.workerSrc = `https://unpkg.com/pdfjs-dist@4.8.69/build/pdf.worker.min.js`;

type OverlayChunk = {
  id: string;
  left: number;
  top: number;
  width: number;
  height: number;
  label: string;
};

export default function DocumentViewer({ docId, fileUrl, chunks }: Props) {
  const [numPages, setNumPages] = useState<number>(0);
  const [activePage, setActivePage] = useState<number>(1);

  const visiblePages = useMemo(() => {
    const values = new Set<number>();
    for (const chunk of chunks) {
      if (chunk.doc_id === docId) {
        values.add(chunk.page_number);
      }
    }
    return Array.from(values).sort((a, b) => a - b);
  }, [docId, chunks]);

  const activePageChunks = useMemo(
    () =>
      chunks
        .filter((chunk) => chunk.doc_id === docId && chunk.page_number === activePage)
        .sort((a, b) => a.sequence - b.sequence),
    [chunks, docId, activePage]
  );

  const overlays = useMemo<OverlayChunk[]>(() => {
    if (!docId) return [];
    const mapped: OverlayChunk[] = [];
    const renderWidth = 620;

    for (const chunk of activePageChunks) {
      if (!chunk.bbox) continue;

      const [x0, y0, x1, y1] = chunk.bbox;
      const pageSizeRaw = chunk.metadata?.page_size;
      if (!Array.isArray(pageSizeRaw) || pageSizeRaw.length < 2) continue;

      const pageWidth = Number(pageSizeRaw[0]);
      const pageHeight = Number(pageSizeRaw[1]);
      if (!pageWidth || !pageHeight) continue;

      const scale = renderWidth / pageWidth;
      const width = Math.max(2, (x1 - x0) * scale);
      const height = Math.max(2, (y1 - y0) * scale);
      const left = x0 * scale;
      const top = Math.max(0, pageHeight - y1) * scale;

      mapped.push({
        id: chunk.chunk_id,
        left,
        top,
        width,
        height,
        label: chunk.chunk_type,
      });
    }

    return mapped;
  }, [activePageChunks, docId]);

  useEffect(() => {
    setActivePage((prev) => (visiblePages.includes(prev) ? prev : visiblePages[0] || 1));
  }, [visiblePages, docId]);

  if (!docId) {
    return (
      <div className="doc-viewer">
        <p style={{ color: "#5a6888" }}>Upload and index a PDF, then open it from the right panel.</p>
      </div>
    );
  }

  if (!fileUrl) {
    return <div className="doc-viewer">Preparing document...</div>;
  }

  return (
    <div className="doc-viewer">
      <div className="doc-toolbar">
        <strong>Source Viewer</strong>
        <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
          <span>Page</span>
          <select
            value={activePage}
            onChange={(event) => setActivePage(Number(event.target.value))}
            disabled={visiblePages.length === 0}
          >
            {visiblePages.length === 0 ? (
              <option value={1}>No hits yet</option>
            ) : (
              visiblePages.map((pageNumber) => (
                <option key={pageNumber} value={pageNumber}>
                  {pageNumber}
                </option>
              ))
            )}
          </select>
          <span style={{ opacity: 0.7 }}>{numPages ? `${numPages} pages` : ""}</span>
        </div>
      </div>

      <div style={{ position: "relative" }}>
        <Document
          file={fileUrl}
          onLoadSuccess={({ numPages }) => setNumPages(numPages)}
          loading={<p>Loading PDF...</p>}
          error={<p>Could not render PDF.</p>}
        >
          <Page
            pageNumber={activePage}
            width={620}
            renderAnnotationLayer={false}
            renderTextLayer={false}
          />
        </Document>

        {overlays.map((overlay) => (
          <div
            key={overlay.id}
            className="viewer-overlay"
            style={{
              left: `${overlay.left}px`,
              top: `${overlay.top}px`,
              width: `${overlay.width}px`,
              height: `${overlay.height}px`,
            }}
            title={overlay.label}
          >
            <span style={{ position: "absolute", left: "2px", top: "2px", fontSize: "0.7rem", color: "#4b3f58" }}>
              {overlay.label}
            </span>
          </div>
        ))}
      </div>

      <div style={{ marginTop: "0.6rem" }}>
        {activePageChunks.length > 0 ? (
          activePageChunks.slice(0, 6).map((chunk) => (
            <div
              key={chunk.chunk_id}
              className="bubble bot"
              style={{ marginBottom: "0.55rem", borderLeft: "4px solid #ff6e7f" }}
            >
              <div style={{ fontWeight: 700, marginBottom: "0.2rem" }}>
                {chunk.chunk_type.toUpperCase()} · Chunk {chunk.sequence + 1}
              </div>
              <div style={{ color: "#425070", whiteSpace: "pre-wrap", fontSize: "0.9rem" }}>
                {chunk.content.slice(0, 280)}
              </div>
            </div>
          ))
        ) : (
          <p style={{ color: "#556282", marginTop: "0.5rem" }}>
            No retrieved snippets mapped to this page yet.
          </p>
        )}
      </div>
    </div>
  );
}

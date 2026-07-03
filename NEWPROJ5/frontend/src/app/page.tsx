"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import type { SourceBlock, DocumentRecord } from "@/lib/api";
import { fetchDocumentChunks, listDocuments, openDocumentFileUrl } from "@/lib/api";
import ChatPanel from "@/components/ChatPanel";
import DocumentViewer from "@/components/DocumentViewer";

export default function HomePage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [allChunks, setAllChunks] = useState<SourceBlock[]>([]);
  const [selectedDoc, setSelectedDoc] = useState<string | null>(null);
  const [loadState, setLoadState] = useState<"loading" | "ready" | "error">("loading");

  const refreshDocuments = async () => {
    try {
      const docs = await listDocuments();
      setDocuments(docs);
      if (selectedDoc == null && docs.length > 0) {
        await handleDocumentSelection(docs[0].doc_id);
      }
      if (selectedDoc && !docs.find((item) => item.doc_id === selectedDoc)) {
        await handleDocumentSelection(docs[0]?.doc_id ?? null);
      }
      setLoadState("ready");
    } catch {
      setLoadState("error");
    }
  };

  const handleDocumentSelection = useCallback(
    async (docId: string | null) => {
      setSelectedDoc(docId);
      if (!docId) {
        setAllChunks([]);
        return;
      }

      try {
        const response = await fetchDocumentChunks(docId);
        setAllChunks(response.chunks);
      } catch {
        setAllChunks([]);
      }
    },
    []
  );

  useEffect(() => {
    void refreshDocuments();
  }, []);

  const fileUrl = useMemo(() => (selectedDoc ? openDocumentFileUrl(selectedDoc) : ""), [selectedDoc]);

  return (
    <main className="app-shell">
      <div className="panel" style={{ marginBottom: "1rem" }}>
        <div className="panel-heading">
          <span className="title">Hierarchical Layout-Aware Multimodal RAG</span>
          <span style={{ color: "#61719b", fontSize: "0.9rem" }}>Phase 1→4 complete</span>
        </div>
        {loadState === "loading" && <p>Loading workspace…</p>}
        {loadState === "error" && (
          <p style={{ color: "#b83d3d" }}>
            Backend may be offline. Start the FastAPI server at <strong>http://localhost:8000</strong>.
          </p>
        )}
        <p style={{ color: "#4a5b83", margin: 0 }}>
          Upload PDFs, run layout-aware extraction (text, tables, OCR, images), then ask grounded questions with hybrid retrieval + RRF and
          optional cross-encoder reranking.
        </p>
      </div>

      <div className="split-layout">
        <DocumentViewer docId={selectedDoc} fileUrl={fileUrl} chunks={allChunks} />
        <ChatPanel
          documents={documents}
          setChunks={setAllChunks}
          onSelectedDocChange={handleDocumentSelection}
          onRefreshDocuments={refreshDocuments}
        />
      </div>
    </main>
  );
}

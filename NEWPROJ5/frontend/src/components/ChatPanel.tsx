"use client";

import { useEffect, useState } from "react";
import type { DocumentRecord, SourceBlock } from "@/lib/api";
import { API_BASE, buildChatStreamUrl, searchBackend, uploadDocument } from "@/lib/api";

type Message = {
  role: "user" | "assistant";
  text: string;
};

type Props = {
  documents: DocumentRecord[];
  setChunks: React.Dispatch<React.SetStateAction<SourceBlock[]>>;
  onSelectedDocChange: (docId: string | null) => Promise<void> | void;
  onRefreshDocuments: () => Promise<void>;
};

export default function ChatPanel({
  documents,
  setChunks,
  onSelectedDocChange,
  onRefreshDocuments,
}: Props) {
  const [selectedDoc, setSelectedDoc] = useState<string | null>(documents[0]?.doc_id ?? null);
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [uploading, setUploading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [pendingFile, setPendingFile] = useState<File | null>(null);

  useEffect(() => {
    if (!documents.find((doc) => doc.doc_id === selectedDoc)) {
      const nextDoc = documents[0]?.doc_id ?? null;
      setSelectedDoc(nextDoc);
      void onSelectedDocChange(nextDoc);
    }
  }, [documents, selectedDoc, onSelectedDocChange]);

  const currentDocIds = selectedDoc ? [selectedDoc] : undefined;

  const appendMessage = (role: Message["role"], text: string) => {
    setMessages((prev) => [...prev, { role, text }]);
  };

  const sendMessage = async () => {
    const currentQuery = query.trim();
    if (!currentQuery || busy) return;

    setQuery("");
    setBusy(true);
    appendMessage("user", currentQuery);
    appendMessage("assistant", "");

    const streamUrl = buildChatStreamUrl(currentQuery, currentDocIds, 5);
    const source = new EventSource(streamUrl);
    let ended = false;

    const closeStream = () => {
      if (ended) return;
      ended = true;
      source.close();
      setBusy(false);
    };

    const appendToLatestAssistant = (text: string) => {
      setMessages((prev) => {
        const next = [...prev];
        const lastIndex = next.length - 1;
        if (lastIndex >= 0 && next[lastIndex]?.role === "assistant") {
          next[lastIndex] = {
            ...next[lastIndex],
            text: `${next[lastIndex].text}${text}`,
          };
          return [...next];
        }
        return prev;
      });
    };

    source.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload.type === "token" && payload.text) {
          appendToLatestAssistant(payload.text);
        }
      } catch {
        // ignore malformed events
      }
    };

    source.addEventListener("done", (event) => {
      try {
        const payload = JSON.parse((event as MessageEvent).data);
        if (Array.isArray(payload?.sources)) {
          setChunks((prev) => {
            const unique = new Map<string, SourceBlock>();
            for (const item of [...prev, ...payload.sources]) {
              unique.set(item.chunk_id, item);
            }
            return Array.from(unique.values());
          });
        }
      } finally {
        closeStream();
      }
    });

    source.addEventListener("error", (event) => {
      try {
        const payload = JSON.parse((event as MessageEvent).data || "{}");
        if (payload?.type === "error") {
          appendMessage("assistant", `Error: ${payload.text || "streaming failed"}`);
        }
      } catch {
        appendMessage("assistant", "Error while streaming response.");
      } finally {
        closeStream();
      }
    });

    source.onerror = () => {
      closeStream();
    };
  };

  const handleUpload = async () => {
    if (!pendingFile) return;

    setUploading(true);
    try {
      const response = await uploadDocument(pendingFile, undefined);
      await onRefreshDocuments();
      await onSelectedDocChange(response.doc_id);
      setPendingFile(null);
      appendMessage("assistant", `Document uploaded and indexed as ${response.doc_id}.`);
    } catch (error) {
      appendMessage("assistant", String(error));
    } finally {
      setUploading(false);
    }
  };

  const doSearch = async () => {
    const currentQuery = query.trim();
    if (!currentQuery) return;

    setBusy(true);
    setQuery("");
    appendMessage("user", currentQuery);

    try {
      const response = await searchBackend(currentQuery, currentDocIds, 5);
      const sourceTexts = response.results.map((item) => item.content).join(" ");
      setChunks((prev) => {
        const map = new Map<string, SourceBlock>();
        for (const item of [...prev, ...response.results]) {
          map.set(item.chunk_id, item);
        }
        return Array.from(map.values());
      });
      appendMessage(
        "assistant",
        sourceTexts.trim() || "No strong match found for that query."
      );
    } catch {
      appendMessage("assistant", "Search failed. Please retry.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel">
      <div className="panel-heading">
        <span className="title">Research Console</span>
      </div>

      <div className="file-row" style={{ marginBottom: "0.6rem" }}>
        <input
          type="file"
          accept="application/pdf"
          onChange={(event) => setPendingFile(event.target.files?.[0] ?? null)}
        />
        <button className="btn secondary" disabled={!pendingFile || uploading} onClick={handleUpload}>
          {uploading ? "Uploading..." : "Upload PDF"}
        </button>
      </div>

      <div style={{ marginBottom: "0.8rem" }}>
        <select
          value={selectedDoc ?? ""}
          onChange={(event) => {
            const nextDoc = event.target.value || null;
            setSelectedDoc(nextDoc);
            void onSelectedDocChange(nextDoc);
          }}
          style={{ width: "100%", padding: "0.6rem", borderRadius: "9px", border: "1px solid #bfc9dd" }}
        >
          <option value="" disabled>
            Select active document
          </option>
          {documents.map((doc) => (
            <option key={doc.doc_id} value={doc.doc_id}>
              {doc.doc_id} ({doc.total_pages}p)
            </option>
          ))}
        </select>
      </div>

      <div className="chat-list">
        {messages.map((message, index) => (
          <div key={`${message.role}-${index}`} className={`bubble ${message.role}`}>
            <strong style={{ textTransform: "capitalize" }}>{message.role}</strong>
            <div style={{ whiteSpace: "pre-wrap" }}>{message.text}</div>
          </div>
        ))}
      </div>

      <div className="chat-input">
        <textarea
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
              void sendMessage();
            }
          }}
          placeholder="Ask a question across your ingested documents"
        />
        <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
          <button className="btn" disabled={busy} onClick={sendMessage}>
            {busy ? "Thinking..." : "Ask with Answer"}
          </button>
          <button className="btn secondary" disabled={busy} onClick={doSearch}>
            Dry Search
          </button>
        </div>
      </div>

      <p style={{ opacity: 0.7, marginTop: "0.75rem", fontSize: "0.82rem" }}>
        Backend target: {API_BASE}
      </p>
    </div>
  );
}

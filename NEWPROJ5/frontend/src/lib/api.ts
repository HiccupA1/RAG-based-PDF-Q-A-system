export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000/api";

const cleanedApiBase = API_BASE.endsWith("/") ? API_BASE.slice(0, -1) : API_BASE;
export const API_HOST = cleanedApiBase.endsWith("/api")
  ? cleanedApiBase.slice(0, -4)
  : cleanedApiBase;

export type SourceBlock = {
  chunk_id: string;
  doc_id: string;
  page_number: number;
  chunk_type: "page" | "text" | "table" | "image" | "ocr";
  sequence: number;
  bbox: [number, number, number, number] | null;
  content: string;
  metadata: Record<string, unknown>;
  source_path: string;
};

export type SearchResponse = {
  query: string;
  results: SourceBlock[];
};

export type DocumentRecord = {
  doc_id: string;
  source_pdf: string;
  artifacts_dir: string;
  total_pages: number;
  chunk_count: number;
};

export async function listDocuments() {
  const response = await fetch(`${API_BASE}/documents`);
  if (!response.ok) throw new Error("Failed to list documents");
  return response.json() as Promise<DocumentRecord[]>;
}

export async function uploadDocument(file: File, docId?: string) {
  const form = new FormData();
  if (docId) form.append("doc_id", docId);
  form.append("file", file);
  const response = await fetch(`${API_BASE}/documents/ingest`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Failed to ingest document");
  }
  return response.json();
}

export async function fetchDocumentChunks(docId: string) {
  const response = await fetch(`${API_BASE}/documents/${docId}/chunks`);
  if (!response.ok) throw new Error("Failed to fetch chunks");
  return response.json() as Promise<{ doc_id: string; chunks: SourceBlock[] }>;
}

export async function searchBackend(
  query: string,
  docIds?: string[],
  topK = 5
): Promise<SearchResponse> {
  const response = await fetch(`${API_BASE}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      doc_ids: docIds,
      top_k: topK,
    }),
  });
  if (!response.ok) throw new Error("Search failed");
  return response.json() as Promise<SearchResponse>;
}

export function buildChatStreamUrl(query: string, docIds?: string[], topK = 5) {
  const streamUrl = new URL(`${API_HOST}/api/chat/stream`);
  streamUrl.searchParams.set("query", query);
  streamUrl.searchParams.set("top_k", String(topK));
  if (docIds && docIds.length) {
    streamUrl.searchParams.set("doc_ids", docIds.join(","));
  }
  return streamUrl.toString();
}

export function openDocumentFileUrl(docId: string) {
  return `${API_BASE}/documents/${docId}/file`;
}

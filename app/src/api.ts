// The backend serves the built UI itself on its own port; from Vite or the Tauri shell we call it cross-origin.
// (Vite dev server is port 1420. The Tauri window's own address is tauri://localhost on macOS and Linux but
// http://tauri.localhost on Windows, so "is it http" alone does not tell the two apart.)
const inApp = "__TAURI_INTERNALS__" in window;
export const API = !inApp && location.protocol.startsWith("http") && location.port !== "1420" ? "" : "http://127.0.0.1:47810";

export interface Row {
  id: number; path: string; name: string; ext: string;
  duration: number | null; sample_rate: number | null; bit_depth: number | null; channels: number | null;
  cat_id: string | null; category: string | null; subcategory: string | null; fx_name: string | null;
  description: string | null; keywords: string | null; creator: string | null;
  source_id: number | null; library: string | null;
  fav: number; used: number; error: string | null;
  /** 1 when the user marked this sound "not this" in some search or list. */
  no?: number;
  match_start?: number | null; similarity?: number; user_edited?: number | null; used_in?: string | null;
  /** The fields filled in from a suggestion, not by the library's maker, e.g. "category,keywords". */
  suggested?: string | null;
  // Measured properties; null until the file has been analysed.
  loudness?: number | null; peak?: number | null; brightness?: number | null;
  pitch?: number | null; tonal?: number | null; attack?: number | null;
}
export interface Suggestion {
  file_id: number; name: string; library: string | null; duration: number | null;
  category: string | null; subcategory: string | null; description: string | null; keywords: string | null;
  basis: "name" | "sound"; score: number | null; state: string; has_category: string | null;
}
export interface SuggestionSummary {
  name: { new: number; applied: number; rejected: number };
  sound: { new: number; applied: number; rejected: number; new_likely: number };
  waiting: number; likely_score: number;
}
export interface SearchResult { total: number; mode: "browse" | "all" | "any" | "error" | "hybrid" | "similar"; results: Row[] }
export interface Group { label: string; like: string; ids: number[] }
/** What each 10 seconds of a long recording has in it (names as in traits.ts). */
export interface Timeline { windows: { start: number; end: number; in: string[] }[]; present: string[] }
export interface LayerRef { file_id: number; db: number; start?: number; end?: number }
type Params = Record<string, string | number | boolean | string[] | null | undefined>;
function query(params: Params): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (Array.isArray(v)) for (const x of v) qs.append(k, x);
    else if (v !== null && v !== undefined && v !== "" && v !== false) qs.set(k, String(v));
  }
  return qs.toString();
}
export interface Library {
  id: number; name: string; notes: string | null; n: number;
}
export interface Collection { id: number; name: string; n: number }
export interface Facets {
  categories: { name: string; n: number }[]; libraries: Library[];
  sample_rates: { v: number; n: number }[]; collections: Collection[];
}
export interface Status {
  embeddings: { model: string | null; embedded: number; total: number; ready: boolean; loading: boolean; error: string | null; read?: number; to_read?: number };
  files: number; roots: { id: number; path: string; source: string }[]; drag_icon: string;
  features: { measured: number; total: number }; suggestions: number;
  /** Changes when any collection is added, renamed, removed or gains or loses sounds. Absent from older backends. */
  collections?: string; counted?: boolean;
  scan: { running: boolean; phase: string | null; root: string | null; done: number; total: number; error: string | null;
    /** Started by the app's own look for new files. */ auto?: boolean; last?: Record<string, number> | null };
  embed: { running: boolean; phase: string | null; done: number; total: number; error: string | null };
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(API + path, init);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return r.json();
}
const json = (method: string, body?: unknown): RequestInit =>
  ({ method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  search: (params: Params, signal?: AbortSignal) => req<SearchResult>(`/search?${query(params)}`, { signal }),
  /** A list of sounds in a few groups by how they sound; empty when it is too short for that. */
  groups: (ids: number[], starts: Record<number, number>) => req<{ groups: Group[] }>("/groups", json("POST", { ids, starts })),
  timeline: (id: number, signal?: AbortSignal) => req<Timeline>(`/file/${id}/timeline`, { signal }),
  /** The layers played together, written as one WAV; its path. */
  layersExport: (layers: LayerRef[]) => req<{ path: string }>("/layers/export", json("POST", { layers })),
  layersSoundcraft: (layers: LayerRef[]) => req<{ session: string; problems: string[] }>("/layers/soundcraft", json("POST", { layers })),
  facets: () => req<Facets>("/facets"),
  status: () => req<Status>("/status"),
  peaks: (id: number, signal?: AbortSignal, ahead = false) => req<{ duration: number; peaks: number[] }>(`/file/${id}/peaks${ahead ? "?ahead=true" : ""}`, { signal }),
  dragPath: (id: number) => req<{ path: string }>(`/file/${id}/drag`),
  /** A WAV of just the part of a sound from `start` to `end` seconds, written to the cache; its path. */
  regionPath: (id: number, start: number, end: number) => req<{ path: string }>("/export-region", json("POST", { file_id: id, start, end })),
  reveal: (id: number) => req(`/file/${id}/reveal`, json("POST")),
  /** Library sounds that sound like any audio file on this computer. */
  similarFile: (path: string) => req<SearchResult>("/similar-file", json("POST", { path, limit: 200 })),
  /** Opens the Mac's file picker; null when cancelled. */
  /** Opens a spotted video's session in SoundCraft; fails with "not found" when the app does not know where SoundCraft is. */
  soundcraftOpen: (folder: string) => req<{ session: string; problems: string[] }>("/soundcraft/open", json("POST", { folder })),
  soundcraftChoose: (path: string) => req<{ app: string | null }>("/soundcraft", json("PUT", { path })),
  pickFile: (kind: "audio" | "video" | "folder" | "app") => req<{ path: string | null }>("/pick-file", json("POST", { kind })),
  suggestions: (basis: string, state: string) =>
    req<{ summary: SuggestionSummary; rows: Suggestion[] }>(`/suggestions?basis=${basis}&state=${state}&limit=300`),
  suggestionsDo: (what: "apply" | "undo" | "reject", body: { ids?: number[]; basis?: string; min_score?: number }) =>
    req<{ changed: number }>(`/suggestions/${what}`, json("POST", body)),
  /** Tell the backend what was done with sounds, for the assistant; failures do not matter. */
  activity: (ids: number[], kind: "played" | "dragged") => void req("/activity", json("POST", { ids, kind })).catch(() => null),
  /** Mark a sound as not the one wanted (in the search or list named by `wanted`), or take the mark off. */
  judge: (file_id: number, no: boolean, wanted: string) => req("/judged", json("POST", { file_id, no, wanted })),
  files: (ids: number[]) => req<SearchResult>(`/files?ids=${ids.join(",")}`),
  similar: (id: number, params: Params = {}) => req<SearchResult>(`/similar?${query({ ...params, file_id: id, limit: 200 })}`),
  setInCollection: (collection: number, file: number, on: boolean) =>
    req(`/collections/${collection}/files/${file}`, json(on ? "PUT" : "DELETE")),
  createCollection: (name: string) => req<Collection>("/collections", json("POST", { name })),
  deleteCollection: (id: number) => req(`/collections/${id}`, json("DELETE")),
  patchSource: (id: number, patch: Record<string, unknown>) => req(`/sources/${id}`, json("PATCH", patch)),
  renameCollection: (id: number, name: string) => req(`/collections/${id}`, json("PATCH", { name })),
  markCollectionUsed: (id: number) => req<{ changed: number; project: string }>(`/collections/${id}/mark-used`, json("POST")),
  editMetadata: (ids: number[], fields: Record<string, string>) => req<{ updated: number }>("/metadata", json("PATCH", { ids, fields })),
  writeBack: (ids: number[]) =>
    req<{ results: { id: number; name: string; status: string; detail?: string }[] }>("/write-back", json("POST", { ids })),
  setUsage: (ids: number[], project: string, used = true) => req<{ changed: number }>("/usage", json("POST", { ids, project, used })),
  addRoot: (path: string) => req<{ id: number }>("/roots", json("POST", { path })),
  scan: () => req("/scan", json("POST")),
  matching: () => req<{ built: boolean; libraries: { id: number; total: number; matched: number; waiting: number; unreadable: number }[] }>("/matching"),
  embed: (stop = false) => req(`/embed${stop ? "?stop=true" : ""}`, json("POST")),
  audioUrl: (id: number) => `${API}/file/${id}/audio`,
};

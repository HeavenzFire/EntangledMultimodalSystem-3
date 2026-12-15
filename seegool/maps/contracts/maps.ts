// Seegool Maps — W05 | Creator: Zachary Dakota Hulse
// Stable cross-worker contracts. Implementations must preserve the local-first boundary.

export type TernaryVerdict = "AFFIRM" | "NEEDS_EVIDENCE" | "REJECT";
export type ConsentDecision = "ALLOW" | "DENY";

export interface Wgs84Coordinate {
  latitude: number;
  longitude: number;
  datum?: "WGS84";
}

export interface GeoBounds {
  west: number;
  south: number;
  east: number;
  north: number;
}

export interface LocationConsent {
  approved: true;
  recipient: string;
  purpose: string;
  fields: readonly string[];
  expiresAt: number;
  revoked?: boolean;
}

export interface LocationShareRequest {
  recipient: string;
  purpose: string;
  fields: readonly string[];
}

export interface PolicyResult {
  decision: ConsentDecision;
  reason: string;
}

export interface LocalPlaceQuery {
  text: string;
  categories?: readonly string[];
  bounds?: GeoBounds;
  limit?: number;
}

export interface PlaceRecord {
  id: string;
  label: string;
  coordinate: Wgs84Coordinate;
  category?: string;
  sourceLicense: string;
}

export interface LocalPlaceSearch {
  searchLocal(query: LocalPlaceQuery): Promise<readonly PlaceRecord[]>;
}

export interface MapPackManifest {
  schemaVersion: 1;
  packId: string;
  bounds: GeoBounds;
  tileFormat: "mbtiles" | "seegool-tilepack";
  contentSha256: string;
  attribution: readonly string[];
  licenseIds: readonly string[];
}

export interface MapPackStore {
  listPacks(): Promise<readonly MapPackManifest[]>;
  verifyPack(packId: string): Promise<{ valid: boolean; reason?: string }>;
  importUserSelectedPack(sourceHandle: unknown): Promise<MapPackManifest>;
}

export interface RouteRequest {
  origin: Wgs84Coordinate;
  destination: Wgs84Coordinate;
  profile: "walk" | "cycle" | "drive" | "wheelchair";
  avoid?: readonly ("tolls" | "stairs" | "unpaved")[];
}

export interface RouteResult {
  geometry: readonly Wgs84Coordinate[];
  distanceMeters: number;
  durationSeconds?: number;
  warnings: readonly string[];
  sourceDataset: string;
}

export interface OfflineRouter {
  routeLocal(request: RouteRequest): Promise<RouteResult>;
}

export interface WorkerLocationBridge {
  shareLocation(
    request: LocationShareRequest,
    consent: LocationConsent,
    payload: Readonly<{ coordinate: Wgs84Coordinate }>
  ): Promise<PolicyResult>;
}

export interface EvidenceReview {
  role: "builder" | "tester" | "adversary" | "documenter";
  verdict: TernaryVerdict;
  evidenceRef: string;
  summary?: string;
}

export interface ConsensusResult {
  mergeAllowed: boolean;
  status: TernaryVerdict;
  missing: readonly string[];
  rejected: readonly string[];
  pending: readonly string[];
}

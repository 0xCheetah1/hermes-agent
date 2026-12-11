// Recognition panel data layer (pure logic + small read-only SQLite access).
//
// Rules: telemetry only - every number is a row the recognition plugin wrote to runtime.sqlite; nothing is estimated and
// similarity is never presented as accuracy. Reads happen in the TUI process (never the agent's), are tiny and read-only, and fail
// soft (an unreadable database is reported, not hidden). No LLM calls. The panel is display-only: closing it changes nothing
// about recognition, the subconscious or the inline hints.

import { execFile } from 'node:child_process'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

export const DELIVERED = ['injected', 'injected_cached', 'doc_fallback']
export const GREEN_FOR_S = 8
export const RED_FOR_S = 30

export type BrainState = 'green' | 'grey' | 'quiet' | 'red' | 'yellow'
export type SubconsciousOutcome = 'empty' | 'found' | null
export type PanelMode = 'compact' | 'icon' | 'off'
export type Verdict = '' | 'irrelevant' | 'useful'

export interface RecEvent {
  concept: string
  decision: string
  doc: string
  error: string
  hint: string
  id: number
  latencyMs: number
  section: string
  sim: number
  tool: string
  ts: number
  verdict: Verdict
}

export interface RecSnapshot {
  acks: Record<string, number>
  at: number
  cached: number
  counts: Record<string, number>
  day: { delivered: number; errors: number; timeouts: number }
  delivered: number
  error: string
  events: RecEvent[]
  lastDecision: string
  lastScore: null | number
  lastScoreAt: null | number
  lastTs: number
  ok: boolean
  p50: null | number
  p95: null | number
}

export const emptySnapshot = (error = ''): RecSnapshot => ({
  acks: {},
  at: Date.now() / 1000,
  cached: 0,
  counts: {},
  day: { delivered: 0, errors: 0, timeouts: 0 },
  delivered: 0,
  error,
  events: [],
  lastDecision: '',
  lastScore: null,
  lastScoreAt: null,
  lastTs: 0,
  ok: false,
  p50: null,
  p95: null
})

// ── paths and preferences (per profile: HERMES_HOME is the profile's own home) ─────────────────────

export const hermesHome = () => process.env.HERMES_HOME || join(homedir(), '.hermes')
export const recognitionHome = () => process.env.RECOGNITION_HOME || join(homedir(), '.hermes', 'recognition')
export const runtimeDbPath = () => process.env.RECOGNITION_RUNTIME_DB || join(recognitionHome(), 'runtime.sqlite')
export const prefsPath = () => join(hermesHome(), 'recognition_panel.json')

export const profileName = (home = hermesHome()) => {
  const m = /[\\/]profiles[\\/]([^\\/]+)[\\/]?$/.exec(home)

  return m?.[1] ?? 'default'
}

const readPrefs = (): Record<string, unknown> => {
  try {
    const v = JSON.parse(readFileSync(prefsPath(), 'utf8'))

    return v && typeof v === 'object' ? (v as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

/** The TUI keeps its own key so the classic CLI's preference (default: off) is never overwritten. Default here: compact. */
export function loadMode(): PanelMode {
  const m = readPrefs().tui_mode

  return m === 'icon' || m === 'off' || m === 'compact' ? m : 'compact'
}

export function saveMode(mode: PanelMode): void {
  try {
    writeFileSync(prefsPath(), JSON.stringify({ ...readPrefs(), tui_mode: mode }))
  } catch {
    /* read-only home: the preference just does not persist */
  }
}

// ── SQLite (Node built-in; loaded lazily so a runtime without it only loses the panel) ─────────────

type Db = {
  close(): void
  exec(sql: string): void
  prepare(sql: string): {
    all(...p: unknown[]): Record<string, unknown>[]
    get(...p: unknown[]): Record<string, unknown> | undefined
    run(...p: unknown[]): unknown
  }
}

async function openDb(path: string, readOnly: boolean): Promise<Db> {
  const { DatabaseSync } = (await import('node:sqlite')) as unknown as {
    DatabaseSync: new (p: string, o?: Record<string, unknown>) => Db
  }

  return new DatabaseSync(path, { open: true, readOnly, timeout: 5000 })
}

const num = (v: unknown, d = 0) =>
  typeof v === 'number' && Number.isFinite(v) ? v : typeof v === 'bigint' ? Number(v) : d

function parseDetail(raw: unknown): Record<string, unknown> {
  try {
    const v = JSON.parse(String(raw || '{}'))

    return v && typeof v === 'object' ? (v as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

const str = (v: unknown, n = 400) => (typeof v === 'string' ? v.slice(0, n) : '')

export async function readSnapshot(sessionKey: string, profile: string, now = Date.now() / 1000): Promise<RecSnapshot> {
  const path = runtimeDbPath()
  const snap = emptySnapshot()
  snap.at = now

  if (!existsSync(path)) {
    snap.error = 'no runtime.sqlite yet'

    return snap
  }

  let db: Db | null = null

  try {
    db = await openDb(path, true)
    const has = (name: string) => !!db!.prepare('SELECT 1 FROM sqlite_master WHERE name=?').get(name)
    const fb = has('feedback')

    const rows = db
      .prepare(
        `SELECT d.id, d.ts, d.tool, d.decision, d.doc_key, d.score, d.vec, d.latency_ms, d.detail, ${fb ? 'f.verdict' : 'NULL'} AS verdict
         FROM decisions d ${fb ? 'LEFT JOIN feedback f ON f.decision_id=d.id' : ''} WHERE d.session_id=? ORDER BY d.id DESC LIMIT 60`
      )
      .all(sessionKey || '')

    if (has('topic_ledger')) {
      for (const r of db
        .prepare('SELECT status, count(*) n FROM topic_ledger WHERE session_id=? GROUP BY status')
        .all(sessionKey || '')) {
        snap.acks[String(r.status)] = num(r.n)
      }
    }

    for (const r of db
      .prepare(
        "SELECT decision, count(*) n FROM decisions WHERE ts>? AND json_valid(detail) AND json_extract(detail,'$.profile')=? GROUP BY decision"
      )
      .all(now - 86400, profile)) {
      const k = String(r.decision)
      const n = num(r.n)

      if (DELIVERED.includes(k)) {
        snap.day.delivered += n
      } else if (k === 'timeout') {
        snap.day.timeouts += n
      } else if (k === 'error') {
        snap.day.errors += n
      }
    }

    const lat: number[] = []
    const events: RecEvent[] = []

    for (const r of rows) {
      const d = parseDetail(r.detail)
      const decision = String(r.decision)
      const section = str(d.section, 80)
      const signatureWeight = section === 'signature' ? num(d.weight, -1) : -1
      const sim = signatureWeight >= 0 ? signatureWeight : num(r.vec) || num(r.score)
      const verdict = r.verdict === 'useful' || r.verdict === 'irrelevant' ? r.verdict : ''

      events.push({
        concept: str(d.concept, 160),
        decision,
        doc: str(r.doc_key, 200),
        error: str(d.error, 200),
        hint: str(d.hint, 600),
        id: num(r.id),
        latencyMs: num(r.latency_ms),
        section,
        sim: DELIVERED.includes(decision) || decision === 'subconscious_event' ? sim : 0,
        tool: str(r.tool, 40),
        ts: num(r.ts),
        verdict
      })
      snap.counts[decision] = (snap.counts[decision] ?? 0) + 1

      if (decision === 'injected' && num(r.latency_ms) > 0 && lat.length < 40) {
        lat.push(num(r.latency_ms))
      }
    }

    // `no_match` is every tool call where recognition looked and found nothing — by far the most common row, and not
    // individually interesting (there's nothing to inspect). The aggregate count above still shows it; the list below is
    // for events worth looking at: delivered hints, suppressed repeats, timeouts, errors.
    snap.events = events.filter(e => e.decision !== 'subconscious_event' && e.decision !== 'no_match').slice(0, 30)
    snap.delivered = DELIVERED.reduce((a, k) => a + (snap.counts[k] ?? 0), 0)
    snap.cached = snap.counts.injected_cached ?? 0

    if (lat.length) {
      const sorted = [...lat].sort((a, b) => a - b)
      const mid = sorted.length >> 1
      snap.p50 = sorted.length % 2 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2
      snap.p95 = sorted[Math.min(sorted.length - 1, Math.floor(0.95 * sorted.length))]!
    }

    const delivered = events.find(e => DELIVERED.includes(e.decision))
    snap.lastScore = delivered ? delivered.sim : null
    snap.lastScoreAt = delivered ? delivered.ts : null

    if (events[0]) {
      snap.lastTs = events[0].ts
      snap.lastDecision = events[0].decision
    }

    snap.ok = true
  } catch (e) {
    snap.error =
      `${e instanceof Error ? e.constructor.name : 'Error'}: ${e instanceof Error ? e.message : String(e)}`.slice(0, 80)
  } finally {
    try {
      db?.close()
    } catch {
      /* ignore */
    }
  }

  return snap
}

/** Manual relevance verdict ('' clears). Writes only the panel's own `feedback` table. */
export async function writeFeedback(decisionId: number, verdict: Verdict): Promise<boolean> {
  let db: Db | null = null

  try {
    db = await openDb(runtimeDbPath(), false)
    db.exec(
      'CREATE TABLE IF NOT EXISTS feedback (decision_id INTEGER PRIMARY KEY, verdict TEXT NOT NULL, ts REAL NOT NULL)'
    )

    if (verdict) {
      db.prepare('INSERT OR REPLACE INTO feedback(decision_id, verdict, ts) VALUES (?,?,?)').run(
        decisionId,
        verdict,
        Date.now() / 1000
      )
    } else {
      db.prepare('DELETE FROM feedback WHERE decision_id=?').run(decisionId)
    }

    return true
  } catch {
    return false
  } finally {
    try {
      db?.close()
    } catch {
      /* ignore */
    }
  }
}

/** Vector coverage (embedded cues / all cues) from the 9 GB knowledge DB. Asynchronous in a child process and cached, so it
 *  can never block the UI; '—' when unavailable. */
let coverageCache: { at: number; value: [number, number] | null } = { at: 0, value: null }

export function coverage(): [number, number] | null {
  const now = Date.now()

  if (now - coverageCache.at > 3600_000) {
    coverageCache = { at: now, value: coverageCache.value }
    const db = process.env.RECOGNITION_DB || join(recognitionHome(), 'recognition.sqlite')

    const code =
      "import sqlite3,sys;c=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True,timeout=1);" +
      "print(c.execute('select count(*) from cue_vectors').fetchone()[0],c.execute('select count(*) from cues').fetchone()[0])"

    execFile('python3', ['-c', code, db], { timeout: 60_000 }, (err, out) => {
      if (!err) {
        const [a, b] = String(out).trim().split(/\s+/).map(Number)

        if (Number.isFinite(a) && Number.isFinite(b) && b > 0) {
          coverageCache = { at: Date.now(), value: [a!, b!] }
        }
      }
    })
  }

  return coverageCache.value
}

// ── state logic (pure) ───────────────────────────────────────────────────────────────────────────

/** grey idle - green the subconscious found something (or a hint was just delivered) - quiet the subconscious ran and
 *  found nothing - yellow subconscious processing - red a timeout/error or unreadable telemetry.
 *
 *  The subconscious's own result (found/empty) is sticky — it reflects the LAST completed run, not a timer, since a run
 *  can finish minutes before anyone looks at the panel and "it already went back to idle" read as broken. A plain
 *  (non-subconscious) hint delivery still only flashes green for GREEN_FOR_S: that signal fires often enough that a
 *  timer reads as activity, not as a stuck state. */
export function brainState(
  snap: RecSnapshot,
  sub: { active: boolean; outcome: SubconsciousOutcome },
  now = Date.now() / 1000
): BrainState {
  const age = now - snap.lastTs

  if (!snap.ok && snap.error && !snap.error.startsWith('no runtime')) {
    return 'red'
  }

  if ((snap.lastDecision === 'error' || snap.lastDecision === 'timeout') && age <= RED_FOR_S) {
    return 'red'
  }

  if (sub.active) {
    return 'yellow'
  }

  if (sub.outcome === 'found') {
    return 'green'
  }

  if (sub.outcome === 'empty') {
    return 'quiet'
  }

  if (DELIVERED.includes(snap.lastDecision) && age <= GREEN_FOR_S) {
    return 'green'
  }

  return 'grey'
}

export const STATE_WORD: Record<BrainState, string> = {
  green: 'triggered',
  grey: 'idle',
  quiet: 'no insight',
  red: 'error',
  yellow: 'subconscious'
}

export function bar(sim: null | number, cells = 8): string {
  if (sim === null) {
    return '·'.repeat(cells)
  }

  const filled = Math.max(0, Math.min(cells, Math.round(sim * cells)))

  return '█'.repeat(filled) + '░'.repeat(cells - filled)
}

export const fmtMs = (v: null | number) => (v === null ? '—' : `${Math.round(v)}ms`)

/** Subconscious lifecycle from `plugin.subconscious.status` events: started/exploring are active, anything else ends it. */
export function subconsciousActive(state: string): boolean {
  const s = state.trim().toLowerCase()

  return s === 'started' || s === 'exploring'
}

export function fmtCoverage(c: [number, number] | null): string {
  return c && c[1]
    ? `${Math.round((100 * c[0]) / c[1])}% (${c[0].toLocaleString('en-US')}/${c[1].toLocaleString('en-US')})`
    : '—'
}

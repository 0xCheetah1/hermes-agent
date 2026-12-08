import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import {
  bar,
  brainState,
  emptySnapshot,
  loadMode,
  profileName,
  readSnapshot,
  saveMode,
  subconsciousActive,
  writeFeedback
} from '../sdk/apps/recognitionData.js'

const SCHEMA = `CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session_id TEXT, tool TEXT, fingerprint TEXT,
decision TEXT, cue_id TEXT, doc_key TEXT, score REAL, fts REAL, vec REAL, latency_ms REAL, detail TEXT);
CREATE TABLE feedback (decision_id INTEGER PRIMARY KEY, verdict TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE topic_ledger (id INTEGER PRIMARY KEY, session_id TEXT, status TEXT);`

let dir = ''
const saved = { db: process.env.RECOGNITION_RUNTIME_DB, home: process.env.HERMES_HOME }

function seed(rows: Array<[string, string, number, number, number, Record<string, unknown>?]>) {
  const db = new DatabaseSync(join(dir, 'runtime.sqlite'))
  db.exec(SCHEMA)

  for (const [sess, decision, vec, lat, ago, detail] of rows) {
    db.prepare(
      'INSERT INTO decisions(ts,session_id,tool,fingerprint,decision,cue_id,doc_key,score,fts,vec,latency_ms,detail) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)'
    ).run(
      Date.now() / 1000 - ago,
      sess,
      'terminal',
      'fp',
      decision,
      'c1',
      'kg/x.md',
      vec,
      0,
      vec,
      lat,
      JSON.stringify({ profile: 'naruto', ...detail })
    )
  }

  db.close()
}

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rec-'))
  process.env.RECOGNITION_RUNTIME_DB = join(dir, 'runtime.sqlite')
  process.env.HERMES_HOME = join(dir, 'profiles', 'naruto')
})

afterEach(() => {
  process.env.RECOGNITION_RUNTIME_DB = saved.db
  process.env.HERMES_HOME = saved.home
})

describe('recognition panel data', () => {
  it('reads only the requested session and counts real rows', async () => {
    seed([
      ['s1', 'injected', 0.62, 150, 1, { concept: 'IDOR', hint: '[associative recall] IDOR' }],
      ['s1', 'injected_cached', 0.6, 0, 2],
      ['s1', 'timeout', 0, 600, 3],
      ['s2', 'injected', 0.9, 100, 1]
    ])

    const snap = await readSnapshot('s1', 'naruto')

    expect(snap.ok).toBe(true)
    expect(snap.delivered).toBe(2)
    expect(snap.cached).toBe(1)
    expect(snap.counts.timeout).toBe(1)
    expect(snap.events).toHaveLength(3) // s2 never leaks in
    expect(snap.day.delivered).toBe(3)
    expect((await readSnapshot('s1', 'madara')).day.delivered).toBe(0) // profile isolation on the 24h line
  })

  it('reports a missing or unreadable database instead of inventing numbers', async () => {
    const none = await readSnapshot('s', 'p')

    expect(none.ok).toBe(false)
    expect(none.lastScore).toBeNull()
    expect(none.delivered).toBe(0)

    writeFileSync(join(dir, 'runtime.sqlite'), 'not a database')
    expect((await readSnapshot('s', 'p')).ok).toBe(false)
  })

  it('records and clears manual relevance feedback', async () => {
    seed([['s1', 'injected', 0.62, 150, 1]])
    const id = (await readSnapshot('s1', 'naruto')).events[0]!.id

    expect(await writeFeedback(id, 'useful')).toBe(true)
    expect((await readSnapshot('s1', 'naruto')).events[0]!.verdict).toBe('useful')
    expect(await writeFeedback(id, 'irrelevant')).toBe(true)
    expect((await readSnapshot('s1', 'naruto')).events[0]!.verdict).toBe('irrelevant')
    expect(await writeFeedback(id, '')).toBe(true)
    expect((await readSnapshot('s1', 'naruto')).events[0]!.verdict).toBe('')
  })

  it('maps acknowledgements from the topic ledger', async () => {
    seed([['s1', 'injected', 0.62, 150, 1]])
    const db = new DatabaseSync(join(dir, 'runtime.sqlite'))
    db.exec("INSERT INTO topic_ledger(session_id,status) VALUES ('s1','tried_found'),('s1','delivered'),('s2','later')")
    db.close()

    expect((await readSnapshot('s1', 'naruto')).acks).toEqual({ delivered: 1, tried_found: 1 })
  })
})

describe('brain icon state', () => {
  const at = (decision: string, age: number) => {
    const s = emptySnapshot()
    s.ok = true
    s.lastDecision = decision
    s.lastTs = Date.now() / 1000 - age

    return s
  }

  const idle = { active: false, outcome: null } as const
  const working = { active: true, outcome: null } as const

  it.each([
    ['injected', 100, idle, 'grey'],
    ['injected', 2, idle, 'green'],
    ['injected', 2, working, 'yellow'],
    ['error', 3, working, 'red'],
    ['timeout', 3, idle, 'red'],
    ['error', 100, idle, 'grey']
  ] as const)('%s %ss subconscious=%o -> %s', (decision, age, sub, expected) => {
    expect(brainState(at(decision, age), sub)).toBe(expected)
  })

  it('turns red when telemetry is unreadable but not when it simply does not exist yet', () => {
    expect(brainState(emptySnapshot('SqliteError: disk image is malformed'), idle)).toBe('red')
    expect(brainState(emptySnapshot('no runtime.sqlite yet'), idle)).toBe('grey')
  })

  it('holds the subconscious result (no decay) until the next run, outranking a stale plain hint', () => {
    const stale = at('injected', 999) // long past GREEN_FOR_S, so a plain hint alone would read grey

    expect(brainState(stale, { active: false, outcome: 'found' })).toBe('green')
    expect(brainState(stale, { active: false, outcome: 'empty' })).toBe('quiet')
    expect(brainState(stale, { active: true, outcome: 'found' })).toBe('yellow') // active still wins while it reruns
  })

  it('follows the subconscious lifecycle events', () => {
    expect(subconsciousActive('started')).toBe(true)
    expect(subconsciousActive('Exploring')).toBe(true)
    expect(['insight', 'silent', 'failed', 'cancelled', ''].some(subconsciousActive)).toBe(false)
  })
})

describe('preferences and helpers', () => {
  it('remembers the mode per profile without touching the classic CLI key', () => {
    mkdirSync(join(dir, 'profiles', 'naruto'), { recursive: true })
    mkdirSync(join(dir, 'profiles', 'madara'), { recursive: true })
    process.env.HERMES_HOME = join(dir, 'profiles', 'naruto')
    expect(loadMode()).toBe('compact') // default on in the TUI
    saveMode('icon')
    expect(loadMode()).toBe('icon')
    process.env.HERMES_HOME = join(dir, 'profiles', 'madara')
    expect(loadMode()).toBe('compact') // another profile is independent
    expect(profileName('/home/u/.hermes/profiles/naruto')).toBe('naruto')
    expect(profileName('/home/u/.hermes')).toBe('default')
  })

  it('draws a similarity bar and a placeholder when there is no data', () => {
    expect(bar(0.5, 8)).toBe('████░░░░')
    expect(bar(null, 4)).toBe('····')
  })
})

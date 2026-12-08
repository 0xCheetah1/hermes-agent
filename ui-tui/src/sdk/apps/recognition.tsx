import { Box, Text } from '@hermes/ink'
import { mix } from '@hermes/shared/color'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useEffect } from 'react'

import { useGateway } from '../../app/gatewayContext.js'
import { $overlayState, patchOverlayState } from '../../app/overlayStore.js'
import { $uiState } from '../../app/uiStore.js'
import { Overlay } from '../../components/overlay.js'
import type { Theme } from '../../theme.js'
import { launchWidget, openWidget } from '../host.js'
import { defineWidgetApp } from '../registry.js'
import { isCtrl } from '../types.js'

import {
  bar,
  brainState,
  type BrainState,
  coverage,
  emptySnapshot,
  fmtCoverage,
  fmtMs,
  loadMode,
  type PanelMode,
  profileName,
  readSnapshot,
  type RecSnapshot,
  saveMode,
  STATE_WORD,
  subconsciousActive,
  type Verdict,
  writeFeedback
} from './recognitionData.js'

/**
 * Recognition observability panel.
 *
 *   /recognition          compact card pinned top-right (a RESERVED rail: the transcript reflows beside it, nothing is covered)
 *   /recognition-icon     tiny brain icon in the same corner
 *   /recognition-detail   full detail: recent events, sources, hints, latency, coverage, manual useful/irrelevant marks
 *
 * Click the card header to shrink to the icon, the body (or the icon) to open the detail view. Every figure is a row the recognition
 * plugin wrote to runtime.sqlite; similarity is cosine similarity, never accuracy. Display-only: closing it changes nothing about
 * recognition, the subconscious or the inline hints. No LLM calls; reads are small, read-only and happen in this process.
 */

const CARD_W = 34
const ICON_W = 8
const NARROW_COLS = 100 // below this the card collapses to the icon; restored when the terminal widens again
const POLL_MS = 1500

// ── shared live feed (one poller no matter how many recognition widgets are open) ─────────────────

interface Feed {
  snap: RecSnapshot
  sub: { active: boolean; state: string }
}

export const $recFeed = atom<Feed>({ snap: emptySnapshot('starting'), sub: { active: false, state: '' } })

const sessionKey = () => {
  const ui = $uiState.get()

  return ui.storedSid || ui.sid || ''
}

export async function refreshFeed(): Promise<void> {
  const snap = await readSnapshot(sessionKey(), profileName())
  $recFeed.set({ ...$recFeed.get(), snap })
}

let users = 0
let timer: null | ReturnType<typeof setInterval> = null
let detach: (() => void) | null = null

function useFeed() {
  const { gw } = useGateway()

  useEffect(() => {
    users += 1

    if (users === 1) {
      void refreshFeed()
      timer = setInterval(() => void refreshFeed(), POLL_MS)

      const onEvent = (ev: { payload?: { state?: string }; type?: string }) => {
        if (ev?.type === 'plugin.subconscious.status') {
          const state = String(ev.payload?.state ?? '')
          $recFeed.set({ ...$recFeed.get(), sub: { active: subconsciousActive(state), state } })
        }
      }

      const emitter = gw as unknown as { off?: (e: string, f: unknown) => void; on: (e: string, f: unknown) => void }
      emitter.on('event', onEvent)
      detach = () => emitter.off?.('event', onEvent)
    }

    return () => {
      users -= 1

      if (users === 0) {
        timer && clearInterval(timer)
        timer = null
        detach?.()
        detach = null
      }
    }
  }, [gw])

  return useStore($recFeed)
}

// ── presentation ───────────────────────────────────────────────────────────────────────────────

const stateColor = (t: Theme, s: BrainState) =>
  ({ green: t.color.ok, grey: t.color.muted, red: t.color.error, yellow: t.color.warn })[s]

const cardBg = (t: Theme) => mix(t.color.statusBg, t.color.accent, 0.1)

function subLabel(feed: Feed): string {
  return feed.sub.active ? feed.sub.state || 'working' : 'idle'
}

function Card({ t }: { t: Theme }) {
  const feed = useFeed()
  const { snap } = feed
  const state = brainState(snap, feed.sub.active)
  const color = stateColor(t, state)
  const counts = snap.counts
  const sim = snap.lastScore
  const bg = cardBg(t)
  const hintEv = snap.events.find(e => ['injected', 'injected_cached', 'doc_fallback'].includes(e.decision))
  const lastHint = hintEv ? hintEv.concept || hintEv.doc.split('/').pop() || '' : ''

  return (
    <Box
      backgroundColor={bg}
      borderColor={color}
      borderStyle="round"
      flexDirection="column"
      opaque
      paddingX={1}
      width={CARD_W}
    >
      <Box onClick={() => launchWidget('recognition-icon')}>
        <Text bold color={color} wrap="truncate-end">
          🧠 Recognition ● {STATE_WORD[state]}
        </Text>
      </Box>
      <Box flexDirection="column" onClick={() => openWidget(recognitionDetailApp, { selected: 0 })}>
        {snap.ok ? (
          <>
            <Text wrap="truncate-end">
              <Text color={t.color.muted}>sim </Text>
              <Text color={t.color.ok}>{bar(sim)}</Text>
              <Text color={t.color.text}> {sim === null ? '—' : sim.toFixed(2)}</Text>
            </Text>
            <Text wrap="truncate-end">
              <Text color={t.color.muted}>hints </Text>
              <Text color={t.color.text}>{snap.delivered}</Text>
              {snap.cached ? <Text color={t.color.muted}> ({snap.cached} cached)</Text> : null}
            </Text>
            {lastHint ? (
              <Text wrap="truncate-end">
                <Text color={t.color.ok}>💡 </Text>
                <Text color={t.color.text}>{lastHint}</Text>
              </Text>
            ) : null}
            <Text wrap="truncate-end">
              <Text color={t.color.muted}>subcon </Text>
              <Text color={feed.sub.active ? t.color.warn : t.color.text}>{subLabel(feed)}</Text>
            </Text>
            <Text wrap="truncate-end">
              <Text color={t.color.muted}>latency </Text>
              <Text color={t.color.text}>{fmtMs(snap.p50)}</Text>
              <Text color={t.color.muted}>
                {' '}
                · {counts.timeout ?? 0} t/o{counts.error ? ` · ${counts.error} err` : ''}
              </Text>
            </Text>
          </>
        ) : (
          <Text color={snap.error.startsWith('no runtime') ? t.color.muted : t.color.error} wrap="truncate-end">
            {snap.error || 'no telemetry'}
          </Text>
        )}
      </Box>
    </Box>
  )
}

function Icon({ t }: { t: Theme }) {
  const feed = useFeed()
  const state = brainState(feed.snap, feed.sub.active)

  return (
    <Box backgroundColor={cardBg(t)} onClick={() => launchWidget('recognition')} opaque paddingX={1} width={ICON_W}>
      <Text color={stateColor(t, state)}>🧠 ●</Text>
    </Box>
  )
}

export interface DetailState {
  selected: number
}

const clock = (ts: number) => (ts ? new Date(ts * 1000).toTimeString().slice(0, 8) : '--:--:--')

function Detail({ cols, rows, selected, t }: { cols: number; rows: number; selected: number; t: Theme }) {
  const feed = useFeed()
  const { snap } = feed
  const state = brainState(snap, feed.sub.active)
  const color = stateColor(t, state)
  const width = Math.min(104, Math.max(60, cols - 6))
  const inner = width - 4
  const fit = (s: string, n = inner) => (s.length > n ? `${s.slice(0, Math.max(0, n - 1))}…` : s)
  const c = snap.counts
  const a = snap.acks
  const cov = coverage()
  const events = snap.events
  const listRows = Math.max(4, Math.min(10, rows - 24))
  const start = events.length > listRows ? Math.max(0, Math.min(selected - listRows + 1, events.length - listRows)) : 0
  const ev = events[selected]

  return (
    <Overlay backdrop zone="center">
      <Box
        backgroundColor={cardBg(t)}
        borderColor={color}
        borderStyle="round"
        flexDirection="column"
        opaque
        paddingX={1}
        width={width}
      >
        <Text bold color={color}>
          🧠 Recognition ● {STATE_WORD[state]} <Text color={t.color.muted}>· profile {profileName()}</Text>
        </Text>
        {!snap.ok ? <Text color={t.color.error}>{snap.error}</Text> : null}
        <Text color={t.color.muted}>
          {fit(
            `session: ${snap.delivered} delivered · ${c.no_match ?? 0} no match · ${c.timeout ?? 0} timeouts · ${c.error ?? 0} errors · ${c.suppressed_topic ?? 0} repeats silenced`
          )}
        </Text>
        <Text color={t.color.muted}>
          {fit(
            `latency p50 ${fmtMs(snap.p50)} p95 ${fmtMs(snap.p95)} · vector coverage ${fmtCoverage(cov)} · subconscious ${subLabel(feed)}`
          )}
        </Text>
        <Text color={t.color.muted}>
          {fit(
            `agent: tried ${(a.tried_found ?? 0) + (a.tried_nothing ?? 0)} (found ${a.tried_found ?? 0}) · not applicable ${a.not_applicable ?? 0} · later ${a.later ?? 0} · no reply ${a.delivered ?? 0}`
          )}
        </Text>
        <Text color={t.color.muted}>
          {fit(
            `profile 24h: ${snap.day.delivered} delivered · ${snap.day.timeouts} timeouts · ${snap.day.errors} errors`
          )}
        </Text>
        <Text color={t.color.muted}>{'─'.repeat(inner)}</Text>
        {events.length === 0 ? (
          <Text color={t.color.muted}>no recognition events in this session yet</Text>
        ) : (
          events.slice(start, start + listRows).map((e, i) => {
            const idx = start + i
            const mark = e.verdict === 'useful' ? '✓' : e.verdict === 'irrelevant' ? '✗' : '·'
            const mc = e.verdict === 'useful' ? t.color.ok : e.verdict === 'irrelevant' ? t.color.error : t.color.muted

            return (
              <Text inverse={idx === selected} key={e.id} wrap="truncate-end">
                <Text color={mc}>
                  {mark}
                  {['injected', 'injected_cached', 'doc_fallback'].includes(e.decision) ? '💡' : ' '}
                </Text>
                {fit(
                  `${idx === selected ? '▸' : ' '}${clock(e.ts)} ${e.decision.slice(0, 15).padEnd(15)} ${e.sim ? e.sim.toFixed(2) : ' — '} ${e.tool}`,
                  inner - 2
                )}
              </Text>
            )
          })
        )}
        {ev ? (
          <>
            <Text color={t.color.muted}>{'─'.repeat(inner)}</Text>
            {ev.doc ? (
              <Text wrap="truncate-end">
                <Text color={t.color.muted}>source </Text>
                {fit(ev.doc + (ev.section ? ` §${ev.section}` : ''), inner - 7)}
              </Text>
            ) : null}
            {ev.concept ? (
              <Text wrap="truncate-end">
                <Text color={t.color.muted}>cue </Text>
                {fit(ev.concept, inner - 7)}
              </Text>
            ) : null}
            {ev.error ? <Text color={t.color.error}>{fit(ev.error)}</Text> : null}
            {ev.hint ? <Text wrap="wrap">{fit(ev.hint.replace(/\s+/g, ' ').trim(), inner * 3)}</Text> : null}
            <Text color={t.color.muted}>
              {fit(`${ev.verdict || 'unreviewed'} · similarity is cosine similarity, not accuracy`)}
            </Text>
          </>
        ) : null}
        <Text color={t.color.muted}>{fit('↑/↓ select · u useful · i irrelevant · c clear · Esc/q close')}</Text>
      </Box>
    </Overlay>
  )
}

// ── apps ───────────────────────────────────────────────────────────────────────────────────────

const dropAmbient = (...ids: string[]) =>
  patchOverlayState({ ambient: $overlayState.get().ambient.filter(a => !ids.includes(a.appId)) })

export const recognitionCardApp = defineWidgetApp<{ at: number }>({
  help: 'recognition panel: compact card, top-right (toggles); click header → icon, body → detail',
  id: 'recognition',
  init() {
    dropAmbient('recognition-icon')

    return { at: Date.now() }
  },
  mode: 'ambient',
  reduce: (state, { ch, key }) => (key.escape || ch === 'q' || isCtrl(key, ch, 'c') ? null : state),
  render: ({ t }) => <Card t={t} />,
  width: CARD_W + 2,
  zone: 'top-right'
})

export const recognitionIconApp = defineWidgetApp<{ at: number }>({
  help: 'recognition panel: tiny brain icon, top-right (toggles); click → card',
  id: 'recognition-icon',
  init() {
    dropAmbient('recognition')

    return { at: Date.now() }
  },
  mode: 'ambient',
  reduce: (state, { ch, key }) => (key.escape || ch === 'q' || isCtrl(key, ch, 'c') ? null : state),
  render: ({ t }) => <Icon t={t} />,
  width: ICON_W + 2,
  zone: 'top-right'
})

const markSelected = (selected: number, verdict: Verdict) => {
  const feed = $recFeed.get()
  const ev = feed.snap.events[selected]

  if (!ev) {
    return
  }

  const events = feed.snap.events.map(e => (e.id === ev.id ? { ...e, verdict } : e)) // optimistic; the next poll shows the stored value
  $recFeed.set({ ...feed, snap: { ...feed.snap, events } })
  void writeFeedback(ev.id, verdict).then(() => refreshFeed())
}

export const recognitionDetailApp = defineWidgetApp<DetailState>({
  help: 'recognition detail: recent events, sources, hints, latency, coverage; u/i mark useful/irrelevant',
  id: 'recognition-detail',
  init: () => ({ selected: 0 }),
  mode: 'modal',
  reduce(state, { ch, key }) {
    if (key.escape || ch === 'q' || isCtrl(key, ch, 'c')) {
      return null
    }

    const last = Math.max(0, $recFeed.get().snap.events.length - 1)

    if (key.upArrow || ch === 'k') {
      return { selected: Math.max(0, state.selected - 1) }
    }

    if (key.downArrow || ch === 'j') {
      return { selected: Math.min(last, state.selected + 1) }
    }

    if (ch === 'u' || ch === 'i' || ch === 'c') {
      markSelected(state.selected, ch === 'u' ? 'useful' : ch === 'i' ? 'irrelevant' : '')
    }

    return state
  },
  render: ({ cols, rows, state, t }) => <Detail cols={cols} rows={rows} selected={state.selected} t={t} />,
  usage: 'usage: /recognition-detail'
})

// ── startup: restore the saved mode, follow the terminal width, remember user changes ─────────────

const enabled = () => process.env.HERMES_RECOGNITION_PANEL !== '0'
const termCols = () => process.stdout?.columns ?? 120

let userMode: PanelMode = 'compact'
let applying = false

const activeMode = (): PanelMode => {
  const ids = $overlayState.get().ambient.map(a => a.appId)

  return ids.includes('recognition') ? 'compact' : ids.includes('recognition-icon') ? 'icon' : 'off'
}

/** Make the screen match the user's mode, collapsing the card to the icon on narrow terminals (never saved). */
function applyMode(): void {
  const want: PanelMode = userMode === 'compact' && termCols() < NARROW_COLS ? 'icon' : userMode

  if (want === activeMode()) {
    return
  }

  applying = true

  try {
    if (want === 'compact') {
      launchWidget('recognition')
    } else if (want === 'icon') {
      launchWidget('recognition-icon')
    } else {
      dropAmbient('recognition', 'recognition-icon')
    }
  } finally {
    applying = false
  }
}

let started = false

export function startRecognitionPanel(): void {
  if (started || !enabled()) {
    return
  }

  started = true
  userMode = loadMode()

  // Wait for a session: the panel is per session, and an early render would only show "starting".
  const stop = $uiState.subscribe(ui => {
    if (!(ui.storedSid || ui.sid)) {
      return
    }

    stop()
    applyMode()
    $overlayState.subscribe(() => {
      if (applying) {
        return
      }

      const now = activeMode()

      // A user toggle (slash command / click) changes the mode; an automatic narrow-terminal swap does not.
      if (now !== 'off' || userMode !== 'off') {
        const narrowSwap = userMode === 'compact' && now === 'icon' && termCols() < NARROW_COLS

        if (now !== userMode && !narrowSwap) {
          userMode = now
          saveMode(userMode)
        }
      }
    })
    process.stdout?.on?.('resize', () => applyMode())
  })
}

startRecognitionPanel()

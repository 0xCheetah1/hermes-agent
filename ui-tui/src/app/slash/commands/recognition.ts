// The recognition panel (`sdk/apps/recognition.tsx`) is a floating pane mounted like the Petdex mascot — a
// `position="absolute"` overlay, not an ambient-rail widget app — so it gets its own two commands here instead of the
// auto-generated ones in `commands/debug.ts`. `/recognition-detail` stays a real (modal) widget app and is still
// auto-registered there.
import { toggleRecognitionCard, toggleRecognitionIcon } from '../../../sdk/apps/recognition.js'
import type { SlashCommand } from '../types.js'

export const recognitionCommands: SlashCommand[] = [
  {
    help: 'recognition panel: compact card floating top-right (toggles); click header → icon, body → detail',
    name: 'recognition',
    run: toggleRecognitionCard
  },
  {
    help: 'recognition panel: tiny brain icon floating top-right (toggles); click → card',
    name: 'recognition-icon',
    run: toggleRecognitionIcon
  }
]

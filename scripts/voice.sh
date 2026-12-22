#!/bin/bash
# Speak text in gagan's voice via the API. Needs MODAL_KEY and MODAL_SECRET in the environment.
#   scripts/voice.sh "Any text, apostrophes're fine." [out.wav]
#   pbpaste | scripts/voice.sh - [out.wav]        # text from the clipboard
set -euo pipefail
#   MODEL=1000 scripts/voice.sh "..."              # the run 2, step 1000 model
URL=https://gagancreates--gagan-voice-voice-tts.us-east.modal.run
[ "${MODEL:-}" = "1000" ] && URL=https://gagancreates--gagan-voice-voice-tts-1000.us-east.modal.run
text="$1"; [ "$text" = "-" ] && text="$(cat)"
out="${2:-me.wav}"
python3 -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "$text" |
  curl -sSL --fail-with-body -X POST "$URL" -H "Modal-Key: $MODAL_KEY" -H "Modal-Secret: $MODAL_SECRET" \
       -H "Content-Type: application/json" --data-binary @- -o "$out"
echo "saved $out"
afplay "$out"

# Guitar to notation

Play guitar into your browser and get sheet music back.

Press the red button, play, and press it again. The page works out the notes, tempo, swing, key and chords, then writes standard notation, guitar tab or both. You can play it back, correct any note, and save it as MusicXML (for MuseScore and similar apps) or MIDI.

- Everything runs in the browser. Audio is never uploaded.
- It works best with a fairly dry tone, through a USB amp or a microphone close to the amp.
- Tab is for standard tuning, 22 frets. It picks strings that are comfortable to reach, and you can move any note to another string.
- It will make mistakes, mostly in fast or loosely timed playing. Bends are written as slurs.

## Running it

It is a plain web page with no build step. Serve the folder with any web server, or turn on GitHub Pages for the main branch. Recording needs an https address or localhost.

## Credits

Built on Basic Pitch, TensorFlow.js, Verovio and Figtree. See [licences.txt](licences.txt).

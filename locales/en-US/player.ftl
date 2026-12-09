### The player: the bar along the bottom, now playing and the mini player.

# For screen readers, on the time beside the progress line ("0:36 / 1:27"), which a
# click switches to the time left ("-0:51 / 1:27") and back. { $time } is the time as shown.
player-time-show-left = { $time }. Show time remaining
player-time-show-length = { $time }. Show song length
# For screen readers, a song marked E: { $title } is its title.
player-song-explicit = { $title }, Explicit

# From the interface-wide catalog (#228).
player-full-screen = Full screen
player-exit-full-screen = Exit full screen
player-pip = Picture in picture
player-with-shortcut = { $action } ({ $key })
player-fit-video = Fit to screen
player-fill-video = Fill the screen
player-comments = Comments
player-related = Related
player-loading-related = Loading related…
player-no-related = Nothing related for this song
player-related-load-failed = Couldn't load related music
player-no-lyrics = No lyrics for this song
player-video-lyrics = Lyrics are timed to the song: switch to Song
player-loading-lyrics = Loading lyrics…
player-resume-autoscroll = Resume autoscroll
player-lyrics-unsynced = These lyrics aren't synced
player-sync-syllable = Syllable synced
player-sync-word = Word synced
player-sync-line = Line synced
player-sync-none = Not synced
player-lyrics-source = Lyrics source
player-only-lyrics-source = Lyrics source · only one found
player-lyrics-source-name = Lyrics source: { $name }
player-lyrics-original-retimed = Timed from the original
player-lyrics-from-unison = Lyrics from Unison
player-lyrics-submitted-by = submitted by { $name }
# Under the lyrics, who wrote the song.
player-lyrics-written-by = Written by { $name }
# { $names } is all but the last of them, between commas.
player-lyrics-written-by-several = Written by { $names } & { $last }
player-timing = Timing
player-lyrics-later = Lyrics later (+0.1 s)
player-lyrics-earlier = Lyrics earlier (−0.1 s)
player-timing-reset = This song's lyrics timing. Double-click to reset.
player-translation-language = Translation · { $language }
player-nothing-playing = Nothing playing
player-full-window = Full window
player-more = More
player-less = Less
player-volume-level = Volume { $percent }%
player-speed-pitch-details = { $name } · { $details }
player-pitch-semitones =
    { $count ->
        [one] { $pitch } semitone
       *[other] { $pitch } semitones
    }
player-reverb-amount = Reverb { $percent }%
player-playing-playlist = Playing from playlist
player-playing-album = Playing from album
player-playing-artist = Playing from artist
player-playing-podcast = Playing from podcast
player-shuffle-on = Shuffle on
player-shuffle-off = Shuffle off
player-repeat-off = Repeat off
player-repeat-all = Repeat all
player-repeat-one = Repeat this song
player-hide-queue = Hide queue
player-show-queue = Show queue
player-play-item = Play { $title }
player-pause-item = Pause { $title }
player-next-song = Next song
player-previous-song = Previous song
player-added-by = Added by { $name }
player-play-next = Play next
player-start-radio = Start radio
player-go-to-album = Go to album
player-go-to-artist = Go to artist
player-sleep-timer = Sleep timer
player-sleep-off = Off
player-sleep-minutes = { $minutes } min
player-sleep-song-end = End of song
player-record-lyrics = Record lyrics video
player-record-realtime = Real-time
player-record-fast = Fast render
player-record-export-thumbnail = Export thumbnail
player-record-open-folder = Open recordings folder
player-karaoke-mode = Karaoke mode
player-karaoke-off = Off
player-karaoke-dsp = Real-time DSP
player-karaoke-mdx = MDX-Net (AI)
player-karaoke-studio = Karaoke studio
player-karaoke-vocal-removal = Vocal removal
player-karaoke-mic = Live microphone
player-karaoke-mic-device = Input device
player-karaoke-output-device = Output device (Song + Mic)
player-karaoke-mic-default = System default
player-karaoke-mic-hint = Use headphones to prevent speaker feedback. Mic voice is also included in live recordings.
player-karaoke-effects = Vocal effects
player-karaoke-preset-clean = Clean
player-karaoke-preset-hall = Hall
player-karaoke-preset-studio = Studio
player-karaoke-preset-concert = Concert
player-karaoke-preset-warm = Warm
player-karaoke-mic-volume = Mic volume
player-karaoke-mic-echo = Echo
player-karaoke-mic-delay = Echo delay
player-karaoke-mic-reverb = Reverb
player-karaoke-mic-warmth = Tone / Warmth
player-karaoke-mic-gate = Noise gate
player-karaoke-timing = Timing sync (Bluetooth / Mic)
player-karaoke-audio-sync = Audio sync
player-karaoke-lyrics-sync = Lyrics sync
player-karaoke-sync-delay-song = Delay song
player-karaoke-sync-delay-mic = Delay mic
player-karaoke-sync-earlier = Earlier
player-karaoke-sync-later = Later
player-karaoke-mic-reset = Reset effects

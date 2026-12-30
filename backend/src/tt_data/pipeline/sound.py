"""The ball can be heard: when each bounce and hit sounds, if the recording allows it."""

import subprocess

import numpy as np

from .ingest import ffmpeg_exe

RATE, HOP, WINDOW = 32000, 64, 256
BAND = (6000, 14000)  # Hz, where a ball stands out from voices and steps
CLEAR = 2.0  # deviations over the background that the known bounces must reach on average
MOST = 4.0  # most that a sound counts in favour of something happening then


def record(path):
    """The sound of a video, or nothing if it has none."""
    command = [ffmpeg_exe(), "-loglevel", "error", "-i", str(path)]
    command += ["-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    done = subprocess.run(command, capture_output=True, check=False)
    return np.frombuffer(done.stdout, np.float32)


def onsets(wave):
    """How suddenly the high notes grow at each instant, as (times, deviations)."""
    count = (len(wave) - WINDOW) // HOP
    if count < 1000:
        return None
    notes = np.fft.rfftfreq(WINDOW, 1 / RATE)
    band = (notes >= BAND[0]) & (notes <= BAND[1])
    shape = np.hanning(WINDOW).astype(np.float32)
    back = int(0.012 * RATE / HOP)
    strength = np.zeros(count)
    views = np.lib.stride_tricks.sliding_window_view(wave, WINDOW)
    for start in range(0, count, 20000):
        first = max(0, start - back)
        block = views[first * HOP : min(count, start + 20000) * HOP : HOP] * shape
        loud = np.log(np.abs(np.fft.rfft(block, axis=1)[:, band]) ** 2 + 1e-6)
        rise = np.maximum(0, loud[back:] - loud[:-back]).mean(axis=1)
        strength[first + back : first + back + len(rise)] = rise
    middle = np.median(strength)
    spread = np.median(np.abs(strength - middle)) * 1.48
    if spread <= 0:
        return None
    return (np.arange(count) * HOP + WINDOW / 2) / RATE, (strength - middle) / spread


class Ear:
    """What was heard. ``peaks`` are the moments with a sharp noise."""

    def __init__(self, times, strength, bounces):
        """Learn from the bounces that were seen how late the sound is and how it stands out."""
        bounces = np.asarray(bounces, float)
        step = times[1] - times[0]
        delays = np.arange(-0.3, 0.4, step)
        mean = [np.interp(bounces + d, times, strength).mean() for d in delays]
        best = int(np.argmax(mean))
        self.useful = mean[best] >= CLEAR
        if not self.useful:
            return
        self.times = times - delays[best]
        # The loudest within 10 ms: the instant is not known better than that.
        around = np.lib.stride_tricks.sliding_window_view(np.pad(strength, 5, mode="edge"), 11)
        self.top = around.max(axis=1)
        self.edges = np.quantile(self.top[::7], [0.5, 0.7, 0.8, 0.9, 0.95, 0.98])
        usual = np.bincount(np.searchsorted(self.edges, self.top[::7]), minlength=7) + 1
        there = np.searchsorted(self.edges, np.interp(bounces, self.times, self.top))
        there = np.bincount(there, minlength=7) + 1
        odds = np.log(there / there.sum() / (usual / usual.sum()))
        self.odds = np.clip(np.maximum.accumulate(odds), -2, MOST)
        self.peaks = self.times[(strength == self.top) & (strength > self.edges[3])]

    def loud(self, times):
        """How much more likely it is that the ball touched something at each moment."""
        return self.odds[np.searchsorted(self.edges, np.interp(times, self.times, self.top))]


def listen(path, bounces):
    """The ear for a match, or None if its sound is of no use."""
    heard = onsets(record(path)) if len(bounces) >= 20 else None
    ear = Ear(*heard, bounces) if heard else None
    return ear if ear and ear.useful else None

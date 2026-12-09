"""Secret chat in the live window (audiolab/chat_gui.py): an offscreen window whose fake mic carries chat messages.

- New settings start in Far mode. A message encoded on lane 2 in the mic's sound shows a placeholder bubble ("Anna is
  sending…", a progress bar, the time left) while it comes in, then the message under the lane's local name; the
  readout chip says 'Receiving Anna'. A clean message carries no "dB to spare" line (only the tooltip); screen
  readers get the text as the bubble's name, and the newest bubble is the log's Tab stop.
- While Chat isn't shown, the Chat segment carries an unread badge ("1 unread"); showing Chat clears it.
- Send on lane 1: the fake speakers play exactly chat.encode()'s samples; while on air the button is a red
  'Stop · n s' and the chip says 'Sending'; the message turns 'Heard back · …' when the mic hears it; the finished
  clip's stream is released. A message the mic never hears turns 'Not heard back' with a 'Send again in Far' link that
  plays exactly chat.encode(..., mode="far"); Enter meanwhile says one message is on air at a time; Esc in the box
  (or Stop) stops it.
- The same text sent twice: the echo is credited to the newer one. A late echo turns 'Not heard back' into 'Heard
  back late'. Listen turned off mid-send: 'Sent', not 'Not heard back'.
- Text over chat.MAX_BYTES can't be sent: the counter and "n bytes too many" say so; near the limit it turns amber.
- A sample rate the speakers can't carry: 'Couldn't send: …' in the status bar, nothing in the log.
- Every lane count is decoded at once: a 4-lane message shows while set to 2 lanes ("Lane 3 of 4"); switching to 4
  lanes rebuilds nothing. "Name lanes…" ends the lane list; someone else on my lane is pointed out.
- An experiment run, or a busy Gain finder, stops a message on air and locks Send; Send works again after it.
- Reading back: a new message doesn't yank the log, a "1 new message" pill appears and goes back down. Up/Down move
  between bubbles, Ctrl+C copies one; Copy all and Clear (a message on air stays). A message on air survives the log
  trimming 200 messages.
- A receiver error shows at once (and again after "start it again"); a mic that stops sending sound clears
  "Receiving" within about a second; the receiver thread survives receivers swapped under a writer at full tilt.
- The settings come back in a new window (the folded header says "Not listening"); bad saved values fall back to the
  defaults.

Prints one JSON object; exit 0 = pass.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import dataclasses
import threading
import time
import traceback
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from audiolab import audio_io, chat, chat_gui, live_window, theme
from audiolab.experiments import BY_KEY

T_START = time.perf_counter()
failures: list[str] = []
facts: dict = {}
errors: list[str] = []                  # exceptions raised in Qt slots


def need(ok, what: str) -> None:
    if not ok:
        failures.append(what)


def _hook(t, e, tb) -> None:
    errors.append("".join(traceback.format_exception(t, e, tb)))
    print(errors[-1], file=sys.stderr)


sys.excepthook = _hook
QMessageBox.warning = QMessageBox.information = QMessageBox.critical = lambda *a, **k: QMessageBox.StandardButton.Ok


class Mic:
    """The fake mic: the harness' quiet room plus whatever `inject` queued, mixed in as the blocks go out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.queue: list[np.ndarray] = []
        self.pos = 0
        self.rng = np.random.default_rng(7)

    def inject(self, x: np.ndarray) -> None:
        with self.lock:
            self.queue.append(np.concatenate([np.asarray(x, np.float32), np.zeros(H.FS // 2, np.float32)]))

    def busy(self) -> bool:
        return bool(self.queue)

    def __call__(self, n0: int, n: int) -> np.ndarray:
        x = (0.001 * self.rng.standard_normal(n)).astype(np.float32)
        x += H.room(n0, n).astype(np.float32)
        at = 0
        with self.lock:
            while self.queue and at < n:
                cur = self.queue[0]
                take = min(n - at, len(cur) - self.pos)
                x[at:at + take] += cur[self.pos:self.pos + take]
                at += take
                self.pos += take
                if self.pos >= len(cur):
                    self.queue.pop(0)
                    self.pos = 0
        return x


MIC = Mic()


def open_window(path: Path, size=(1280, 800)):
    H.SIGNAL[0] = MIC
    H.patch()
    H.app()
    win = live_window.LiveWindow(path)
    win.resize(*size)
    win.show()
    H.app().processEvents()
    return win


def wait_for(cond, seconds: float, during=None) -> bool:
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        if cond():
            return True
        H.run_for(0.1, during)
    return bool(cond())


def others(g) -> list:
    return [e for e in g.entries if not e.mine]


def mine(g) -> list:
    return [e for e in g.entries if e.mine]


def unread_badge(win) -> str:
    return win.inspector._seg_buttons["chat"].accessibleDescription()


def send(g, text: str):
    """Type and send `text`; the new entry once it is on air (encoding runs off the GUI thread)."""
    before = mine(g)                    # held, so the log trimming old entries can't confuse the count

    def new() -> list:
        return [e for e in mine(g) if not any(e is b for b in before)]

    g.text.setText(text)
    g.send()
    wait_for(new, 5)
    return new()[-1] if new() else None


def played_since(n_streams: int) -> np.ndarray:
    outs = [s for s in H.STREAMS[n_streams:] if s.kind == "output"]
    return np.concatenate([b for b in outs[-1].played])[:, 0] if outs and outs[-1].played else np.zeros(0)


def fake_message(text: str, lanes=2, lane=2) -> chat.Message:
    return chat.Message(text=text, lanes=lanes, lane=lane, mode="fast", start_s=0.0, end_s=1.0, snr_db=30.0,
                        spare_db=33.3, freq_offset_hz=0.0)


path = H.TMP / "settings-chat.ini"
win = open_window(path)
g = win.chat_gui
H.run_for(1.0)
facts["segments"] = [b.text() for b in win.inspector._seg_buttons.values()]
need(facts["segments"] == ["Tools", "View", "Mic", "Chat"], "the inspector's segments are Tools, View, Mic, Chat")
need(g.listener.on and g.listener in win.engine.sinks, "the receivers listen to the live mic (an engine sink)")
need(not g.log_area.isVisible() or not g.entries, "the log starts empty")
need(g.mode == "far", "new settings start in Far mode")

# ---- receiving on lane 2, with the lane's local name; the placeholder; the unread badge ------------------------
win.inspector.show_page("tools")
g.rename_lane(2, "  Anna  ")
need(g.lane_combo.itemText(1) == "Lane 2 · Anna", "a lane's local name shows in the My lane list")
plan2 = chat.Plan(2)
x = chat.encode("hello from two", plan2, 2, H.FS, mode="fast", level_db=-30)
chips: set[str] = set()
seen_incoming: dict = {"heads": set(), "bar": 0, "notes": set()}


def watch_receiving(_t) -> None:
    chips.add(chat_gui.chip(win))
    for key, inc in g._incoming.items():
        seen_incoming["heads"].add(inc.head.text())
        if key is not None:
            seen_incoming["bar"] = max(seen_incoming["bar"], inc.bar.value())
            seen_incoming["notes"].add(inc.note.text())


MIC.inject(x)
got = wait_for(lambda: others(g), plan2.seconds("hello from two", "fast") + 6, during=watch_receiving)
e = others(g)[0] if others(g) else None
H.run_for(0.3)
facts["received"] = None if e is None else {"text": e.text, "lane": e.lane, "head": e.head.text(),
                                            "note_shown": e.note.isVisibleTo(e.bubble), "tip": e.note.toolTip(),
                                            "spare_db": e.spare_db, "name": e.bubble.accessibleName()}
facts["incoming_seen"] = {"heads": sorted(seen_incoming["heads"]), "bar": seen_incoming["bar"],
                          "notes": sorted(seen_incoming["notes"])[:4]}
facts["chips_while_receiving"] = sorted(c for c in chips if c)
need(got and e.text == "hello from two" and e.lane == 2, "a message on lane 2 in the mic's sound shows in the log")
need(e is not None and e.head.text().startswith("Anna · "), "it shows under the lane's local name and the time")
need("Anna is sending…" in seen_incoming["heads"] and seen_incoming["bar"] > 0
     and any("left" in n or "almost" in n for n in seen_incoming["notes"]),
     "while it comes in, a placeholder says 'Anna is sending…' with its progress and the time left")
need(not g._incoming and not g.incoming_box.isVisible(), "the placeholder goes once the message is in")
need(e is not None and not e.note.isVisibleTo(e.bubble) and "dB to spare" in e.note.toolTip(),
     "a clean message carries no 'dB to spare' line; the figure is in the tooltip")
need(e is not None and "hello from two" in e.bubble.accessibleName() and "Anna" in e.bubble.accessibleName()
     and e.bubble.focusPolicy() == Qt.FocusPolicy.StrongFocus,
     "a screen reader gets the sender and the text; the newest message is the log's Tab stop")
need(any("Receiving Anna" in c for c in chips), "the chip says 'Receiving Anna' while it comes in")
facts["unread_badge"] = unread_badge(win)
need(unread_badge(win) == "1 unread" and win.inspector._seg_buttons["chat"].text() == "Chat",
     "while another page shows, the Chat segment carries an unread badge")
win.inspector.show_page("chat")
need(unread_badge(win) == "" and g.unread == 0, "showing Chat clears the unread badge")
H.run_for(0.3)
need(g.log_area.isVisible() and not g.empty.isVisible(), "the log replaces the empty-state lines")

# ---- sending on lane 1: exactly encode()'s samples; Stop · n s; heard back; the stream released ------------------
g.lane_combo.setCurrentIndex(0)
g.level.setValue(-30)
g.mode_seg.set_index(0)
g._settings_changed()
text = "hi back"
expected = chat.encode(text, plan2, 1, H.FS, mode="fast", level_db=-30.0)
n_streams = len(H.STREAMS)
g.text.setText(text)
need(g.send_btn.isEnabled() and g.counter.text().find(f"{len(text)}/{chat.MAX_BYTES}") >= 0,
     "Send is ready and the counter counts bytes")
g.text.returnPressed.emit()                             # Enter sends
H.run_for(0.3)
MIC.inject(expected)                                    # the room carries it back to this PC's mic
sent = mine(g)[-1] if mine(g) else None
facts["while_sending"] = {"button": g.send_btn.text(), "enabled": g.send_btn.isEnabled(),
                          "kind": g.send_btn.objectName(), "chip": chat_gui.chip(win),
                          "note": sent.note.text() if sent else None, "text_cleared": g.text.text() == ""}
need(sent is not None and sent.state == "sending" and g.send_btn.text().startswith("Stop · ")
     and g.send_btn.isEnabled() and g.send_btn.objectName() == "danger",
     "while the message is on air the button is a red 'Stop · n s'")
need("Sending" in chat_gui.chip(win), "the chip says 'Sending' while on air")
need(g.text.text() == "", "the box empties once the message is on air")
heard = wait_for(lambda: sent is not None and sent.state == "heard", len(expected) / H.FS + 8)
played = played_since(n_streams)
outs = [s for s in H.STREAMS[n_streams:] if s.kind == "output"]
every = np.concatenate([b for b in outs[-1].played]) if outs and outs[-1].played else np.zeros((0, 2))
facts["played"] = {"streams": len(outs), "samples": len(played), "expected": len(expected)}
need(len(outs) == 1 and len(played) >= len(expected) and np.array_equal(played[:len(expected)], expected)
     and not np.any(played[len(expected):]) and np.array_equal(every[:, 0], every[:, -1]),
     "one stream played exactly chat.encode()'s samples, on every speaker channel")
facts["heard_back"] = sent.note.text() if sent else None
need(heard and "Heard back" in sent.note.text(), "my message turns 'Heard back' when the mic decodes it")
need(len(others(g)) == 1, "my own message heard back isn't listed again as someone else's")
wait_for(lambda: g.sending is None, 3)
need(g.send_btn.text() == "Send" and g.send_btn.objectName() == "primary", "Send is back once the message ends")
need(g.player._stream is None and len(g.player._data) == 0, "the finished message's stream and clip are released")

# ---- not heard back: the Send again in Far link; Enter while on air; Esc stops ---------------------------------
lost = send(g, "anyone?")
ok = lost is not None and wait_for(lambda: lost.state == "lost",
                                   chat.Plan(2).seconds("anyone?", "fast") + chat_gui.HEARD_BACK_S + 4)
facts["not_heard"] = {"note": lost.note.text() if lost else None,
                      "link": lost.action.text() if lost else None}
need(ok and "Not heard back" in lost.note.text(), "a message the mic never hears turns 'Not heard back'")
need(ok and lost.action.isVisibleTo(lost.bubble) and "Send again in Far" in lost.action.text(),
     "a Fast message not heard back offers 'Send again in Far'")
n_streams, n_mine = len(H.STREAMS), len(mine(g))
lost.action.linkActivated.emit("again")
wait_for(lambda: len(mine(g)) > n_mine, 5)
again = mine(g)[-1] if len(mine(g)) > n_mine else None
H.run_for(0.6)
far_x = chat.encode("anyone?", plan2, 1, H.FS, mode="far", level_db=-30.0)
played = played_since(n_streams)
need(again is not None and again.mode == "far" and len(played) > 0
     and np.array_equal(played, far_x[:len(played)]) and g.mode == "fast",
     "the link plays exactly chat.encode(..., mode='far'), and the Mode setting stays")
need(not lost.action.isVisibleTo(lost.bubble), "the link goes once used")
g.text.setText("second")
g.text.returnPressed.emit()
facts["enter_while_on_air"] = win.statusBar().currentMessage()
need(g.text.text() == "second" and win.statusBar().currentMessage().startswith("One message at a time"),
     "Enter while a message is on air keeps the text and says one message at a time")
g.text.setFocus()
QTest.keyClick(g.text, Qt.Key.Key_Escape)
H.run_for(0.2)
facts["esc"] = {"state": again.state if again else None, "playing": g.player.playing, "button": g.send_btn.text()}
need(again is not None and again.state == "stopped" and not g.player.playing and g.send_btn.text() == "Send"
     and g.send_btn.objectName() == "primary", "Esc in the message box stops the message on air")
g.text.setText("")

# ---- Stop: the button stops a message on air ---------------------------------------------------------------------
g.mode_seg.set_index(1)
g._settings_changed()
far = send(g, "stop me")
H.run_for(0.3)
g.send_btn.click()
H.run_for(0.2)
need(far is not None and far.state == "stopped" and not g.player.playing and g.send_btn.text() == "Send",
     "Stop on the button stops a Far message on air")
g.mode_seg.set_index(0)
g._settings_changed()
g.text.setText("space")
g.send_btn.setFocus()
paused = win.timeline.paused if win.timeline is not None else None
QTest.keyClick(g.send_btn, Qt.Key.Key_Space)
spaced = wait_for(lambda: g.sending is not None, 5)
need(spaced and (win.timeline is None or win.timeline.paused == paused),
     "Space on the focused Send button sends (it doesn't pause the picture)")
g.stop_send()
g.text.setText("")

# ---- the same text twice: the echo goes to the newer one -----------------------------------------------------------
first = send(g, "hi")
wait_for(lambda: g.sending is None, 4)
second = send(g, "hi")
MIC.inject(chat.encode("hi", plan2, 1, H.FS, mode="fast", level_db=-30.0))
wait_for(lambda: first is not None and second is not None and first.state in ("heard", "lost")
         and second.state in ("heard", "lost"), plan2.seconds("hi", "fast") + chat_gui.HEARD_BACK_S + 6)
facts["same_text_twice"] = [first.state if first else None, second.state if second else None]
need(facts["same_text_twice"] == ["lost", "heard"], "the same text sent twice: the echo is credited to the newer one")

# ---- a late echo turns 'Not heard back' into 'Heard back late' ----------------------------------------------------
late = send(g, "late echo")
ok = late is not None and wait_for(lambda: late.state == "lost",
                                   plan2.seconds("late echo", "fast") + chat_gui.HEARD_BACK_S + 4)
MIC.inject(chat.encode("late echo", plan2, 1, H.FS, mode="fast", level_db=-30.0))
ok = ok and wait_for(lambda: late.state == "heard", plan2.seconds("late echo", "fast") + 5)
facts["late_echo"] = late.note.text() if late else None
need(ok and "Heard back late" in late.note.text() and not any(o.text == "late echo" for o in others(g)),
     "a late echo of my message turns it 'Heard back late' (not someone else's message)")

# ---- Listen off mid-send: Sent, not Not heard back -------------------------------------------------------------------
off = send(g, "check off")
g.listen.setChecked(False)
wait_for(lambda: off is not None and off.state != "sending", plan2.seconds("check off", "fast") + 3)
H.run_for(chat_gui.HEARD_BACK_S + 0.5)
facts["listen_off_mid_send"] = off.state if off else None
need(off is not None and off.state == "sent", "Listen turned off mid-send: 'Sent', not 'Not heard back'")
need(g.problem.isVisible() and "Not listening" in g.problem.text(), "Listen off: the page says it isn't listening")
g.listen.setChecked(True)
need(not g.problem.isVisible(), "Listen on again: the note goes")

# ---- the byte limit -----------------------------------------------------------------------------------------
n_entries = len(g.entries)
g.text.setText("é" * 40)                                # 80 UTF-8 bytes
facts["over_limit"] = {"counter": g.counter.text(), "airtime": g.airtime.text(), "enabled": g.send_btn.isEnabled()}
need(not g.send_btn.isEnabled() and "80/64" in g.counter.text() and theme.WARN in g.counter.text()
     and "16 bytes too many" in g.airtime.text(), "over 64 bytes: Send is blocked and it says 16 bytes too many")
g.send()
g.text.returnPressed.emit()
H.run_for(0.3)
need(len(g.entries) == n_entries and g.preparing is None, "over-limit text isn't sent (button or Enter)")
g.text.setText("a" * 60)
need(g.send_btn.isEnabled() and theme.WARN in g.counter.text(), "near the limit the counter turns amber")
g.text.setText("")
need(not g.send_btn.isEnabled(), "nothing to send: Send is off")

# ---- an output rate that can't carry 18-20 kHz: Couldn't send ------------------------------------------------
real_out = audio_io.output_device
audio_io.output_device = lambda: (999, "Slow speakers (checks)", 16000, 2)
g.text.setText("too slow")
g.send()
audio_io.output_device = real_out
facts["couldnt_send"] = win.statusBar().currentMessage()
need(win.statusBar().currentMessage().startswith("Couldn't send: ") and len(g.entries) == n_entries
     and g.sending is None, "a send that fails says 'Couldn't send: …' and adds nothing to the log")
g.text.setText("")

# ---- every lane count at once; Name lanes…; someone else on my lane --------------------------------------------------
gen = g.listener.gen
n_others = len(others(g))
plan4 = chat.Plan(4)
MIC.inject(chat.encode("four lanes", plan4, 3, H.FS, mode="fast", level_db=-30))
wait_for(lambda: len(others(g)) > n_others, plan4.seconds("four lanes", "fast") + 6)
four = others(g)[-1] if len(others(g)) > n_others else None
facts["other_lane_count"] = None if four is None else {"text": four.text, "lanes": four.lanes, "head": four.head.text()}
need(four is not None and four.text == "four lanes" and four.lanes == 4 and four.head.text().startswith("Lane 3 of 4 · "),
     "set to 2 lanes, a 4-lane message still shows, as 'Lane 3 of 4'")
need(not g.problem.isVisible(), "a message on another lane count is no lane clash")
g.lanes_seg.group.button(chat.LANE_COUNTS.index(4)).click()
names = [g.lane_combo.itemText(i) for i in range(g.lane_combo.count())]
facts["lane_list"] = names
need(g.lanes == 4 and g.listener.gen == gen and names[:4] == ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]
     and names[-1] == "Name lanes…", "4 lanes: nothing is rebuilt; the list ends with 'Name lanes…'")
need(four is not None and four.head.text().startswith("Lane 3 · "), "after the switch it reads 'Lane 3'")
menus = []
g._lane_menu = lambda at: menus.append(at)
g.lane_combo.setCurrentIndex(2)
g.lane_combo.setCurrentIndex(g.lane_combo.count() - 1)
H.run_for(0.1)
need(g.lane == 3 and g.lane_combo.currentIndex() == 2 and menus, "'Name lanes…' offers the names, keeping my lane")
QTest.keyClick(g.lane_combo, Qt.Key.Key_Down)
QTest.keyClick(g.lane_combo, Qt.Key.Key_Down)
need(g.lane == 4 and len(menus) == 1, "the arrow keys stop at the last lane")
g.lane_combo.setCurrentIndex(2)
del g._lane_menu
n_others = len(others(g))
MIC.inject(chat.encode("mine too", plan4, 3, H.FS, mode="fast", level_db=-30))
wait_for(lambda: len(others(g)) > n_others, plan4.seconds("mine too", "fast") + 6)
facts["clash"] = g.problem.text()
need(g.problem.isVisible() and "Someone else is sending on your lane" in g.problem.text(),
     "a message from someone else on my lane says so")
g.lane_combo.setCurrentIndex(1)
need(not g.problem.isVisible(), "another lane: the clash note goes")
g.lane_combo.setCurrentIndex(2)
need(not g.problem.isVisible(), "back on that lane: the note, answered, stays gone")
g.lanes_seg.group.button(0).click()
g.lane_combo.setCurrentIndex(0)

# ---- a message still being made when the tools are turned off: dropped, its text back in the box ---------------
n_entries = len(g.entries)
g.text.setText("never mind")
g.send()
facts["preparing_button"] = g.send_btn.text()
stopped = win.stop_manual_tools()
H.run_for(0.5)
facts["stopped_while_preparing"] = {"stopped": stopped, "text": g.text.text(), "entries": len(g.entries) - n_entries}
need(facts["preparing_button"] == "Stop" and stopped == ["the chat message"] and g.text.text() == "never mind"
     and len(g.entries) == n_entries and not g.player.playing,
     "a message still being made is dropped by Stop, its text back in the box")
g.text.setText("")

# ---- an experiment stops a message on air and locks Send; so does a busy Gain finder --------------------------
on_air = send(g, "during a run")
H.run_for(0.2)
exp = BY_KEY["pitch"]
win._show_experiment(dataclasses.replace(exp, protocol=dataclasses.replace(
    exp.protocol, baseline_s=1.0, on_s=1.0, off_s=1.0, rounds=1)))
win.toggle_run()
H.run_for(0.4)
g.text.setText("wait")
facts["run"] = {"running": win.run is not None and win.run.running, "state": on_air.state,
                "send_enabled": g.send_btn.isEnabled(), "status": win.statusBar().currentMessage(),
                "tip": g.send_btn.toolTip()}
need(on_air.state == "stopped" and not g.player.playing and "the chat message" in win.statusBar().currentMessage(),
     "starting an experiment stops the message on air and says so")
need(win.run is not None and win.run.running and not g.send_btn.isEnabled(), "Send is locked while it runs")
if win.run is not None:
    win.run.stop()
wait_for(lambda: win.run is None, 20)
need(g.send_btn.isEnabled(), "Send works again after the run")
real_gain = getattr(win, "gain_window", None)
win.gain_window = SimpleNamespace(busy=False, step="min")
chat_gui.refresh_send_state(win)
facts["gain_lock"] = {"enabled": g.send_btn.isEnabled(), "tip": g.send_btn.toolTip()}
need(not g.send_btn.isEnabled() and "Gain finder" in g.send_btn.toolTip(), "a Gain finder run locks Send")
win.gain_window.step = "result"
chat_gui.refresh_send_state(win)
need(g.send_btn.isEnabled(), "Send works again once the Gain finder is done")
win.gain_window = real_gain
g.text.setText("")

# ---- reading back: no yank, the new-messages pill; keyboard; Copy all; Clear ---------------------------------------
for i in range(15):
    g._add_other(fake_message(f"filler {i}"))
H.run_for(0.3)
bar = g.log_area.verticalScrollBar()
bar.setValue(0)
H.run_for(0.1)
g._add_other(fake_message("while reading"))
H.run_for(0.3)
facts["reading_back"] = {"value": bar.value(), "max": bar.maximum(), "pill": g.new_btn.text(),
                         "pill_shown": g.new_btn.isVisible()}
need(bar.maximum() > 0 and bar.value() == 0 and g.new_btn.isVisible() and g.new_btn.text() == "1 new message",
     "a new message doesn't yank the log back down; a '1 new message' pill shows")
g.new_btn.click()
H.run_for(0.2)
need(bar.value() == bar.maximum() and not g.new_btn.isVisible(), "the pill goes back down to the newest")
newest = g.entries[-1].bubble
newest.setFocus()
QTest.keyClick(newest, Qt.Key.Key_Up)
prev = g.entries[-2].bubble
need(win.focusWidget() is prev and prev.focusPolicy() == Qt.FocusPolicy.StrongFocus    # (offscreen: never active)
     and newest.focusPolicy() == Qt.FocusPolicy.ClickFocus, "Up moves to the message before (one Tab stop)")
QTest.keyClick(prev, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
need(QGuiApplication.clipboard().text() == g.entries[-2].text, "Ctrl+C on a message copies its text")
g.copy_all()
lines = QGuiApplication.clipboard().text().splitlines()
need(len(lines) == len(g.entries) and lines[-1].endswith("Anna: while reading")
     and any(": hi back" in ln and " Me: " in ln for ln in lines), "Copy all copies the log, a line a message")
g.mode_seg.set_index(1)
g._settings_changed()
on_air = send(g, "x")
for i in range(chat_gui.LOG_MAX + 5):
    g._add_other(fake_message(f"busy room {i}"))
try:
    stop_ok = on_air in g.entries and g.stop_send()
except RuntimeError as ex:
    stop_ok = False
    facts["evict_error"] = str(ex)
need(stop_ok and len(g.entries) <= chat_gui.LOG_MAX + 1 and on_air.state == "stopped",
     "a message on air survives the log trimming and Stop still works")
g.mode_seg.set_index(0)
g._settings_changed()
on_air = send(g, "stay")
g.clear_log()
H.run_for(0.2)
need(g.entries == [on_air], "Clear empties the log but keeps the message on air")
wait_for(lambda: on_air.state != "sending", 4)
wait_for(lambda: on_air.state == "lost", chat_gui.HEARD_BACK_S + 2)
g.clear_log()
H.run_for(0.2)
need(not g.entries and g.empty.isVisible() and not g.log_area.isVisible(), "Clear on a quiet log shows the empty state")

# ---- a receiver error shows at once, and again after "start it again" -------------------------------------------
real_feed = chat.Receiver.feed


def boom(self, block):
    raise RuntimeError("boom")


chat.Receiver.feed = boom
shown = wait_for(lambda: g.problem.isVisible() and "boom" in g.problem.text(), 1.0)
g.problem.linkActivated.emit("restart")
again_shown = (not g.problem.isVisible() or "boom" not in g.problem.text()) and \
    wait_for(lambda: g.problem.isVisible() and "boom" in g.problem.text(), 1.0)
chat.Receiver.feed = real_feed
g.problem.linkActivated.emit("restart")
H.run_for(0.6)
facts["receiver_error"] = {"shown": shown, "again": again_shown, "after": g.problem.text()}
need(shown and again_shown, "a receiver error shows within a second, and again after 'start it again'")
need(not g.problem.isVisible() and g.listener.on, "'start it again' with a working receiver clears it")

# ---- the receiver thread survives receivers swapped under a writer at full tilt ---------------------------------


class FakeRx:
    plan = chat.Plan(2)

    def feed(self, x):
        return []

    def progress(self):
        return {}


lis = chat_gui.Listener()
lis.set_receivers([FakeRx()])
stop_writer = threading.Event()


def writer() -> None:
    block = np.zeros(480, np.float32)
    while not stop_writer.is_set():
        lis.write(block)


switch = sys.getswitchinterval()
sys.setswitchinterval(1e-6)
w = threading.Thread(target=writer, daemon=True)
w.start()
t0 = time.perf_counter()
swaps = 0
while time.perf_counter() - t0 < 1.5 and lis._thread.is_alive():
    lis.set_receivers([FakeRx()])
    swaps += 1
stop_writer.set()
w.join(1.0)
sys.setswitchinterval(switch)
facts["listener_race"] = {"swaps": swaps, "alive": lis._thread.is_alive(), "error": lis.error}
need(lis._thread.is_alive() and not lis.error, "the receiver thread survives receivers swapped under a writer")
lis.close()

# ---- a mic that stops sending sound: Receiving clears ----------------------------------------------------------------
x = chat.encode("a long one", plan2, 2, H.FS, mode="far", level_db=-30)
MIC.inject(x)
receiving = wait_for(lambda: "Receiving" in chat_gui.chip(win), len(x) / H.FS + 4)
win.input._stop.set()                                   # the fake mic stops delivering, as an unplugged one does
cleared = wait_for(lambda: "Receiving" not in chat_gui.chip(win) and not g._incoming, 3)
facts["mic_stall"] = {"was_receiving": receiving, "cleared": cleared}
need(receiving and cleared, "a mic that stops sending sound clears 'Receiving' and the placeholder")
with MIC.lock:
    MIC.queue.clear()
    MIC.pos = 0

# ---- settings persist across a new window ----------------------------------------------------------------------
g.lanes_seg.group.button(chat.LANE_COUNTS.index(4)).click()
g.lane_combo.setCurrentIndex(2)
g.mode_seg.set_index(1)
g._settings_changed()
g.level.setValue(-40)
g.listen.setChecked(False)
need(not g.listener.on, "Listen off: nothing is decoded")
g.rename_lane(3, "Ben")
g.settings_box.set_expanded(False)
win.close()
H.run_for(0.3)
win = open_window(path)
g = win.chat_gui
H.run_for(0.5)
facts["restored"] = {"lanes": g.lanes, "lane": g.lane, "mode": g.mode, "level": g.level.value(),
                     "listen": g.listen.isChecked(), "names": g.names, "open": g.settings_box.button.isChecked(),
                     "summary": g.settings_box.button.text()}
need((g.lanes, g.lane, g.mode, g.level.value(), g.listen.isChecked()) == (4, 3, "far", -40, False),
     "lanes, lane, mode, level and Listen come back in a new window")
need(g.names == {"2/2": "Anna", "4/3": "Ben"} and g.lane_combo.itemText(2) == "Lane 3 · Ben",
     "lane names come back")
need(not g.listener.on, "Listen stays off after a restart")
need(not g.settings_box.button.isChecked() and "Lane 3 of 4 · Far · Not listening" in g.settings_box.button.text(),
     "folded settings say what is set, and that it isn't listening")
win.close()
H.run_for(0.3)

# ---- bad saved values fall back to the defaults ------------------------------------------------------------------
bad = H.TMP / "settings-chat-bad.ini"
s = QSettings(str(bad), QSettings.Format.IniFormat)
for key, value in (("chat/lanes", "7"), ("chat/lane", "nine"), ("chat/mode", "warp"), ("chat/level_db", "nan"),
                   ("chat/listen", "maybe"), ("chat/names", '{"2/9": "x", "3/1": "y", "2/1": 5, "bad": "z"'),
                   ("chat/settings_open", "sideways")):
    s.setValue(key, value)
s.sync()
n_err = len(errors)
win = open_window(bad)
g = win.chat_gui
H.run_for(0.5)
facts["bad_restored"] = {"lanes": g.lanes, "lane": g.lane, "mode": g.mode, "level": g.level.value(),
                         "listen": g.listen.isChecked(), "names": g.names}
need(not errors[n_err:] and (g.lanes, g.lane, g.mode, g.level.value(), g.listen.isChecked(), g.names)
     == (2, 1, "far", -30, True, {}), "bad saved values fall back to the defaults")
win.close()
H.run_for(0.2)
s = QSettings(str(bad), QSettings.Format.IniFormat)
s.setValue("chat/level_db", 5)
s.setValue("chat/names", '{"2/1": "  Me   too ", "2/2": "", "8/8": "' + "n" * 40 + '"}')
s.sync()
win = open_window(bad)
g = win.chat_gui
facts["clamped"] = {"level": g.level.value(), "names": g.names}
need(g.level.value() == -10 and g.names == {"2/1": "Me too", "8/8": "n" * chat_gui.NAME_MAX},
     "a saved level out of range is clamped; names are tidied")
win.close()
H.run_for(0.2)

facts["slot_errors"] = [e.strip().splitlines()[-1] for e in errors]
need(not errors, "no errors in Qt slots")
facts["seconds"] = round(time.perf_counter() - T_START, 1)
H.report("chat_gui", not failures, failures=failures, **facts)

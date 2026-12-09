---
name: Audio Lab
description: A dark desktop sound lab where the live spectrogram is the instrument and one right-hand inspector is the control surface.
colors:
  bg: "#1b1d22"
  panel: "#23262d"
  field: "#16181c"
  border: "#363a44"
  text: "#e7e8ea"
  muted: "#9aa1ab"
  disabled: "#6b717a"
  toolbar-bg: "#1f2228"
  hover: "#2c3038"
  checked: "#38414f"
  button: "#2c3038"
  button-border: "#3c414c"
  button-hover: "#353a44"
  pressed: "#262a31"
  indicator-border: "#6b717a"
  field-border: "#6b717a"
  white: "#ffffff"
  accent: "#4fa3ff"
  primary: "#2f6fd6"
  primary-border: "#3d7fe6"
  primary-hover: "#2a64c2"
  primary-pressed: "#2458ad"
  select-bg: "#2c3646"
  select-border: "#3c5a86"
  good: "#3ecf8e"
  warn: "#f5b942"
  bad: "#ff5c5c"
  danger: "#a33a3a"
  danger-border: "#bb4a4a"
  danger-hover: "#933434"
  danger-pressed: "#842f2f"
  banner-bg: "#3a2a12"
  banner-border: "#6b4d1a"
  plot-bg: "#111317"
  plate-bg: "rgba(17, 19, 23, 0.90)"
  curve: "#7cc4ff"
typography:
  display:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "28pt"
    fontWeight: 600
    fontFeature: "\"tnum\" 1"
  display-compact:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "18pt"
    fontWeight: 600
    fontFeature: "\"tnum\" 1"
  title:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "12pt"
    fontWeight: 600
  body:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "10pt"
    fontWeight: 400
  body-strong:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "10pt"
    fontWeight: 600
  label:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "9pt"
    fontWeight: 600
  small:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "9pt"
    fontWeight: 400
  caption:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "9pt"
    fontWeight: 400
rounded:
  track: "2px"
  item: "4px"
  control: "6px"
  surface: "8px"
spacing:
  tight: "4px"
  gap: "6px"
  field-gap: "8px"
  row-gap: "10px"
  page-margin: "16px"
components:
  button:
    backgroundColor: "{colors.button}"
    textColor: "{colors.text}"
    typography: "{typography.body}"
    rounded: "{rounded.control}"
    padding: "5px 12px"
  button-hover:
    backgroundColor: "{colors.button-hover}"
  button-pressed:
    backgroundColor: "{colors.pressed}"
  button-disabled:
    textColor: "{colors.disabled}"
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.white}"
    typography: "{typography.body-strong}"
    rounded: "{rounded.control}"
    height: "38px"
    width: "100%"
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
  button-primary-pressed:
    backgroundColor: "{colors.primary-pressed}"
  button-danger:
    backgroundColor: "{colors.danger}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    height: "38px"
    width: "100%"
  button-danger-hover:
    backgroundColor: "{colors.danger-hover}"
  button-danger-pressed:
    backgroundColor: "{colors.danger-pressed}"
  segment:
    backgroundColor: "{colors.button}"
    textColor: "{colors.text}"
    padding: "5px 10px"
  segment-checked:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.white}"
  segment-checked-disabled:
    backgroundColor: "{colors.select-bg}"
    textColor: "{colors.muted}"
  segbar:
    backgroundColor: "{colors.field}"
    rounded: "{rounded.surface}"
    height: "36px"
    padding: "3px"
  pill:
    textColor: "{colors.muted}"
    rounded: "{rounded.control}"
    padding: "4px 8px"
  pill-checked:
    backgroundColor: "{colors.select-bg}"
    textColor: "{colors.accent}"
  navrow:
    textColor: "{colors.text}"
    typography: "{typography.body}"
    rounded: "{rounded.control}"
    height: "38px"
    padding: "0 8px"
  navrow-hover:
    backgroundColor: "{colors.hover}"
  input:
    backgroundColor: "{colors.field}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "3px 6px"
    height: "20px"
  inspector:
    backgroundColor: "{colors.panel}"
    width: "340px"
    padding: "8px 16px 16px"
  card:
    backgroundColor: "{colors.panel}"
    rounded: "{rounded.surface}"
    padding: "10px 12px 12px"
  plate:
    backgroundColor: "{colors.plate-bg}"
    textColor: "{colors.text}"
    typography: "{typography.display}"
    rounded: "{rounded.surface}"
    padding: "10px 16px 12px"
  banner:
    backgroundColor: "{colors.banner-bg}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "6px 8px 6px 12px"
  toolbar:
    backgroundColor: "{colors.toolbar-bg}"
    padding: "4px 6px"
  toolbar-button-checked:
    backgroundColor: "{colors.checked}"
    rounded: "{rounded.control}"
    padding: "5px 8px"
  statusbar:
    backgroundColor: "{colors.toolbar-bg}"
    textColor: "{colors.muted}"
  tab:
    textColor: "{colors.muted}"
    padding: "7px 12px"
  tab-selected:
    textColor: "{colors.text}"
  menu:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.text}"
    padding: "4px"
  menu-item-selected:
    backgroundColor: "{colors.select-bg}"
    rounded: "{rounded.item}"
    padding: "6px 28px 6px 10px"
  tooltip:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.text}"
    padding: "4px 6px"
---

# Design System: Audio Lab

## Overview

**Creative North Star: "The Instrument and its Inspector"**

Audio Lab is a dark, quiet workbench built around one bright thing: the spectrogram. The picture takes the left of the window and holds nearly all the colour on screen; everything else is a stack of near-black greys separated by one-pixel hairlines. A single right-hand inspector, 340 px wide, is the only control surface. It shows the Tools, View, Mic and Chat pages under a segmented header and turns into whatever tool you open, with a breadcrumb back. The picture and its readouts set the hierarchy; the chrome never competes with them.

The world is Qt's Fusion style restyled by one application stylesheet: Segoe UI at 10 pt, gently rounded controls (6 px), 8 px surfaces, painted line icons on a 20 px grid, and one blue for everything interactive. Density is that of a desktop instrument: compact rows (38 px navigation rows, 10 px row gaps), labels on the left, controls on the right, detail in tooltips and small info icons rather than on the page. The spectrogram itself follows Friture: the same modified CMRmap colours, the same "PSD (dB)" units, and a white hover box with black text.

The look is fixed by the product: "restructure, keep the look". New surfaces extend this world; they do not reinterpret it.

**Key Characteristics:**
- Picture first: the spectrogram, colour bar and spectrum fill the window; chrome is grey and small.
- One inspector on the right, segmented header plus breadcrumb pages, never a second control area.
- Tonal layering and hairlines instead of shadows.
- One blue for action, selection and focus; green, amber and red only for state.
- Painted vector glyphs, one stroke weight, round caps.
- One-line labels; explanation lives in tooltips and info tips.

## Colors

A cool near-black grey ladder with one blue, three state colours and Friture's spectrogram palette carrying all the saturation.

### Primary
- **Signal Blue** (#4fa3ff, `accent`): focus borders, the selected tab's 2 px underline, checked checkboxes, the slider fill, the checked segment pill's text, a running tool's dot and value in its navigation row, and readout chips for a playing tone or spoof.
- **Action Blue** (#2f6fd6, `primary`): the fill of the page's main action (full-width primary button), checked segmented buttons, the unread count on a header pill and text selection, always with `white` text (4.81:1; ink would be 3.92:1). Its edge is `primary-border` (#3d7fe6). Hover and press go a step darker, so the white text gains contrast: `primary-hover` (#2a64c2, 5.68:1) and `primary-pressed` (#2458ad, 6.83:1).
- **Selection Slate** (#2c3646, `select-bg`, edged with `select-border` #3c5a86): the checked pill in the inspector header, the highlighted menu item and the selected row in combo lists. A muted blue, so selection reads without shouting.

### Secondary
- **Steady Green** (#3ecf8e, `good`): healthy level on the meter, "Monitoring" and running-experiment chips, the gain finder's verdict, map spots.
- **Caution Amber** (#f5b942, `warn`): the meter's 85% zone, the Paused chip, CPU busy, the spectrum's hold curve, readout warnings.
- **Signal Red** (#ff5c5c, `bad`): the Record glyph, the REC chip, CLIP on the meter and the strongest-peak marker on the spectrum.
- **Stop Red** (#a33a3a, `danger`, edged `danger-border` #bb4a4a): the fill a primary button switches to while its tool runs (Stop), with ink text (5.31:1). Hover and press go darker: `danger-hover` (#933434, 6.16:1) and `danger-pressed` (#842f2f, 7.05:1).
- **Warning Umber** (#3a2a12, `banner-bg`, edged `banner-border` #6b4d1a): the background of the one-line banner over the picture (silent mic, an experiment changing the view).

### Tertiary
- **Spectrum Ice** (#7cc4ff, `curve`): the spectrum curve and its translucent fill; also the lanes of named sounds (`theme.SOUND_LANES`): ice at 150/255 for the likeliest, fainter ice (90/255) for the second, neutral grey (#9aa1ab at 110/255) for the third. Never green, amber or red, which mean state.
- **Friture CMRmap**: the spectrogram's colours for Absolute, Tones and Unusual, a cubic spline from black through purple, red and yellow to white (`theme.CMRMAP_POINTS`). Changes uses a diverging map: light blue through dark grey (quieter) to red and peach (louder). Inferno and Viridis are the alternative palettes. These are engine-fixed, not tokens.

### Neutral
- **Plot Black** (#111317, `plot-bg`): behind every graph. The darkest surface, so the picture's black end reads as silence.
- **Field Black** (#16181c, `field`): inputs, spin boxes, combo boxes, the segment bar's well, the level meter's trough, checkbox boxes.
- **Ground** (#1b1d22, `bg`): the window and dialogs.
- **Toolbar Grey** (#1f2228, `toolbar-bg`): the toolbar and status bar strips.
- **Panel Grey** (#23262d, `panel`): the inspector, cards, menus, tooltips.
- **Control Grey** (#2c3038, `button` and `hover`): default buttons and every hover wash; `button-hover` (#353a44) for button hover, `pressed` (#262a31) for press, `checked` (#38414f) for checked toolbar buttons.
- **Hairline** (#363a44, `border`): every 1 px edge and divider, scrollbar handles, the edges of lists, trees and tables. `button-border` (#3c414c) edges buttons.
- **Field Edge** (#6b717a, `field-border` and `indicator-border`): the edge of text fields, spin boxes and combo boxes, unticked checkboxes and the slider's unfilled groove: 3.08:1 on panel grey, 3.43:1 on the ground, 3.61:1 on field black, so an empty field or unticked box is findable (WCAG 1.4.11). It is the same grey as disabled ink, but on an edge, never on text.
- **Ink** (#e7e8ea, `text`): body text and icons. `white` for text on Action Blue, the focus ring on blue and red fills, the collapsible header's hover text and highlighted text.
- **Muted Ink** (#9aa1ab, `muted`): secondary text, axis text and plot captions, section labels, the status bar, unselected tabs and pills, chevrons and info icons.
- **Disabled Ink** (#6b717a, `disabled`): disabled text, arrows and checkbox fills.
- **Readout Glass** (`plate-bg`, plot black at 90%): the translucent plate holding the tone readout over the picture, and the backing of anything else laid over it (sound-lane labels, the dimming outside a recording's selection uses plot black at 45%). At 90% even the worst case, a white picture under it, keeps the chips readable: Signal Red 4.69:1, Muted Ink 5.45:1, Signal Blue 5.42:1, Ink 11.58:1.

### Named Rules
**The Picture Owns Colour Rule.** Saturated colour belongs to the spectrogram, colour bar and spectrum. The chrome around them is the grey ladder plus blue for interaction and the state colours for state; nothing else.

**The One Blue Rule.** Blue means "you can act here" or "this is chosen": focus, selection, checked, primary action, a running tool. It is never decoration, and no second accent hue exists.

**The Red Is Live Rule.** Red marks recording, clipping, the strongest peak and the Stop state of a running tool. It never decorates and never marks an ordinary error label.

## Typography

**Display Font:** Segoe UI (with the system sans-serif)
**Body Font:** Segoe UI, 10 pt, set application-wide
**Label/Mono Font:** none; labels are Segoe UI too

**Character:** One Windows-native family at a small set of sizes and two weights (400 and 600). Hierarchy comes from size and weight steps and from muted versus full ink, not from a second face.

### Hierarchy
- **Display** (600, 28 pt, tabular figures): the strongest tone in the live readout plate ("120 Hz").
- **Display compact** (600, 18 pt, tabular figures): the same readout in the recording window, where the plate lies over the recording.
- **Title** (600, 12 pt): window and page titles (Gain finder, Room monitor sections, a recording's file name, an experiment's question).
- **Body** (400, 10 pt): every control, row and paragraph. Bold body (600) for primary buttons, breadcrumb titles and collapsible section headers.
- **Label** (600, 9 pt, muted, written as is): group labels inside a page (Marks, Gain, Calibrate, Spots).
- **Small** (400, 9 pt): the value in a navigation row (one point below body), axis titles, the hover box.
- **Caption** (400, 9 pt, muted): plot captions above the graphs ("SPECTROGRAM · last 10 s · colour = …", "LEVEL"), colour-bar titles, sound-lane labels and the level meter's reading (tabular figures). Nothing in the app is smaller than 9 pt.

### Named Rules
**The Steady Number Rule.** Numbers that update live (the readout's tone, its detail line, the level meter's reading) use tabular figures so the line never jitters.

**The As-Written Rule.** Labels, section names and buttons are sentence case as written. Uppercase appears only in the plot name inside a plot caption, following Friture, and in the CLIP and REC flags.

## Layout

The window is one row with no outer margin. On the left, the picture area takes all remaining width (margins 6, 8, 8, 4 px; 6 px between banner, picture and spectrum). On the right, the inspector: preferred 340 px, minimum 320 px, separated by a 1 px hairline on its left edge. A toolbar runs across the top (padding 4 by 6 px, 2 px between items, 20 px icons with text beside them) and a status bar along the bottom. The live window opens at 1440 × 880 and must fit 1280 × 720. The recording window uses a splitter with the same 340 px inspector; the gain finder and room map windows reuse the inspector column as a fixed right column.

Inside the picture, the spectrogram is widest, then the colour bar and the spectrum panel. The tone readout plate sits over the spectrogram's top-left corner; status chips line up inside it.

Inspector pages share one rhythm: 16 px side and bottom margins, 8 px top, 10 px between rows (`theme.PAGE_MARGIN`, `theme.ROW_GAP`). The header above them has 16 px margins and 12 px between the segment bar and the breadcrumb. A form row puts the label at the left and the control at the right with 8 px between; small inline groups use 6 px; folded sections and breadcrumbs use 4 px. Lists of tools are full-width rows; the page's main action is a full-width button at the end of its controls; a page ends in stretch, with any secondary link (Guided experiments) pinned at the bottom under a divider. Groups inside a page are separated by 1 px dividers, not boxes.

## Elevation & Depth

Flat. No shadows anywhere. Depth is tonal: plot black, then field black, then the ground, the toolbar grey, the panel grey and the control grey, each a small step lighter, with 1 px hairlines where two surfaces meet. The one layered element is the readout plate, a translucent (90%) plot-black panel with a hairline edge floating over the picture, so the spectrogram shows faintly through it. Menus and tooltips are panel grey with a hairline border and no shadow.

### Named Rules
**The Hairline Rule.** Surfaces separate by a one-step tonal change and a 1 px border, never by shadow or glow.

**The Glass Plate Rule.** Anything laid over the picture is translucent plot black with a hairline edge, so the picture stays visible behind it.

## Shapes

Gently rounded and consistent: 6 px on everything you press or type into (buttons, fields, pills, toolbar buttons, navigation rows, banners), 8 px on containers (cards, the readout plate, the segment bar well), 4 px on small items (menu items, checkbox boxes, scrollbar handles), 2 px on the slider track. Segmented buttons join into one bar: only the outer ends are rounded (6 px), inner joins are square. The slider handle is a circle; the level meter is a 5 px rounded trough with a 3 px rounded bar. The hover box over the picture is square-cornered, following Friture.

Icons are painted, not drawn from a font or file (the help glyph's question mark is a drawn path too): line glyphs on a 20 px grid with a 1.6 px stroke, round caps and round joins, filled shapes only for play, pause, stop, record and the three-dot More. Chevrons point right for "opens a page" and down for "open section"; a box with an arrow out of its corner (`window`) marks a row or action that opens a separate window. Set baseline has its own bracketed-span glyph (`baseline`) and the Room monitor an ear (`monitor`). The spin and combo arrows are 10 px chevrons, the checkbox tick a 14 px mark. The app icon is a 52/240 rounded square with a deep purple gradient, two horizontal tone lines and a rising yellow sweep.

## Components

### Buttons
Quiet grey by default; one blue main action per page.
- **Shape:** gently rounded (6 px), 1 px border.
- **Default:** control grey fill, `button-border` edge, body text, padding 5 by 12 px. Hover lifts to `button-hover`, press drops to `pressed`, disabled greys the text.
- **Primary:** the page's main action. Full width, 38 px tall, Action Blue with its lighter border, white 600-weight text, an optional 18 px glyph (Play, Start). Hover goes a step darker to `primary-hover`, press darker still to `primary-pressed`. Disabled falls back to the default grey.
- **Danger:** while a tool runs, its primary button switches to Stop Red with a Stop glyph, same size and place. Hover `danger-hover`, press `danger-pressed`.
- **Focus:** every button shows focus as a 1 px Signal Blue border; no glow. On a blue or red fill (primary, danger, a checked segment, the checked header pill, a ticked checkbox) the ring is white instead: 4.81:1 on Action Blue and 3.91:1 against its edge, where Signal Blue would be 1.49:1.
- **Toolbar buttons:** borderless (a transparent 1 px edge), 6 px radius, padding 5 by 8 px, 20 px glyph with text beside. Hover washes control grey; checked (Pause, Record) sits on `checked`; focus turns the edge Signal Blue.
- **Keys:** a focused button, checkbox, segment, pill or navigation row takes Space, Return and Enter, and a focused combo box or list takes typed letters, ahead of the window's single-key shortcuts (`widgets.install_keys_to_focus` on every window that has them). With the focus on the picture or nowhere, Space and the letter shortcuts work as before.

### Segmented control
- **Style:** a row of joined default buttons (padding 5 by 10 px), outer corners rounded 6 px, inner corners square.
- **State:** the chosen segment fills Action Blue with its blue border and white text; hover and press darken it like a primary button. A chosen segment that is locked (disabled, e.g. while an experiment runs) drops to Selection Slate with muted text, so it never shows grey text on blue. Used for every small choice of two to four options (Steady / Sweep, Absolute / Tones / Changes / Unusual, Log / Mel / Even, Friture look / Lab look). In a form row the row's label names it for screen readers.

### Inspector header (segment pills)
- **Style:** a 36 px field-black well with an 8 px radius and 3 px inner padding, holding transparent pills (6 px radius, muted text).
- **State:** hover brings the text to full ink; the current page's pill sits on Selection Slate with its border and Signal Blue text. A sub-page keeps lit the segment it leads back to. A count (unread chat messages) sits at a pill's right end as a 16 px fully rounded Action Blue badge with white 9 pt 600 text, 99 at most.
- **Tab order:** the pills, then Back and the breadcrumb link, then the page's controls. Page scroll areas are not Tab stops, except a reading page (Learn), which shows a Signal Blue edge while focused.

### Breadcrumb
A 28 px square back button (hairline border, 6 px radius, 16 px back chevron; screen readers hear "Back to <page>"), then the parent page as a muted link, a muted chevron, and the current page title in bold body. Hover on the link brings it to full ink.

### Navigation rows
- **Style:** full-width, 38 px tall, transparent, 6 px radius, title in body text on the left, optional value one point smaller in muted ink, a muted right chevron at the end (the `window` glyph for a row that opens a separate window, its title ending in "…"). Screen readers get the value as the row's description.
- **State:** hover washes control grey, press uses `pressed`. A running tool shows a 6 px Signal Blue dot before the title and its value in Signal Blue.

### Collapsible sections
A full-width bold header with a 16 px muted chevron (right when shut, down when open); hover turns the text white. Sections stack inside a page with 1 px dividers between them. When a click on the picture's ruler or colour bar opens a section, its header lights in Selection Slate with its edge for 1.2 s, so you see which control the ruler maps to.

### Inputs / Fields
- **Style:** field-black fill, a `field-border` edge (3.08:1 on panel grey), 6 px radius, padding 3 by 6 px, at least 20 px tall. Spin boxes carry 10 px muted up and down chevrons in a 20 px column; combo boxes a 10 px down chevron in 22 px. A form row's label is its control's buddy, so screen readers name the control after it.
- **Focus:** the border turns Signal Blue.
- **Disabled:** text and arrows in disabled ink.
- **Checkbox:** a 14 px field-black box with a 4 px radius and an `indicator-border` edge; checked fills Signal Blue with a dark tick. Focus draws a 1 px Signal Blue outline (4 px radius) round the whole row and turns the box edge Signal Blue (white when ticked).
- **Slider:** a 4 px `field-border` groove, the filled part Signal Blue, a round ink handle with a 2 px blue ring; focus fills the handle blue.
- **Lists, trees and tables:** a 1 px hairline edge that turns Signal Blue on focus.

### Readout plate (signature)
The tone readout over the picture's top-left corner: translucent plot black, hairline edge, 8 px radius, padding 10 by 16 px, at most about 60% of the picture's width (never narrower than the tone's detail line). The strongest tone in Display type (muted "—" while listening, "No clear tone" when nothing stands 10 dB above its surroundings "right now" live or "in the selection" in a recording), a muted detail line (note, level, prominence; tabular figures) and an optional context line. A line too long for the plate ends in "…", with the full text in the plate's tooltip. Status chips sit on the last line as coloured text separated by spaces and wrap to a second line rather than widening the plate: REC in Signal Red, Paused and CPU busy in amber, Monitoring and running experiments in green, a playing tone or spoof in Signal Blue.

Compact, for a short picture (the recording window under a video): one line, the tone with its note and prominence ("3,000 Hz · F#7 · 58 dB above") in ink, or the message, then the chips; the context line moves to the tooltip.

### Level meter
In the toolbar's right end after the mic button: a 150 by 20 px field-black trough with a hairline edge and 5 px radius, a bar shading green to amber at 85% and red at the end, a 1.5 px ink peak-hold tick, and the reading in 9 pt tabular figures at the right. Clipping shows CLIP in bold Signal Red for two seconds. Screen readers hear it as "Microphone level" with the reading as its description, updated at most once a second.

### Banner
A one-line strip over the picture on Warning Umber with its border, 6 px radius: the message on the left, default buttons for the fix, and a close glyph.

### Hover box
Over the spectrogram and spectrum, a white square box with a grey edge and black 9 pt text reads what is under the pointer, Friture style. It is the one light surface in the world, by design.

### Sound lanes and the recording selection
Named sounds run as lanes across the top of the picture, likeliest first, filled from `theme.SOUND_LANES` (Spectrum Ice, fainter ice, neutral grey). Each lane is at least its label's height plus 4 px (otherwise 4.5% of the picture), and each label sits on a small Readout Glass chip with a hairline edge, in 9 pt ink, so it reads over any colour of the picture. In a recording, the picture outside the selection is dimmed with plot black at 45%; the selection's two edges are 1.5 px Signal Blue lines (3 px on hover). A left-drag across the picture draws a new selection.

### Menus, tooltips and tabs
Menus and tooltips are panel grey with a hairline border; menu items have 4 px radius and Selection Slate when highlighted; separators are 1 px hairlines. Tabs (the room map window's Echo profile / Coverage / Map) are transparent text in muted ink with a 2 px Signal Blue underline under the selected tab; a focused tab bar draws a 1 px Signal Blue edge round its current tab. Detail behind a control lives in a 16 px muted info icon whose tooltip carries the explanation; the icon is a Tab stop that shows its tip while focused (a 1 px Signal Blue edge, 4 px radius).

## Do's and Don'ts

### Do:
- **Do** take every colour, margin and row gap from `audiolab/theme.py` (`PAGE_MARGIN` 16 px, `ROW_GAP` 10 px); new widgets get their look from the stylesheet's object names (`primary`, `danger`, `segment`, `pill`, `navrow`, `card`, `plate`, `banner`, `title`, `muted`, `section`).
- **Do** give each inspector page one full-width primary button for its main action, switching to danger while that action runs.
- **Do** open new tools as inspector pages with a breadcrumb back, and list them as navigation rows.
- **Do** keep labels to one line and put the explanation in a tooltip or a 16 px info tip.
- **Do** show focus as a Signal Blue border on every focusable control (white on blue and red fills), and keep pictures, plots and page scroll areas out of the Tab order.
- **Do** call `widgets.install_keys_to_focus` on every window with single-key shortcuts.
- **Do** paint new icons with `theme.glyph`: 20 px grid, 1.6 px stroke, round caps and joins.
- **Do** use tabular figures for any number that updates live.

### Don't:
- **Don't** add shadows, glows or gradients to chrome; separate surfaces with a tonal step and a 1 px hairline.
- **Don't** introduce a second accent hue, or use blue, green, amber or red for decoration.
- **Don't** use red for anything but recording, clipping, the strongest peak and Stop.
- **Don't** add a second control area (a toolbar of equal buttons, a tab stack of settings); controls belong in the inspector, rare actions in the More menu.
- **Don't** change the spectrogram's palettes, units or ranges to suit the chrome; they are fixed by the engine and match Friture.
- **Don't** put paragraphs on control pages; Learn is the one reading page.
- **Don't** use characters or emoji as icons.

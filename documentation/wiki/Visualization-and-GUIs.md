# Visualization and GUIs

## NIRSviewIR

NIRSviewIR is the integrated session browser. It supports recording selection,
time-series/probe inspection, stimulus and metadata workflows, pipeline
management, and embedded result views. Selecting a first-level Statistics or
Connectivity result, or a dataset-level `Group: ...` result, opens the
corresponding shared viewer inside the application. Returning to a time-series
restores the time-course view.

The recordings tree is organized as group (when available), subject, then
session (when available). Subject labels recognize `subject`, `subj`,
`subjID`, `subjectID`, `ID`, `name`, and `participant_id`; BIDS imports use the
`sub-` filename entity as `participant_id` when no subject alias is present.
For non-BIDS files loaded directly, the filename supplies the subject fallback.
In **Edit Demographics**, right-click an all-string column header and choose
**Assign as Group/Subject/Session label** to customize the tree hierarchy.
Loading a BIDS session runs in the background; the status bar reports recording
progress and shows the file currently being read.

## Statistics viewer

`StatisticsViewer` / `view_statistics` display first-level or group-level
`Statistics` objects. The map can be filtered by model term/condition, signal
type, and p- or q-value threshold. Detail plots show first-level fits or
group-level term-specific plots; the results table supports significance
highlighting, sorting, clipboard copy, and Excel export.

```python
from pyBrainAnalyzIR.vis import view_statistics

viewer = view_statistics(dset["groupstats"])
```

## Connectivity viewer

`ConnectivityViewer` / `view_connectivity` display first-level connectivity,
hyperscanning, and group connectivity results. Controls select task/model term,
signal-type pair, threshold type/value, and (for hyperscanning) inter-/intra-
participant endpoints. Maps include probe and adjacency-matrix views where
available. Results are filtered for significance by default; the Results Table
tab can show all edges, highlight significant rows, and copy/export the table.
The Results Plot tab shows time courses/scatter for first-level results or
model-term plots for group results.

```python
from pyBrainAnalyzIR.vis import view_connectivity

viewer = view_connectivity(dset.dataset[0]["conn"], data=dset, input_name="conc")
```

## BIDS dataset manager: alignment marks

In **Edit Stimulus/Events**, select a task and open **View event mark alignment**.
This adds an **Alignment group** tab alongside the event rule groups.
Right-click either plot to **Add alignment mark** at that displayed time.
The same context menu provides rename and remove actions for this group's marks.
Choose an alignment method, then click **Save alignment group**. The group contains
one **Adjust timing alignment** rule followed by one rule for each named mark
(two marks therefore produce three rules). Closing without saving discards the
new group. The all-tasks view remains a read-only preview.

Marks in an alignment group store positions on its aligned timeline. Changing
the alignment while preparing the group repositions those marks; replay maps
each position back into each scan's recording time, including newly added scans.
Subsequent event-rule groups can use these marks without exporting them as events.
Rename saved marks from their rule-list context menu; references update with them.
Remove a saved mark using **Remove rule**.

First/last mark, start-of-scan, time-dilation, and table-template alignments are
computed independently for each scan. Cross-correlation initially uses the
currently loaded task scans, then saves a fixed, event-type-specific template
from their final alignment. It also retains their exact transforms, identified
by their alignment inputs rather than filenames. Replaying or adding scans never
rebuilds that template or changes existing scans' offsets. New scans correlate
independently against the saved template. To rebuild the reference, delete and
recreate the alignment rule/group. After removing the timing rule, **Add timing
alignment...** becomes available in the group; it creates a fresh reference while
retaining the group's marker rules. This button is disabled while a timing rule
already exists, so an established template cannot be overwritten accidentally.

Alignment groups support the same rule-list JSON import/export, ordering,
renaming, and BIDS save/load as event rule groups. Templates and marker definitions
are contained in the group's JSON; no source signal data is needed.

Every recording also gets automatic **Start of Scan** and **End of Scan**
alignment marks at its first and last recorded timestamps. These use scan
timing metadata, not event extents or signal loading, and are restored when
opening existing BIDS data. Automatic boundary marks cannot be renamed or
removed and are never exported as stimulus events.

The pipeline offers these tools:

- **Define event based on offset:** choose one time point, an output stimulus
  name, relative onsets (for example `[-120, 0, 120]`), and durations. One
  duration applies to all onsets; a duration list must match the onset count.
  Original events are not shifted: new onsets equal the selected time point
  plus the entered offsets.
- **Define event based on bookend marks:** choose a start and end time point,
  a repeat limit, and inclusive minimum/maximum durations. Leave the maximum
  blank for no limit. End events are searched strictly after the start; each
  subsequent start must be strictly after the previous end. Invalid-duration
  candidates are skipped, and all valid pairs found up to the repeat limit
  are retained, even if fewer than requested are available.
- **Rename Event:** select an existing name and enter its new name. Renaming
  into an already-used name combines both sets under that label without
  deleting events or merging their time intervals.
- **Remove Events:** select a name to remove all events of that type.
- **Remove short gaps:** select a name and a minimum block duration. A block
  strictly shorter than that minimum can merge with its next same-name block
  when the nonnegative gap is at most the maximum gap (blank means unlimited).
  The resulting duration includes the gap, and merging stops once the combined
  block reaches the minimum. Touching blocks may merge; overlapping intervals
  are left unchanged. Other event types and the first block's extra columns
  are preserved.

Each time point can be an alignment mark, the first/last event of a selected
type (or any type), or the closest event to/before/after an alignment mark.
For event points, select **Event onset** or **Event end (onset + duration)**;
selection and before/after comparisons use that selected edge. For example,
define B at offset 0 from A's end with a duration of 60 s. Before/after
comparisons are strict; nearest ties choose the earlier selected time.
Renaming a mark updates rule references; removing it makes referencing rules
fail until repaired.

Each rule group contains padded, left-side tabs for **Entry logic**,
**Rules pipeline**, and **Validation**. Recordings proceed through eligible
groups in tab order until they are marked **Scan Validated**. Passing groups commit their edits for later groups;
failed groups discard only their own edits and preserve earlier committed
changes. Validation is an **IF ... THEN** decision: when its conditions pass,
choose **Pass** to commit and continue, **Fail** to roll back this group's edits,
or **Scan Validated** to commit and stop running any later rule or alignment
groups for that scan. A failed IF condition always rolls back the current group.
A group without validation conditions passes when its rules succeed; choose
**Scan Validated** to declare it finished. Previous-group entry conditions
continue to offer only **Passed** and **Failed**; validated scans are not sent
to later groups.
Entry conditions can combine **Previous rule group** passed/failed with
ordinary event counts using AND/OR. For example, require group 1 passed AND
zero B events, then try another way of creating B. A skipped group is neither
passed nor failed. Group references keep their identity when tabs move; a
deleted or now-later reference must be repaired before applying or saving.

Right-click a group's rules list to **Move up**, **Move down**, **Remove rule**,
**Export Rules JSON**, or **Import Rules JSON**. Import replaces that group's
pipeline after confirmation, without changing its entry or validation logic.
Right-click a group tab to **Rename rule group**. Names must be unique within
each task and valid as file names; renaming preserves previous-group references.

BIDS export writes `analysis/bids_import/stimulus_rules.json`, containing the
ordered groups, tasks, entry/validation conditions, and references to each
pipeline, including the validation outcome selected for each group. Pipelines are stored separately as
`analysis/bids_import/stimulus_rules/<task>/<group name>.json`, so different
tasks can reuse group names. Renamed or removed groups' previously managed JSON
files are removed only after the usual save confirmation. The manifest also
retains custom per-recording anchors and input event metadata so reopening and
automatically replaying the recipe does not accumulate duplicate events.
These are metadata snapshots, not signal arrays. Both foreground and background
BIDS loading restore the complete recipe.

The upper demographics/variables table appears only on **Edit Demographics**.
**Edit Stimulus/Events** replaces it with a task-filtered file-by-time event
matrix. Cells represent one-second bins, with blended colors for overlapping
event types; zero-duration marks occupy one bin. Very large timelines use
coarser bins, indicated above the plot. Rules, conditions, and group changes
automatically refresh the preview after a short typing delay, replaying from
input metadata without accumulating duplicate events. There is no Apply button;
incomplete or invalid conditions are reported in the group status area.
README and dataset-description tabs hide the upper view.

Right-click the main event matrix for **Show all**, **Show All Validated**, or
**Show Unvalidated**. A scan is validated only when a group selects the
**Scan Validated** outcome; passing a group alone does not validate it. The
unvalidated filter includes scans that passed or failed groups, and scans that
did not match any group. Filters affect only the plot, not export, and work
across tasks in the all-tasks view.

Verified event edits also appear in the alignment preview and are written to BIDS
event sidecars on save, with the usual overwrite confirmation. Sidecars reflect
event additions, renaming, removal, and merging; temporary alignment marks are
not exported as events, and SNIRF contents remain unchanged. Export/update is allowed even if some
recordings fail validation: those recordings retain their source events and
any edits committed by earlier successful groups.

The BIDS root `participants_exclusions.json` stores an array of exclusion
selectors. Each selector may contain any combination of `subject`, `session`,
`task`, and `run`; omitted entities match any value. An optional string
`reason` records why the selection is excluded. On import, matching selectors
set the demographics `exclude` value. On export, excluded recordings are
preserved in BIDS and added as exact selectors; the flag is intended for
downstream analysis, not deleting stored files. Right-click a single excluded
recording in the demographics table and choose **Edit exclusion reason…** to
add or change its reason.

## Other visualization and workflow windows

- **Pipeline Manager:** discover modules, edit options and order, import/export
  pipeline definitions.
- **Stimulus manager:** review and edit event annotations.
- **Data quality/masking managers:** inspect and edit signal-quality masks.
- **Demographics manager:** view and edit participant-level variables.
- **Registration tools:** align probe/head geometry and manage head-model
  registrations.
- **ROI manager and ROI plots:** define regions, inspect their channel
  composition, and visualize ROI estimates.
- **Inline plots:** probe, time-series, and ROI plotting helpers for notebooks.

Some tools are launched from NIRSviewIR or module-specific functions; consult
the GUI and examples for exact entry points.

## Maintainer prompts

- [AUTHOR: add screenshots and a GUI walkthrough.]
- [AUTHOR: document keyboard shortcuts, context menus, and known platform
  differences.]

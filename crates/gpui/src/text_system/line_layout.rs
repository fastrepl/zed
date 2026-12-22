use crate::{FontId, GlyphId, Pixels, PlatformTextSystem, Point, SharedString, Size, point, px};
use collections::{FxHashMap, FxHashSet};
use itertools::Itertools;
use smallvec::{SmallVec, smallvec};
use std::{
    borrow::Borrow,
    cell::RefCell,
    hash::{Hash, Hasher},
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use unicode_segmentation::UnicodeSegmentation;

use super::LineWrapper;

/// A laid out and styled line of text
#[derive(Default, Debug)]
pub struct LineLayout {
    /// The font size for this line
    pub font_size: Pixels,
    /// The width of the line
    pub width: Pixels,
    /// The ascent of the line
    pub ascent: Pixels,
    /// The descent of the line
    pub descent: Pixels,
    /// The shaped runs that make up this line
    pub runs: Vec<ShapedRun>,
    /// The length of the line in utf-8 bytes
    pub len: usize,
}

/// A run of text that has been shaped .
#[derive(Debug, Clone)]
pub struct ShapedRun {
    /// The font id for this run
    pub font_id: FontId,
    /// The glyphs that make up this run
    pub glyphs: Vec<ShapedGlyph>,
}

/// A single glyph, ready to paint.
#[derive(Clone, Debug)]
pub struct ShapedGlyph {
    /// The ID for this glyph, as determined by the text system.
    pub id: GlyphId,

    /// The position of this glyph in its containing line.
    pub position: Point<Pixels>,

    /// The index of this glyph in the original text.
    pub index: usize,

    /// Whether this glyph is an emoji
    pub is_emoji: bool,
}

/// Glyphs that share a source index, in the order they are painted.
struct Cluster {
    index: usize,
    /// The cluster's glyphs, counted across all runs.
    glyphs: Range<usize>,
    x: Range<Pixels>,
}

/// A cluster together with the direction its text reads in.
struct DirectedCluster {
    index: usize,
    x: Range<Pixels>,
    is_rtl: bool,
}

impl DirectedCluster {
    fn leading_x(&self) -> Pixels {
        if self.is_rtl {
            self.x.end
        } else {
            self.x.start
        }
    }

    fn trailing_x(&self) -> Pixels {
        if self.is_rtl {
            self.x.start
        } else {
            self.x.end
        }
    }
}

impl LineLayout {
    /// Whether painting the glyphs from left to right also visits the text in order. Lines
    /// that contain right-to-left text don't.
    fn is_byte_ordered(&self) -> bool {
        self.runs
            .iter()
            .flat_map(|run| run.glyphs.iter().map(|glyph| glyph.index))
            .is_sorted()
    }

    fn clusters(&self, source_index: impl Fn(usize) -> usize) -> Vec<Cluster> {
        let glyphs = self.runs.iter().flat_map(|run| &run.glyphs);
        Self::clusters_of(glyphs, self.width, source_index)
    }

    fn clusters_of<'a>(
        glyphs: impl Iterator<Item = &'a ShapedGlyph>,
        end_x: Pixels,
        source_index: impl Fn(usize) -> usize,
    ) -> Vec<Cluster> {
        let mut clusters: Vec<Cluster> = Vec::new();
        for (glyph_ix, glyph) in glyphs.enumerate() {
            let index = source_index(glyph.index);
            let x = glyph.position.x;
            match clusters.last_mut() {
                Some(cluster) if cluster.index == index => {
                    cluster.glyphs.end = glyph_ix + 1;
                    // A mark can be painted to the left of its base.
                    cluster.x.start = cluster.x.start.min(x);
                }
                _ => clusters.push(Cluster {
                    index,
                    glyphs: glyph_ix..glyph_ix + 1,
                    x: x..end_x.max(x),
                }),
            }
        }
        for ix in 1..clusters.len() {
            let start = clusters[ix].x.start.max(clusters[ix - 1].x.start);
            clusters[ix].x.start = start;
            clusters[ix].x.end = clusters[ix].x.end.max(start);
            clusters[ix - 1].x.end = start;
        }
        clusters
    }

    /// Positions of `clusters` in the order their text is read.
    fn reading_order(clusters: &[Cluster]) -> Vec<usize> {
        let mut order = (0..clusters.len()).collect::<Vec<_>>();
        order.sort_by_key(|&ix| clusters[ix].index);
        order
    }

    /// The clusters painted within `row`, from left to right.
    ///
    /// A cluster reads right to left when the text that follows it is painted on its left. One
    /// that has no neighbor to compare with takes the direction of the line, which reads right
    /// to left unless its first character is also the leftmost one.
    fn directed_clusters(&self, row: &WrappedRow) -> Vec<DirectedCluster> {
        let glyphs = || self.runs.iter().flat_map(|run| &run.glyphs);
        let is_line_rtl =
            glyphs().map(|glyph| glyph.index).min() != glyphs().map(|glyph| glyph.index).next();
        let clusters = Self::clusters_of(
            glyphs().filter(|glyph| row.bytes.contains(&glyph.index)),
            row.x.end,
            |index| index,
        );
        let mut rank = vec![0; clusters.len()];
        for (position, ix) in Self::reading_order(&clusters).into_iter().enumerate() {
            rank[ix] = position;
        }
        let is_rtl = |ix: usize| {
            let left = ix.checked_sub(1).map(|left| rank[left]);
            let right = rank.get(ix + 1).copied();
            let (previous, next) = (rank[ix].checked_sub(1), Some(rank[ix] + 1));
            if left == next || right == next {
                left == next
            } else if previous.is_some() && (left == previous || right == previous) {
                right == previous
            } else {
                is_line_rtl
            }
        };
        clusters
            .iter()
            .enumerate()
            .map(|(ix, cluster)| DirectedCluster {
                index: cluster.index,
                x: cluster.x.clone(),
                is_rtl: is_rtl(ix),
            })
            .collect()
    }

    fn as_row(&self) -> WrappedRow {
        WrappedRow {
            bytes: 0..self.len,
            x: Pixels::ZERO..self.width,
        }
    }

    fn x_for_index_in_row(&self, row: &WrappedRow, index: usize) -> Pixels {
        let clusters = self.directed_clusters(row);
        if let Some(cluster) = clusters
            .iter()
            .filter(|cluster| cluster.index >= index)
            .min_by_key(|cluster| cluster.index)
        {
            return cluster.leading_x();
        }
        clusters
            .iter()
            .max_by_key(|cluster| cluster.index)
            .map_or(row.x.end, DirectedCluster::trailing_x)
    }

    fn closest_index_in_row(&self, row: &WrappedRow, x: Pixels) -> usize {
        let clusters = self.directed_clusters(row);
        let Some(cluster) = clusters
            .iter()
            .rfind(|cluster| cluster.x.start <= x)
            .or(clusters.first())
        else {
            return row.bytes.start;
        };
        let is_left_half = x - cluster.x.start < cluster.x.end - x;
        if is_left_half != cluster.is_rtl {
            return cluster.index;
        }
        clusters
            .iter()
            .map(|other| other.index)
            .filter(|index| *index > cluster.index)
            .min()
            .unwrap_or(row.bytes.end)
    }

    fn spans_in_row(&self, row: &WrappedRow, range: Range<usize>) -> SmallVec<[Range<Pixels>; 1]> {
        let mut spans: SmallVec<[Range<Pixels>; 1]> = SmallVec::new();
        for cluster in self.directed_clusters(row) {
            if !range.contains(&cluster.index) {
                continue;
            }
            match spans.last_mut() {
                Some(span) if span.end == cluster.x.start => span.end = cluster.x.end,
                _ => spans.push(cluster.x),
            }
        }
        spans
    }

    /// The horizontal extents of a byte range, from left to right.
    ///
    /// A range that mixes left-to-right and right-to-left text can cover several separate
    /// extents, so this is what a selection should highlight.
    pub fn x_ranges_for_range(&self, range: Range<usize>) -> SmallVec<[Range<Pixels>; 1]> {
        if range.is_empty() {
            SmallVec::new()
        } else if self.is_byte_ordered() {
            smallvec![self.x_for_index(range.start)..self.x_for_index(range.end)]
        } else {
            self.spans_in_row(&self.as_row(), range)
        }
    }

    /// The index for the character at the given x coordinate
    pub fn index_for_x(&self, x: Pixels) -> Option<usize> {
        if x >= self.width {
            None
        } else {
            for run in self.runs.iter().rev() {
                for glyph in run.glyphs.iter().rev() {
                    if glyph.position.x <= x {
                        return Some(glyph.index);
                    }
                }
            }
            Some(0)
        }
    }

    /// closest_index_for_x returns the character boundary closest to the given x coordinate
    /// (e.g. to handle aligning up/down arrow keys)
    pub fn closest_index_for_x(&self, x: Pixels) -> usize {
        if !self.is_byte_ordered() {
            return self.closest_index_in_row(&self.as_row(), x);
        }

        let mut prev_index = 0;
        let mut prev_x = px(0.);

        for run in self.runs.iter() {
            for glyph in run.glyphs.iter() {
                if glyph.position.x >= x {
                    if glyph.position.x - x < x - prev_x {
                        return glyph.index;
                    } else {
                        return prev_index;
                    }
                }
                prev_index = glyph.index;
                prev_x = glyph.position.x;
            }
        }

        if self.len == 1 {
            if x > self.width / 2. {
                return 1;
            } else {
                return 0;
            }
        }

        self.len
    }

    /// The x position of the character at the given index
    ///
    /// This is the edge the character starts from, which is its right edge in right-to-left
    /// text.
    pub fn x_for_index(&self, index: usize) -> Pixels {
        if !self.is_byte_ordered() {
            return self.x_for_index_in_row(&self.as_row(), index);
        }

        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index >= index {
                    return glyph.position.x;
                }
            }
        }
        self.width
    }

    /// The corresponding Font at the given index
    pub fn font_id_for_index(&self, index: usize) -> Option<FontId> {
        self.runs
            .iter()
            .flat_map(|run| run.glyphs.iter().map(|glyph| (glyph.index, run.font_id)))
            .filter(|(glyph_index, _)| *glyph_index >= index)
            .min_by_key(|(glyph_index, _)| *glyph_index)
            .map(|(_, font_id)| font_id)
    }

    /// Split this layout at a byte index, returning `(prefix, suffix)`.
    ///
    /// - `prefix` contains glyphs for bytes `[0, byte_index)` with original positions.
    ///   Its width equals the x-advance up to the split point.
    /// - `suffix` contains glyphs for bytes `[byte_index, len)` with positions
    ///   shifted left so the first glyph starts at x=0, and byte indices rebased to 0.
    /// - `font_size`, `ascent`, and `descent` are copied to both halves.
    pub fn split_at(&self, byte_index: usize) -> (LineLayout, LineLayout) {
        if !self.is_byte_ordered() {
            return self.split_reordered_at(byte_index);
        }

        let x_offset = self.x_for_index(byte_index);

        // Partition glyph runs. A single run may contribute glyphs to both halves.
        let mut left_runs = Vec::new();
        let mut right_runs = Vec::new();

        for run in &self.runs {
            let split_pos = run.glyphs.partition_point(|g| g.index < byte_index);

            if split_pos > 0 {
                left_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: run.glyphs[..split_pos].to_vec(),
                });
            }

            if split_pos < run.glyphs.len() {
                let right_glyphs = run.glyphs[split_pos..]
                    .iter()
                    .map(|g| ShapedGlyph {
                        id: g.id,
                        position: point(g.position.x - x_offset, g.position.y),
                        index: g.index - byte_index,
                        is_emoji: g.is_emoji,
                    })
                    .collect();
                right_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: right_glyphs,
                });
            }
        }

        let left = LineLayout {
            font_size: self.font_size,
            width: x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: left_runs,
            len: byte_index,
        };

        let right = LineLayout {
            font_size: self.font_size,
            width: self.width - x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: right_runs,
            len: self.len - byte_index,
        };

        (left, right)
    }

    /// Moves each cluster of `rows` to the row it belongs to.
    ///
    /// Every row keeps the left-to-right order its clusters have in this line: which of two
    /// characters is painted first depends only on the text between them (UAX #9, rule L2).
    /// Returns the rows placed one after another, and where each row after the first starts.
    fn arrange_rows(
        &self,
        clusters: &[Cluster],
        rows: impl IntoIterator<Item = Vec<usize>>,
        is_collapsed: impl Fn(usize) -> bool,
    ) -> (LineLayout, SmallVec<[WrapBoundary; 1]>) {
        let glyphs = self
            .runs
            .iter()
            .flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph)))
            .collect::<Vec<_>>();
        let mut runs: Vec<ShapedRun> = Vec::new();
        let mut boundaries = SmallVec::new();
        let mut width = Pixels::ZERO;
        for (row_ix, mut row) in rows.into_iter().enumerate() {
            row.sort_unstable();
            let mut is_row_start = row_ix > 0;
            for ix in row {
                let cluster = &clusters[ix];
                let mut glyphs = glyphs[cluster.glyphs.clone()].to_vec();
                let mut start_x = cluster.x.start;
                if is_row_start {
                    // The row's first glyph is painted at its left edge.
                    glyphs.sort_by_key(|(_, glyph)| glyph.position.x);
                    start_x = glyphs[0].1.position.x;
                }
                for (font_id, glyph) in glyphs {
                    if runs.last().is_none_or(|run| run.font_id != font_id) {
                        runs.push(ShapedRun {
                            font_id,
                            glyphs: Vec::new(),
                        });
                    }
                    let run_ix = runs.len() - 1;
                    let run = &mut runs[run_ix];
                    if std::mem::take(&mut is_row_start) {
                        boundaries.push(WrapBoundary {
                            run_ix,
                            glyph_ix: run.glyphs.len(),
                        });
                    }
                    let mut glyph = glyph.clone();
                    glyph.position.x += width - start_x;
                    run.glyphs.push(glyph);
                }
                if !is_collapsed(ix) {
                    width += cluster.x.end - start_x;
                }
            }
        }
        let layout = LineLayout {
            font_size: self.font_size,
            width,
            ascent: self.ascent,
            descent: self.descent,
            runs,
            len: self.len,
        };
        (layout, boundaries)
    }

    fn split_reordered_at(&self, byte_index: usize) -> (LineLayout, LineLayout) {
        let clusters = self.clusters(|index| index);
        let (left, right) = (0..clusters.len()).partition(|&ix| clusters[ix].index < byte_index);
        let (mut left, _) = self.arrange_rows(&clusters, [left], |_| false);
        let (mut right, _) = self.arrange_rows(&clusters, [right], |_| false);
        left.len = byte_index;
        right.len = self.len - byte_index;
        for glyph in right.runs.iter_mut().flat_map(|run| &mut run.glyphs) {
            glyph.index -= byte_index;
        }
        (left, right)
    }

    /// Wraps a line that contains right-to-left text.
    ///
    /// Rows are filled in the order the text is read, so the glyphs of a row aren't always
    /// next to each other in this line. The returned layout has them rearranged row by row.
    fn wrap_reordered(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> Option<(LineLayout, SmallVec<[WrapBoundary; 1]>)> {
        let graphemes = text
            .grapheme_indices(true)
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let clusters = self.clusters(|index| {
            let following = graphemes.partition_point(|grapheme| *grapheme <= index);
            graphemes[following.saturating_sub(1)]
        });
        let order = Self::reading_order(&clusters);
        let breaks = LineWrapper::break_indices(text).collect::<Vec<_>>();
        let is_whitespace = |ix: usize| text[clusters[ix].index..].starts_with(char::is_whitespace);
        let text_end = order
            .iter()
            .rposition(|&ix| !is_whitespace(ix))
            .map_or(0, |last| last + 1);

        // When used line_clamp, we should limit the number of lines.
        let max_rows = max_lines.map_or(usize::MAX, |max_lines| max_lines.max(1));
        let mut rows = Vec::new();
        let mut row_start = 0;
        let mut row_width = Pixels::ZERO;
        let mut candidate = None;
        for (position, &ix) in order.iter().enumerate() {
            if rows.len() == max_rows {
                break;
            }
            let cluster = &clusters[ix];
            let is_row_blank = order[row_start..position]
                .iter()
                .all(|&ix| is_whitespace(ix));
            if !is_row_blank && breaks.binary_search(&cluster.index).is_ok() {
                candidate = Some((position, row_width));
            }
            let mut width_before = row_width;
            row_width += cluster.x.end - cluster.x.start;
            if position < text_end && is_whitespace(ix) {
                continue;
            }
            while row_width > wrap_width && position > row_start && rows.len() < max_rows {
                let (next_start, consumed) = candidate.take().unwrap_or((position, width_before));
                rows.push(row_start..next_start);
                row_start = next_start;
                row_width -= consumed;
                width_before -= consumed;
            }
        }
        if rows.is_empty() {
            return None;
        }

        // The space a row was broken at would otherwise show as an indent on a right-to-left
        // row, or as a gap where the direction changes.
        let mut is_collapsed = vec![false; clusters.len()];
        for row in &rows {
            for &ix in order[row.clone()].iter().rev() {
                if !is_whitespace(ix) {
                    break;
                }
                is_collapsed[ix] = true;
            }
        }
        let is_clamped = rows.len() == max_rows;
        rows.push(row_start..order.len());
        let (mut layout, mut boundaries) = self.arrange_rows(
            &clusters,
            rows.into_iter().map(|row| order[row].to_vec()),
            |ix| is_collapsed[ix],
        );
        // The text that doesn't fit stays on the last row, past the wrap width. Next to the text
        // that does fit, its end would show in the space the row has left.
        if is_clamped && let Some(overflow) = boundaries.pop() {
            let x_of = |at: &WrapBoundary| layout.runs[at.run_ix].glyphs[at.glyph_ix].position.x;
            let row_x = boundaries.last().map_or(Pixels::ZERO, x_of);
            let gap = (row_x + wrap_width - x_of(&overflow)).max(Pixels::ZERO);
            for (run_ix, run) in layout.runs.iter_mut().enumerate().skip(overflow.run_ix) {
                let first = if run_ix == overflow.run_ix {
                    overflow.glyph_ix
                } else {
                    0
                };
                for glyph in &mut run.glyphs[first..] {
                    glyph.position.x += gap;
                }
            }
            layout.width += gap;
        }
        Some((layout, boundaries))
    }

    fn compute_wrap_boundaries(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
        scratch: &mut WrapScratch,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let mut boundaries = SmallVec::new();
        let mut current_segment: Option<Range<usize>> = None;
        let mut last_candidate_ix = None;
        let mut last_candidate_x = px(0.);
        let mut last_boundary = WrapBoundary {
            run_ix: 0,
            glyph_ix: 0,
        };
        let mut last_boundary_x = px(0.);
        // Shaping can combine characters across a line break opportunity, so we ignore those
        // break opportunities that would separate them.
        let WrapScratch {
            glyph_indices,
            break_indices,
        } = scratch;
        glyph_indices.clear();
        glyph_indices.extend(
            self.runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| glyph.index)),
        );
        break_indices.clear();
        break_indices
            .extend(LineWrapper::break_indices(text).filter(|index| glyph_indices.contains(index)));
        let mut glyphs = self
            .runs
            .iter()
            .enumerate()
            .flat_map(move |(run_ix, run)| {
                run.glyphs.iter().enumerate().map(move |(glyph_ix, glyph)| {
                    (
                        WrapBoundary { run_ix, glyph_ix },
                        glyph.index,
                        glyph.position.x,
                    )
                })
            })
            .dedup_by(|(_, previous_index, ..), (_, index, ..)| previous_index == index)
            .peekable();

        while let Some((boundary, index, x)) = glyphs.next() {
            let byte = text.as_bytes()[index];
            if byte == b'\n' {
                continue;
            }

            if byte != b' '
                && current_segment
                    .as_ref()
                    .is_none_or(|segment| !segment.contains(&index))
            {
                // Detect transitions between line-break segments rather than matching glyph
                // indices directly, to accommodate RTL text. Workaround for the lack of complete
                // UAX #9 support.
                let segment = break_indices.partition_point(|break_index| *break_index <= index);
                if current_segment.is_some() {
                    last_candidate_ix = Some(boundary);
                    last_candidate_x = x;
                }
                let start = segment
                    .checked_sub(1)
                    .and_then(|previous| break_indices.get(previous))
                    .copied()
                    .unwrap_or(0);
                let end = break_indices.get(segment).copied().unwrap_or(text.len());
                current_segment = Some(start..end);
            }

            let next_x = glyphs.peek().map_or(self.width, |(_, _, x)| *x);
            let width = next_x - last_boundary_x;

            if width > wrap_width && boundary > last_boundary {
                // When used line_clamp, we should limit the number of lines.
                if let Some(max_lines) = max_lines
                    && boundaries.len() >= max_lines.saturating_sub(1)
                {
                    break;
                }

                if let Some(last_candidate_ix) = last_candidate_ix.take() {
                    last_boundary = last_candidate_ix;
                    last_boundary_x = last_candidate_x;
                } else {
                    last_boundary = boundary;
                    last_boundary_x = x;
                }
                boundaries.push(last_boundary);
            }
        }

        boundaries
    }
}

/// A line of text that has been wrapped to fit a given width
#[derive(Default, Debug)]
pub struct WrappedLineLayout {
    /// The line layout, pre-wrapping.
    ///
    /// If a line that contains right-to-left text wraps, its glyphs are rearranged so that
    /// each row's glyphs are next to each other, starting at the row's wrap boundary.
    pub unwrapped_layout: Arc<LineLayout>,

    /// The boundaries at which the line was wrapped
    pub wrap_boundaries: SmallVec<[WrapBoundary; 1]>,

    /// The width of the line, if it was wrapped
    pub wrap_width: Option<Pixels>,
}

/// A boundary at which a line was wrapped
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WrapBoundary {
    /// The index in the run just before the line was wrapped
    pub run_ix: usize,
    /// The index of the glyph just before the line was wrapped
    pub glyph_ix: usize,
}

/// One row of a wrapped line.
#[derive(Clone, Debug, PartialEq)]
pub struct WrappedRow {
    /// The text on this row.
    pub bytes: Range<usize>,
    /// The row's extent within [`WrappedLineLayout::unwrapped_layout`].
    pub x: Range<Pixels>,
}

impl WrappedLineLayout {
    /// The rows of this line, from top to bottom.
    pub fn rows(&self) -> SmallVec<[WrappedRow; 1]> {
        let layout = &self.unwrapped_layout;
        let is_byte_ordered = layout.is_byte_ordered();
        let mut rows: SmallVec<[WrappedRow; 1]> = smallvec![layout.as_row()];
        for (ix, boundary) in self.wrap_boundaries.iter().enumerate() {
            let first_glyph = &layout.runs[boundary.run_ix].glyphs[boundary.glyph_ix];
            let start = if is_byte_ordered {
                first_glyph.index
            } else {
                let end = self.wrap_boundaries.get(ix + 1);
                layout.runs[boundary.run_ix..]
                    .iter()
                    .enumerate()
                    .flat_map(|(offset, run)| {
                        let run_ix = boundary.run_ix + offset;
                        let first = if offset == 0 { boundary.glyph_ix } else { 0 };
                        run.glyphs[first..]
                            .iter()
                            .enumerate()
                            .map(move |(ix, glyph)| {
                                let glyph_ix = first + ix;
                                (WrapBoundary { run_ix, glyph_ix }, glyph.index)
                            })
                    })
                    .take_while(|(at, _)| end.is_none_or(|end| at < end))
                    .map(|(_, index)| index)
                    .min()
                    .unwrap_or(first_glyph.index)
            };
            let start_x = first_glyph.position.x;
            if let Some(previous) = rows.last_mut() {
                previous.bytes.end = start;
                previous.x.end = start_x;
            }
            rows.push(WrappedRow {
                bytes: start..layout.len,
                x: start_x..layout.width,
            });
        }
        rows
    }

    /// The x position of the character at the given index, relative to the left edge of `row`.
    ///
    /// An index at the end of the row is placed after its last character.
    pub fn x_for_index_in_row(&self, row: &WrappedRow, index: usize) -> Pixels {
        let layout = &self.unwrapped_layout;
        let x = if !layout.is_byte_ordered() {
            layout.x_for_index_in_row(row, index)
        } else if index >= row.bytes.end {
            row.x.end
        } else {
            layout.x_for_index(index.max(row.bytes.start))
        };
        x - row.x.start
    }

    /// The character boundary in `row` closest to `x`, which is relative to the row's left
    /// edge.
    pub fn closest_index_in_row(&self, row: &WrappedRow, x: Pixels) -> usize {
        let layout = &self.unwrapped_layout;
        let x = row.x.start + x;
        if !layout.is_byte_ordered() {
            layout.closest_index_in_row(row, x)
        } else if x <= row.x.start {
            row.bytes.start
        } else if x >= row.x.end {
            row.bytes.end
        } else {
            layout
                .closest_index_for_x(x)
                .clamp(row.bytes.start, row.bytes.end)
        }
    }

    /// The horizontal extents of a byte range within `row`, from left to right and relative
    /// to the row's left edge.
    ///
    /// See also [`LineLayout::x_ranges_for_range`].
    pub fn x_ranges_in_row(
        &self,
        row: &WrappedRow,
        range: Range<usize>,
    ) -> SmallVec<[Range<Pixels>; 1]> {
        let range = range.start.max(row.bytes.start)..range.end.min(row.bytes.end);
        if range.is_empty() {
            return SmallVec::new();
        }
        if self.unwrapped_layout.is_byte_ordered() {
            return smallvec![
                self.x_for_index_in_row(row, range.start)..self.x_for_index_in_row(row, range.end)
            ];
        }
        let mut spans = self.unwrapped_layout.spans_in_row(row, range);
        for span in &mut spans {
            span.start -= row.x.start;
            span.end -= row.x.start;
        }
        spans
    }

    /// The length of the underlying text, in utf8 bytes.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.unwrapped_layout.len
    }

    /// The width of this line, in pixels, whether or not it was wrapped.
    pub fn width(&self) -> Pixels {
        match self.wrap_width {
            Some(wrap_width) if !self.wrap_boundaries.is_empty() => wrap_width,
            Some(wrap_width) => wrap_width.min(self.unwrapped_layout.width),
            None => self.unwrapped_layout.width,
        }
    }

    /// The size of the whole wrapped text, for the given line_height.
    /// can span multiple lines if there are multiple wrap boundaries.
    pub fn size(&self, line_height: Pixels) -> Size<Pixels> {
        Size {
            width: self.width(),
            height: line_height * (self.wrap_boundaries.len() + 1),
        }
    }

    /// The ascent of a line in this layout
    pub fn ascent(&self) -> Pixels {
        self.unwrapped_layout.ascent
    }

    /// The descent of a line in this layout
    pub fn descent(&self) -> Pixels {
        self.unwrapped_layout.descent
    }

    /// The wrap boundaries in this layout
    pub fn wrap_boundaries(&self) -> &[WrapBoundary] {
        &self.wrap_boundaries
    }

    /// The font size of this layout
    pub fn font_size(&self) -> Pixels {
        self.unwrapped_layout.font_size
    }

    /// The runs in this layout, sans wrapping
    pub fn runs(&self) -> &[ShapedRun] {
        &self.unwrapped_layout.runs
    }

    /// The index corresponding to a given position in this layout for the given line height.
    ///
    /// See also [`Self::closest_index_for_position`].
    pub fn index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, false)
    }

    /// The closest index to a given position in this layout for the given line height.
    ///
    /// Closest means the character boundary closest to the given position.
    ///
    /// See also [`LineLayout::closest_index_for_x`].
    pub fn closest_index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, true)
    }

    fn _index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
        closest: bool,
    ) -> Result<usize, usize> {
        let rows = self.rows();
        let Some(row) = rows.get((position.y / line_height) as usize) else {
            return Err(0);
        };

        let x = row.x.start + position.x;
        if x < row.x.start || x >= row.x.end {
            Err(self.closest_index_in_row(row, position.x))
        } else if closest {
            Ok(self.closest_index_in_row(row, position.x))
        } else {
            // The shaper can place a trailing zero-width wrap boundary glyph slightly past
            // the line's width, so the row can extend past where `index_for_x` has glyphs.
            self.unwrapped_layout.index_for_x(x).ok_or(row.bytes.end)
        }
    }

    /// Returns the pixel position for the given byte index.
    pub fn position_for_index(&self, index: usize, line_height: Pixels) -> Option<Point<Pixels>> {
        let rows = self.rows();
        let row_ix = rows.iter().position(|row| index <= row.bytes.end)?;
        Some(point(
            self.x_for_index_in_row(&rows[row_ix], index),
            row_ix as f32 * line_height,
        ))
    }
}

pub(crate) struct LineLayoutCache {
    state: RefCell<LineLayoutCacheState>,
    wrap_scratch: RefCell<WrapScratch>,
    platform_text_system: Arc<dyn PlatformTextSystem>,
    /// Advances when [`TextSystem::add_fonts`] successfully changes the font database.
    font_generation: Arc<AtomicUsize>,
    /// Records the generation represented by both frame caches.
    cached_font_generation: AtomicUsize,
}

#[derive(Default)]
struct WrapScratch {
    glyph_indices: FxHashSet<usize>,
    break_indices: Vec<usize>,
}

#[derive(Default)]
struct LineLayoutCacheState {
    previous_frame: FrameCache,
    current_frame: FrameCache,
}

#[derive(Default)]
struct FrameCache {
    lines: FxHashMap<Arc<CacheKey>, Arc<LineLayout>>,
    wrapped_lines: FxHashMap<Arc<CacheKey>, Arc<WrappedLineLayout>>,
    used_lines: Vec<Arc<CacheKey>>,
    used_wrapped_lines: Vec<Arc<CacheKey>>,
}

#[derive(Clone, Default)]
pub(crate) struct LineLayoutIndex {
    font_generation: usize,
    lines_index: usize,
    wrapped_lines_index: usize,
}

impl LineLayoutCache {
    pub fn new(
        platform_text_system: Arc<dyn PlatformTextSystem>,
        font_generation: Arc<AtomicUsize>,
    ) -> Self {
        let cached_font_generation = font_generation.load(Ordering::Acquire);
        Self {
            state: RefCell::default(),
            wrap_scratch: RefCell::default(),
            platform_text_system,
            font_generation,
            cached_font_generation: AtomicUsize::new(cached_font_generation),
        }
    }

    pub fn layout_index(&self) -> LineLayoutIndex {
        let font_generation = self.clear_if_font_generation_changed();
        let state = self.state.borrow();
        let frame = &state.current_frame;
        LineLayoutIndex {
            font_generation,
            lines_index: frame.used_lines.len(),
            wrapped_lines_index: frame.used_wrapped_lines.len(),
        }
    }

    pub fn reuse_layouts(&self, range: Range<LineLayoutIndex>) {
        let font_generation = self.clear_if_font_generation_changed();
        if range.start.font_generation != font_generation
            || range.end.font_generation != font_generation
        {
            return;
        }
        let mut state = self.state.borrow_mut();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
        } = &mut *state;

        for key in &previous_frame.used_lines[range.start.lines_index..range.end.lines_index] {
            if let Some((key, line)) = previous_frame.lines.remove_entry(key) {
                current_frame.lines.insert(key, line);
            }
            current_frame.used_lines.push(key.clone());
        }

        for key in &previous_frame.used_wrapped_lines
            [range.start.wrapped_lines_index..range.end.wrapped_lines_index]
        {
            if let Some((key, line)) = previous_frame.wrapped_lines.remove_entry(key) {
                current_frame.wrapped_lines.insert(key, line);
            }
            current_frame.used_wrapped_lines.push(key.clone());
        }
    }

    pub fn truncate_layouts(&self, index: LineLayoutIndex) {
        let font_generation = self.clear_if_font_generation_changed();
        if index.font_generation != font_generation {
            return;
        }
        let mut state = self.state.borrow_mut();
        let current_frame = &mut state.current_frame;
        current_frame.used_lines.truncate(index.lines_index);
        current_frame
            .used_wrapped_lines
            .truncate(index.wrapped_lines_index);
    }

    pub fn finish_frame(&self) {
        let _font_generation = self.clear_if_font_generation_changed();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
        } = &mut *self.state.borrow_mut();
        std::mem::swap(previous_frame, current_frame);
        current_frame.lines.clear();
        current_frame.wrapped_lines.clear();
        current_frame.used_lines.clear();
        current_frame.used_wrapped_lines.clear();
    }

    pub fn layout_wrapped_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        wrap_width: Option<Pixels>,
        max_lines: Option<usize>,
    ) -> Arc<WrappedLineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width,
            force_width: None,
        } as &dyn AsCacheKeyRef;

        let state = self.state.borrow();
        if let Some(layout) = state.current_frame.wrapped_lines.get(key) {
            return layout.clone();
        }
        drop(state);

        let mut state = self.state.borrow_mut();
        let previous_frame_entry = state.previous_frame.wrapped_lines.remove_entry(key);
        if let Some((key, layout)) = previous_frame_entry {
            state
                .current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            state.current_frame.used_wrapped_lines.push(key);
            layout
        } else {
            drop(state);
            let text = SharedString::from(text);
            let mut unwrapped_layout =
                self.layout_line::<&SharedString>(&text, font_size, runs, None);
            let mut wrap_boundaries = SmallVec::new();
            if let Some(wrap_width) = wrap_width {
                if unwrapped_layout.is_byte_ordered() {
                    wrap_boundaries = unwrapped_layout.compute_wrap_boundaries(
                        text.as_ref(),
                        wrap_width,
                        max_lines,
                        &mut self.wrap_scratch.borrow_mut(),
                    );
                } else if let Some((rearranged, boundaries)) =
                    unwrapped_layout.wrap_reordered(text.as_ref(), wrap_width, max_lines)
                {
                    unwrapped_layout = Arc::new(rearranged);
                    wrap_boundaries = boundaries;
                }
            }
            let layout = Arc::new(WrappedLineLayout {
                unwrapped_layout,
                wrap_boundaries,
                wrap_width,
            });
            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width,
                force_width: None,
            });

            let mut state = self.state.borrow_mut();
            state
                .current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            state.current_frame.used_wrapped_lines.push(key);

            layout
        }
    }

    pub fn layout_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
    ) -> Arc<LineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width: None,
            force_width,
        } as &dyn AsCacheKeyRef;

        let state = self.state.borrow();
        if let Some(layout) = state.current_frame.lines.get(key) {
            return layout.clone();
        }
        drop(state);

        let mut state = self.state.borrow_mut();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
        } = &mut *state;
        if let Some((key, layout)) = previous_frame.lines.remove_entry(key) {
            current_frame.lines.insert(key.clone(), layout.clone());
            current_frame.used_lines.push(key);
            layout
        } else {
            let text = SharedString::from(text);
            let mut layout = self
                .platform_text_system
                .layout_line(&text, font_size, runs);

            if let Some(force_width) = force_width {
                apply_force_width_to_layout(&mut layout, force_width);
            }

            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width: None,
                force_width,
            });
            let layout = Arc::new(layout);
            current_frame.lines.insert(key.clone(), layout.clone());
            current_frame.used_lines.push(key);
            layout
        }
    }

    fn clear_if_font_generation_changed(&self) -> usize {
        let font_generation = self.font_generation.load(Ordering::Acquire);
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        let mut state = self.state.borrow_mut();
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        *state = LineLayoutCacheState::default();
        self.cached_font_generation
            .store(font_generation, Ordering::Release);
        font_generation
    }
}

// Combining marks (e.g. Thai vowel signs, Arabic diacritics) are shaped by
// HarfBuzz at the same x position as their base character. The force-width
// loop must not advance the cell counter for these zero-advance glyphs,
// otherwise they get displaced into the next cell. We detect them by checking
// whether shaped x has advanced by at least half a cell beyond the last base.
fn apply_force_width_to_layout(layout: &mut LineLayout, force_width: Pixels) {
    let mut glyph_pos: usize = 0;
    // NEG_INFINITY ensures the first glyph is always classified as a base.
    let mut last_base_shaped_x = px(f32::NEG_INFINITY);
    let mut last_base_actual_x = px(0.);

    for run in layout.runs.iter_mut() {
        for glyph in run.glyphs.iter_mut() {
            let shaped_x = glyph.position.x;

            if shaped_x > last_base_shaped_x + force_width * 0.5 {
                let forced_x = glyph_pos * force_width;
                if (shaped_x - forced_x).abs() > px(1.) {
                    glyph.position.x = forced_x;
                }
                last_base_shaped_x = shaped_x;
                last_base_actual_x = glyph.position.x;
                glyph_pos += 1;
            } else {
                glyph.position.x = last_base_actual_x + (shaped_x - last_base_shaped_x);
            }
        }
    }
}

/// A run of text with a single font.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[expect(missing_docs)]
pub struct FontRun {
    pub len: usize,
    pub font_id: FontId,
}

trait AsCacheKeyRef {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_>;
}

#[derive(Clone, Debug, Eq)]
struct CacheKey {
    text: SharedString,
    font_size: Pixels,
    runs: SmallVec<[FontRun; 1]>,
    wrap_width: Option<Pixels>,
    force_width: Option<Pixels>,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct CacheKeyRef<'a> {
    text: &'a str,
    font_size: Pixels,
    runs: &'a [FontRun],
    wrap_width: Option<Pixels>,
    force_width: Option<Pixels>,
}

impl PartialEq for dyn AsCacheKeyRef + '_ {
    fn eq(&self, other: &dyn AsCacheKeyRef) -> bool {
        self.as_cache_key_ref() == other.as_cache_key_ref()
    }
}

impl Eq for dyn AsCacheKeyRef + '_ {}

impl Hash for dyn AsCacheKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state)
    }
}

impl AsCacheKeyRef for CacheKey {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef {
            text: &self.text,
            font_size: self.font_size,
            runs: self.runs.as_slice(),
            wrap_width: self.wrap_width,
            force_width: self.force_width,
        }
    }
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_cache_key_ref().eq(&other.as_cache_key_ref())
    }
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state);
    }
}

impl<'a> Borrow<dyn AsCacheKeyRef + 'a> for Arc<CacheKey> {
    fn borrow(&self) -> &(dyn AsCacheKeyRef + 'a) {
        self.as_ref() as &dyn AsCacheKeyRef
    }
}

impl AsCacheKeyRef for CacheKeyRef<'_> {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        *self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GlyphId, NoopTextSystem, TextRun, TextSystem, WindowTextSystem, font};

    #[test]
    fn shape_line_shares_its_text_with_the_layout_cache() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        // Long enough to be stored on the heap rather than inline.
        let text = SharedString::from("let value = compute_something(argument_one, argument_two);");
        let runs = [TextRun {
            len: text.len(),
            font: font(".ZedMono"),
            ..Default::default()
        }];

        text_system.shape_line(text.clone(), px(14.), &runs, None);
        let state = text_system.line_layout_cache.state.borrow();
        let (key, _) = state.current_frame.lines.iter().next().unwrap();
        assert_eq!(key.text.as_ptr(), text.as_ptr());
    }

    fn glyph_at(x: f32, index: usize) -> ShapedGlyph {
        ShapedGlyph {
            id: GlyphId(0),
            position: point(px(x), px(0.)),
            index,
            is_emoji: false,
        }
    }

    fn make_layout(glyphs: Vec<ShapedGlyph>) -> LineLayout {
        LineLayout {
            font_size: px(16.),
            width: px(100.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![ShapedRun {
                font_id: FontId(0),
                glyphs,
            }],
            len: 0,
        }
    }

    fn glyph_x_positions(layout: &LineLayout) -> Vec<f32> {
        layout.runs[0]
            .glyphs
            .iter()
            .map(|g| f32::from(g.position.x))
            .collect()
    }

    #[test]
    fn test_wrap_preserves_shaped_clusters() {
        let mut layout = make_layout(vec![
            glyph_at(0., 0),
            glyph_at(5., 0),
            glyph_at(10., 3),
            glyph_at(15., 3),
        ]);
        layout.width = px(20.);
        layout.len = "你好".len();
        assert_eq!(
            layout
                .compute_wrap_boundaries("你好", px(15.), None, &mut WrapScratch::default())
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );

        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(10., 0)]);
        layout.width = px(20.);
        layout.len = 1;
        assert!(
            layout
                .compute_wrap_boundaries("a", px(10.), None, &mut WrapScratch::default())
                .is_empty()
        );
    }

    /// Lays out ten-pixel-wide characters. `indices` are their byte offsets from left to right.
    fn reordered_layout(text: &str, indices: &[usize]) -> LineLayout {
        let mut layout = make_layout(
            indices
                .iter()
                .enumerate()
                .map(|(position, index)| glyph_at(position as f32 * 10., *index))
                .collect(),
        );
        layout.width = px(indices.len() as f32 * 10.);
        layout.len = text.len();
        layout
    }

    fn wrap_reordered(text: &str, indices: &[usize], wrap_width: f32) -> WrappedLineLayout {
        let (layout, wrap_boundaries) = reordered_layout(text, indices)
            .wrap_reordered(text, px(wrap_width), None)
            .unwrap();
        WrappedLineLayout {
            unwrapped_layout: Arc::new(layout),
            wrap_boundaries,
            wrap_width: Some(px(wrap_width)),
        }
    }

    /// Each row's byte offsets from left to right, with their positions in the row.
    fn painted_rows(line: &WrappedLineLayout) -> Vec<Vec<(usize, f32)>> {
        let layout = &line.unwrapped_layout;
        let starts = line
            .wrap_boundaries
            .iter()
            .map(|at| (at.run_ix, at.glyph_ix));
        let mut rows = vec![Vec::new()];
        let mut starts = starts.peekable();
        let line_rows = line.rows();
        for (run_ix, run) in layout.runs.iter().enumerate() {
            for (glyph_ix, glyph) in run.glyphs.iter().enumerate() {
                if starts.next_if_eq(&(run_ix, glyph_ix)).is_some() {
                    rows.push(Vec::new());
                }
                let x = glyph.position.x - line_rows[rows.len() - 1].x.start;
                rows.last_mut().unwrap().push((glyph.index, f32::from(x)));
            }
        }
        rows
    }

    #[test]
    fn test_wrap_right_to_left_text() {
        for (text, indices, wrap_width, expected) in [
            (
                "אבג דהו",
                vec![11, 9, 7, 6, 4, 2, 0],
                40.,
                vec![
                    vec![(6, 0.), (4, 0.), (2, 10.), (0, 20.)],
                    vec![(11, 0.), (9, 10.), (7, 20.)],
                ],
            ),
            (
                "a אבג b",
                vec![0, 1, 6, 4, 2, 8, 9],
                40.,
                vec![
                    vec![(0, 0.), (1, 10.)],
                    vec![(6, 0.), (4, 10.), (2, 20.), (8, 30.)],
                    vec![(9, 0.)],
                ],
            ),
            (
                "אב ab cd",
                vec![5, 6, 7, 8, 9, 4, 2, 0],
                60.,
                vec![
                    vec![(5, 0.), (6, 10.), (7, 20.), (4, 20.), (2, 30.), (0, 40.)],
                    vec![(8, 0.), (9, 10.)],
                ],
            ),
            (
                "אבגדה",
                vec![8, 6, 4, 2, 0],
                20.,
                vec![
                    vec![(2, 0.), (0, 10.)],
                    vec![(6, 0.), (4, 10.)],
                    vec![(8, 0.)],
                ],
            ),
            (
                "אב גד",
                vec![7, 5, 4, 2, 0],
                25.,
                vec![vec![(4, 0.), (2, 0.), (0, 10.)], vec![(7, 0.), (5, 10.)]],
            ),
            (
                "  אב",
                vec![4, 2, 1, 0],
                35.,
                vec![vec![(2, 0.), (1, 10.), (0, 20.)], vec![(4, 0.)]],
            ),
        ] {
            let line = wrap_reordered(text, &indices, wrap_width);
            assert_eq!(painted_rows(&line), expected, "{text:?}");
            let rows = line.rows();
            assert_eq!(rows[0].bytes.start, 0);
            assert_eq!(rows.last().unwrap().bytes.end, text.len());
            for (row, glyphs) in rows.iter().zip(&expected) {
                assert_eq!(
                    glyphs.iter().map(|(index, _)| *index).min(),
                    Some(row.bytes.start),
                    "{text:?}"
                );
            }
        }
    }

    #[test]
    fn test_wrap_right_to_left_text_stops_at_the_last_allowed_row() {
        let text = "אב גד הו";
        let layout = reordered_layout(text, &[12, 10, 9, 7, 5, 4, 2, 0]);
        for (max_lines, boundaries, expected) in [
            (None, 2, [4, 2, 0, 9, 7, 5, 12, 10]),
            (Some(2), 1, [4, 2, 0, 9, 7, 5, 12, 10]),
            (Some(1), 0, [4, 2, 0, 12, 10, 9, 7, 5]),
        ] {
            let (layout, wrap_boundaries) =
                layout.wrap_reordered(text, px(30.), max_lines).unwrap();
            assert_eq!(wrap_boundaries.len(), boundaries);
            assert_eq!(
                layout.runs[0]
                    .glyphs
                    .iter()
                    .map(|glyph| glyph.index)
                    .collect::<Vec<_>>(),
                expected
            );
        }

        let text = "אבגד";
        let layout = reordered_layout(text, &[6, 4, 2, 0]);
        let (layout, wrap_boundaries) = layout.wrap_reordered(text, px(25.), Some(1)).unwrap();
        assert!(wrap_boundaries.is_empty());
        assert_eq!(
            layout.runs[0]
                .glyphs
                .iter()
                .map(|glyph| (glyph.index, f32::from(glyph.position.x)))
                .collect::<Vec<_>>(),
            [(2, 0.), (0, 10.), (6, 25.), (4, 35.)]
        );
    }

    #[test]
    fn test_carets_in_mixed_direction_text() {
        let text = "ab אב cd";
        let layout = reordered_layout(text, &[0, 1, 2, 5, 3, 7, 8, 9]);
        for (index, x) in [
            (0, 0.),
            (2, 20.),
            (3, 50.),
            (5, 40.),
            (7, 50.),
            (8, 60.),
            (text.len(), 80.),
        ] {
            assert_eq!(
                layout.x_for_index(index),
                px(x),
                "caret before byte {index}"
            );
        }
        for (x, index) in [(-5., 0), (32., 7), (38., 5), (42., 5), (48., 3), (79., 10)] {
            assert_eq!(layout.closest_index_for_x(px(x)), index, "click at {x}");
        }
        assert_eq!(
            layout.x_ranges_for_range(1..5).as_slice(),
            &[px(10.)..px(30.), px(40.)..px(50.)]
        );
    }

    #[test]
    fn test_carets_on_wrapped_right_to_left_rows() {
        let line_height = px(20.);
        let text = "אבג דהו";
        let line = wrap_reordered(text, &[11, 9, 7, 6, 4, 2, 0], 40.);
        for (index, position) in [
            (0, point(px(30.), px(0.))),
            (4, point(px(10.), px(0.))),
            (6, point(px(0.), px(0.))),
            (7, point(px(0.), px(0.))),
            (9, point(px(20.), px(20.))),
            (text.len(), point(px(0.), px(20.))),
        ] {
            assert_eq!(
                line.position_for_index(index, line_height),
                Some(position),
                "caret before byte {index}"
            );
        }
        for (x, y, index) in [
            (25., 5., Ok(0)),
            (5., 5., Ok(4)),
            (35., 5., Err(0)),
            (-5., 25., Err(13)),
            (25., 25., Ok(7)),
            (5., 25., Ok(11)),
        ] {
            assert_eq!(
                line.index_for_position(point(px(x), px(y)), line_height),
                index,
                "pointer at {x}, {y}"
            );
        }
        let rows = line.rows();
        assert_eq!(
            line.x_ranges_in_row(&rows[1], 2..11).as_slice(),
            &[px(10.)..px(30.)]
        );

        let line = wrap_reordered("אבגדה", &[8, 6, 4, 2, 0], 20.);
        let rows = line.rows();
        assert_eq!(line.x_for_index_in_row(&rows[2], 8), px(10.));
        assert_eq!(line.x_for_index_in_row(&rows[2], 10), px(0.));
        assert_eq!(
            line.closest_index_for_position(point(px(-20.), px(45.)), line_height),
            Err(10)
        );
    }

    #[test]
    fn test_wrap_ignores_breaks_inside_shaped_clusters() {
        let text = "x a-bcde";
        let mut layout = make_layout(
            [0, 1, 2, 5, 6, 7]
                .into_iter()
                .map(|index| glyph_at(index as f32 * 10., index))
                .collect(),
        );
        layout.width = px(80.);
        layout.len = text.len();
        assert_eq!(
            layout
                .compute_wrap_boundaries(text, px(60.), None, &mut WrapScratch::default())
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );
    }

    #[test]
    fn test_force_width_latin_unchanged() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(8., 1), glyph_at(16., 2)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_marks_not_advanced() {
        let cell_width = px(8.);
        // Simulates Thai "กี" — base consonant at x=0, combining vowel also at x=0
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // ี (combining mark, same x)
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0.]);
    }

    #[test]
    fn test_force_width_base_after_combining_mark() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(0., 3), glyph_at(8., 6)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 8.]);
    }

    #[test]
    fn test_force_width_multiple_combining_marks() {
        let cell_width = px(8.);
        // Simulates "ก้" — base + vowel + tone mark (two combining marks stacked)
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // vowel (combining)
            glyph_at(0., 6), // tone mark (combining)
            glyph_at(8., 9), // next base
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 0., 8.]);
    }

    #[test]
    fn test_force_width_corrects_drifted_base_positions() {
        let cell_width = px(8.);
        // Font metrics don't perfectly match cell grid — glyphs drift >1px from cell boundary
        let mut layout = make_layout(vec![
            glyph_at(0.5, 0),  // within 1px tolerance, kept as-is
            glyph_at(10.2, 1), // >1px off from 8.0, corrected
            glyph_at(19.8, 2), // >1px off from 16.0, corrected
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_mark_after_within_tolerance_base() {
        let cell_width = px(8.);
        // Base glyph is within 1px of grid so it keeps its shaped position.
        // The combining mark must align to the base's actual position, not the grid slot.
        let mut layout = make_layout(vec![glyph_at(0.5, 0), glyph_at(0.5, 3)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 0.5]);
    }
}

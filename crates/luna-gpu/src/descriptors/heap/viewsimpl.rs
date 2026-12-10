use super::viewsmeta::*;
use super::viewtypes::*;

impl super::Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    pub(super) fn shape(&mut self, shape: Shape, h: u64) -> Option<u32> {
        // (Another thread may have numbered it since the caller looked.)
        let place = match shape_indexed(&shape, h) {
            Ok(n) => return Some(n),
            Err(place) => place,
        };
        if self.shapes >= SHAPES {
            FILL[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tell_once(0, || {
                format!(
                    "views' table: placed views' shapes are full ({SHAPES}); new ones become entries"
                )
            });
            return None;
        }
        let at = self.shapes;
        let page = SHAPE_PAGES[at / SHAPE_PAGE].get_or_init(|| {
            (0..SHAPE_PAGE)
                .map(|_| std::sync::OnceLock::new())
                .collect()
        });
        let _ = page[at % SHAPE_PAGE].set(shape);
        self.shapes += 1;
        FILL[0].store(self.shapes as u64, std::sync::atomic::Ordering::Relaxed);
        SHAPE_INDEX[place].store(at as u32 + 1, std::sync::atomic::Ordering::Release);
        Some(at as u32)
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    pub(super) fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all).
    pub(super) fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        let ownerless =
            view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let (words, fresh) = self.entry_made(view);
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                tell_once(1, || {
                    format!("views' table: entries without a resource reached their cap ({cap})")
                });
                let (i, generation) = self.ownerless.pop_front().expect("longer than cap");
                self.free_ownerless(i, generation);
            }
            FILL[1].store(
                self.ownerless.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    /// A slot still naming that generation reads as no view. The host
    /// descriptor stays until the title writes the slot again: these are
    /// the oldest of a million, and a placed view is rewritten within a
    /// frame, so telling the heap pass to remake them would null a slot
    /// the title has not replaced yet.
    pub(super) fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return;
        }
        self.index.remove(&view);
        self.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        self.free.push(i);
    }

    pub(super) fn entry_made(&mut self, view: View) -> ([u32; 2], bool) {
        use std::collections::btree_map::Entry;
        match self.index.entry(view) {
            Entry::Occupied(entry) => {
                let i = *entry.get();
                ([i, self.list[i as usize].1], false)
            }
            Entry::Vacant(entry) => {
                let view = entry.key();
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                entry.insert(i);
                ([i, self.list[i as usize].1], true)
            }
        }
    }
}

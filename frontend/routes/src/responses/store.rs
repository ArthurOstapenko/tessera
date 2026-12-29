//! Storage backends for `/v1/responses` session history.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::sync::RwLock;

/// Error returned by a response store backend.
pub type StoreError = Box<dyn Error + Send + Sync>;

/// One stored response and its accumulated input items.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredResponse {
    pub id: String,
    pub response: Value,
    pub input_items: Vec<Value>,
}

/// Pluggable backend for `/v1/responses` session storage.
pub trait ResponseStore: Send + Sync {
    /// Saves or replaces a record by `record.id`.
    fn save(&self, record: StoredResponse) -> Result<(), StoreError>;

    /// Returns the stored record for `id`, if present.
    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError>;

    /// Removes the record for `id` and reports presence.
    fn delete(&self, id: &str) -> Result<bool, StoreError>;
}

/// Default cap on responses retained in memory.
const DEFAULT_MAX_RESPONSES: usize = 4_096;
const LOCK_ERR: &str = "response store lock poisoned";

#[derive(Default)]
pub(super) struct MemoryState {
    pub(super) entries: HashMap<String, (u64, StoredResponse)>,
    pub(super) order: VecDeque<(u64, String)>,
    seq: u64,
}

impl MemoryState {
    fn compact(&mut self) {
        if self.entries.is_empty() {
            self.order.clear();
        } else if self.order.len() > self.entries.len().saturating_mul(2) {
            self.order
                .retain(|(seq, id)| self.entries.get(id).is_some_and(|(cur, _)| cur == seq));
        }
    }
}

/// Bounded in-memory response store for one server process.
pub struct MemoryStore {
    pub(super) max_entries: usize,
    pub(super) state: RwLock<MemoryState>,
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_RESPONSES)
    }
}

impl MemoryStore {
    /// Creates a store holding at most `max_entries` responses.
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries,
            state: RwLock::default(),
        }
    }
}

impl ResponseStore for MemoryStore {
    fn save(&self, record: StoredResponse) -> Result<(), StoreError> {
        if self.max_entries == 0 {
            return Ok(());
        }
        let mut state = self.state.write().map_err(|_| LOCK_ERR)?;
        state.seq = state.seq.wrapping_add(1);
        let seq = state.seq;
        let id = record.id.clone();
        state.entries.insert(id.clone(), (seq, record));
        state.order.push_back((seq, id));
        while state.entries.len() > self.max_entries
            && let Some((old_seq, old_id)) = state.order.pop_front()
        {
            if let Entry::Occupied(slot) = state.entries.entry(old_id)
                && slot.get().0 == old_seq
            {
                slot.remove();
            }
        }
        state.compact();
        Ok(())
    }

    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError> {
        let state = self.state.read().map_err(|_| LOCK_ERR)?;
        Ok(state.entries.get(id).map(|(_, record)| record.clone()))
    }

    fn delete(&self, id: &str) -> Result<bool, StoreError> {
        let mut state = self.state.write().map_err(|_| LOCK_ERR)?;
        let removed = state.entries.remove(id).is_some();
        if removed {
            state.compact();
        }
        Ok(removed)
    }
}

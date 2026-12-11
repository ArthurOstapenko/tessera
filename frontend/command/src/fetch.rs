//! `fetch`: download a recipe and its weights.

use crate::source::Source;
use std::path::PathBuf;
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Shown, Sink, Task};

/// Download a model and print where it is.
#[derive(Task)]
#[task(example = "download the {kind} model")]
pub struct Fetch {}

impl Run<Source> for Fetch {
    fn run(self, source: Source, sink: &mut dyn Sink) -> Result<(), Error> {
        let mut paths: Vec<(String, PathBuf)> = Vec::new();
        if let Some(recipe) = &source.recipe {
            paths.push(("recipe".into(), recipe.dir.clone()));
        }
        let weights = source.weights(source.recipe.as_ref(), None)?;
        paths.push(("weights".into(), weights));
        if let Some(recipe) = &source.recipe {
            let (cache, token) = (source.cache.as_deref(), source.token.as_deref());
            let progress = &source.progress;
            for (flag, dir) in recipe.extras(cache, token, progress)? {
                paths.push((flag.trim_start_matches('-').into(), dir));
            }
        }
        if !sink.show(Shown::Paths(&paths)) {
            for (key, dir) in &paths {
                sink.text(&format!("{key} {}\n", dir.display()));
            }
        }
        Ok(())
    }
}

crate::task::register!(Fetch, crate::task::OnSource, "", false);

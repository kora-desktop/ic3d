//! A glTF file's scenes: which one a model holds, and reading another.

use super::{LoadError, Model};
use crate::model::Format;
use std::path::Path;

impl Model {
    /// The names of the file's scenes, in file order; empty for formats
    /// without scenes.
    #[must_use]
    pub fn scenes(&self) -> &[String] {
        &self.scenes
    }

    /// Which of [`Model::scenes`] the parts come from: the one asked for, or
    /// the file's default scene, or its first.
    #[must_use]
    pub fn scene(&self) -> Option<usize> {
        self.scene
    }

    pub(crate) fn with_scenes(mut self, scenes: Vec<String>, scene: Option<usize>) -> Self {
        self.scenes = scenes;
        self.scene = scene;
        self
    }

    /// [`Model::load_with`], reading scene `scene` of a glTF file instead of
    /// its default (an index past the last reads the default). Other formats
    /// have one scene.
    ///
    /// # Errors
    ///
    /// As [`Model::load`].
    pub fn load_scene(
        path: &Path,
        scene: usize,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Self, LoadError> {
        let format = Format::of_path(path).ok_or(LoadError::UnknownFormat)?;
        let bytes = std::fs::read(path).map_err(|e| LoadError::Io(e.to_string()))?;
        progress(0.1);
        Self::from_bytes_with(&bytes, format, path.parent(), Some(scene), progress)
    }
}

#[cfg(test)]
#[path = "scenes_tests.rs"]
mod tests;

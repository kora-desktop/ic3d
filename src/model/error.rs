//! Why a model did not load.

use std::fmt;

/// Why a model file could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// The extension is not a format this module reads.
    UnknownFormat,
    /// The file, or one it names, could not be read.
    Io(String),
    /// A file the model names and cannot do without, such as a glTF's `.bin`,
    /// is not in the model's folder: its name.
    Missing(String),
    /// The contents are not a valid file of the format.
    Parse(String),
    /// The file holds no triangles.
    Empty,
    /// The file needs something this module cannot read yet, such as
    /// "Draco mesh compression".
    Unsupported(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFormat => write!(f, "not a 3D model format this viewer reads"),
            Self::Io(e) => write!(f, "could not read the file: {e}"),
            Self::Missing(name) => write!(f, "it needs {name}, which is not beside it"),
            Self::Parse(e) => write!(f, "the file is damaged or not a model: {e}"),
            Self::Empty => write!(f, "the file holds no surfaces to show"),
            Self::Unsupported(what) => {
                write!(f, "it uses {what}, which this viewer can't show yet")
            }
        }
    }
}

impl std::error::Error for LoadError {}

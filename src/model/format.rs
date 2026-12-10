//! The model file formats, by extension.

use std::path::Path;

/// A 3D model file format this module reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    /// glTF 2.0 JSON, with its buffers embedded or beside it.
    Gltf,
    /// Binary glTF 2.0.
    Glb,
    /// Wavefront OBJ, with an optional MTL beside it.
    Obj,
    /// STL, ASCII or binary.
    Stl,
    /// Stanford PLY, ASCII or binary.
    Ply,
}

impl Format {
    /// Every format, in the order a viewer lists them.
    pub const ALL: [Format; 5] = [
        Format::Gltf,
        Format::Glb,
        Format::Obj,
        Format::Stl,
        Format::Ply,
    ];

    /// The format of a file extension, any case, without the dot.
    #[must_use]
    pub fn of_extension(extension: &str) -> Option<Self> {
        match extension.to_ascii_lowercase().as_str() {
            "gltf" => Some(Self::Gltf),
            "glb" => Some(Self::Glb),
            "obj" => Some(Self::Obj),
            "stl" => Some(Self::Stl),
            "ply" => Some(Self::Ply),
            _ => None,
        }
    }

    /// The format of a path, by its extension.
    #[must_use]
    pub fn of_path(path: &Path) -> Option<Self> {
        Self::of_extension(path.extension()?.to_str()?)
    }

    /// The lowercase extension.
    #[must_use]
    pub fn extension(self) -> &'static str {
        match self {
            Self::Gltf => "gltf",
            Self::Glb => "glb",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Ply => "ply",
        }
    }

    /// The name people know it by.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Gltf => "glTF",
            Self::Glb => "glTF binary",
            Self::Obj => "Wavefront OBJ",
            Self::Stl => "STL",
            Self::Ply => "PLY",
        }
    }

    /// The registered MIME type, or the one desktops use.
    #[must_use]
    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Gltf => "model/gltf+json",
            Self::Glb => "model/gltf-binary",
            Self::Obj => "model/obj",
            Self::Stl => "model/stl",
            Self::Ply => "application/x-ply",
        }
    }
}

#[cfg(test)]
#[path = "format_tests.rs"]
mod tests;

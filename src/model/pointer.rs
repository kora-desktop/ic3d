//! `KHR_animation_pointer` paths read into what they move.

use super::animation::{LightProperty, MaterialProperty, Target, TextureSlot};

/// The node, material or light index and the property a JSON pointer such as
/// `/materials/0/pbrMetallicRoughness/baseColorFactor` names, when drawn.
pub(crate) fn parse(pointer: &str) -> Option<(usize, Target)> {
    let parts: Vec<&str> = pointer.strip_prefix('/')?.split('/').collect();
    match parts.as_slice() {
        ["nodes", n, rest @ ..] => Some((n.parse().ok()?, node(rest)?)),
        ["materials", m, rest @ ..] => Some((m.parse().ok()?, Target::Material(material(rest)?))),
        ["extensions", "KHR_lights_punctual", "lights", l, rest @ ..] => {
            Some((l.parse().ok()?, Target::Light(light(rest)?)))
        }
        _ => None,
    }
}

fn node(rest: &[&str]) -> Option<Target> {
    Some(match rest {
        ["translation"] => Target::Translation,
        ["rotation"] => Target::Rotation,
        ["scale"] => Target::Scale,
        ["weights"] => Target::Weights,
        ["extensions", "KHR_node_visibility", "visible"] => Target::Visible,
        _ => return None,
    })
}

fn material(rest: &[&str]) -> Option<MaterialProperty> {
    use MaterialProperty as P;
    Some(match rest {
        ["pbrMetallicRoughness", "baseColorFactor"] => P::BaseColor,
        ["pbrMetallicRoughness", "metallicFactor"] => P::Metallic,
        ["pbrMetallicRoughness", "roughnessFactor"] => P::Roughness,
        ["emissiveFactor"] => P::Emissive,
        ["alphaCutoff"] => P::AlphaCutoff,
        ["extensions", "KHR_materials_emissive_strength", "emissiveStrength"] => {
            P::EmissiveStrength
        }
        [texture @ .., "extensions", "KHR_texture_transform", what] => {
            let slot = match texture {
                ["pbrMetallicRoughness", "baseColorTexture"] => TextureSlot::BaseColor,
                ["emissiveTexture"] => TextureSlot::Emissive,
                ["normalTexture"] => TextureSlot::Normal,
                _ => return None,
            };
            match *what {
                "offset" => P::TextureOffset(slot),
                "rotation" => P::TextureRotation(slot),
                "scale" => P::TextureScale(slot),
                _ => return None,
            }
        }
        _ => return None,
    })
}

fn light(rest: &[&str]) -> Option<LightProperty> {
    Some(match rest {
        ["color"] => LightProperty::Color,
        ["intensity"] => LightProperty::Intensity,
        ["range"] => LightProperty::Range,
        ["spot", "innerConeAngle"] => LightProperty::InnerCone,
        ["spot", "outerConeAngle"] => LightProperty::OuterCone,
        _ => return None,
    })
}

#[cfg(test)]
#[path = "pointer_tests.rs"]
mod tests;

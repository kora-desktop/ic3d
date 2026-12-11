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
        ["extensions", "KHR_materials_transmission", "transmissionFactor"] => P::Transmission,
        ["extensions", "KHR_materials_clearcoat", "clearcoatFactor"] => P::Clearcoat,
        ["extensions", "KHR_materials_clearcoat", "clearcoatRoughnessFactor"] => {
            P::ClearcoatRoughness
        }
        ["extensions", "KHR_materials_sheen", "sheenColorFactor"] => P::SheenColor,
        ["extensions", "KHR_materials_sheen", "sheenRoughnessFactor"] => P::SheenRoughness,
        ["extensions", "KHR_materials_ior", "ior"] => P::Ior,
        ["extensions", "KHR_materials_volume", "thicknessFactor"] => P::Thickness,
        ["extensions", "KHR_materials_volume", "attenuationColor"] => P::AttenuationColor,
        ["extensions", "KHR_materials_volume", "attenuationDistance"] => P::AttenuationDistance,
        ["extensions", "KHR_materials_iridescence", "iridescenceFactor"] => P::Iridescence,
        ["extensions", "KHR_materials_specular", "specularFactor"] => P::Specular,
        ["extensions", "KHR_materials_specular", "specularColorFactor"] => P::SpecularColor,
        ["extensions", "KHR_materials_anisotropy", "anisotropyStrength"] => P::Anisotropy,
        [texture @ .., "extensions", "KHR_texture_transform", what] => {
            let slot = match texture {
                ["pbrMetallicRoughness", "baseColorTexture"] => TextureSlot::BaseColor,
                ["pbrMetallicRoughness", "metallicRoughnessTexture"] => {
                    TextureSlot::MetallicRoughness
                }
                ["emissiveTexture"] => TextureSlot::Emissive,
                ["normalTexture"] => TextureSlot::Normal,
                ["occlusionTexture"] => TextureSlot::Occlusion,
                ["extensions", "KHR_materials_transmission", "transmissionTexture"] => {
                    TextureSlot::Transmission
                }
                ["extensions", "KHR_materials_clearcoat", "clearcoatTexture"] => {
                    TextureSlot::Clearcoat
                }
                ["extensions", "KHR_materials_sheen", "sheenColorTexture"] => {
                    TextureSlot::SheenColor
                }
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
